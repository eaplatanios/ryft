#!/usr/bin/env python3
"""Run Ryft's two-rank provider against saved XLA and NCCL controls on the same GPUs."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path

import summarize

# Share the isolated workspace builder with the single-GPU suite.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run


def build(directory, peer):
    """Register the test only in a temporary workspace. No CUDA toolkit or extra dependencies are needed to build."""
    workspace = run.copy_workspace(directory)
    tests = workspace / "crates/ryft-cuda/tests"
    tests.mkdir(exist_ok=True)
    source = workspace / "crates/ryft-kernels/tools/benchmarks/collective/provider.rs"
    shutil.copy(source, tests / "provider.rs")
    if peer:
        shutil.copy(source.with_name("peer.rs"), tests / "peer.rs")
    run.resolve_workspace(workspace, "ryft-cuda")
    features = "cutile" if peer else "collectives"
    lines = run.command("cargo", "test", "--locked", "--release", "-p", "ryft-cuda", "--features", features,
                        "--test", "provider", "--no-run", "--message-format=json-render-diagnostics", cwd=workspace)
    binaries = [item["executable"] for item in map(json.loads, lines.splitlines()) if item.get("executable")]
    (binary,) = binaries
    return Path(binary)


def prepare(directory, settings):
    """Prove the local GPU order, input bytes and independent reference agree with the saved controls."""
    import compare

    left, right, references = compare.operands(settings["size"])
    actual = dict(devices=compare.devices(), size=settings["size"], numpy=compare.np.__version__,
                  xla_flags=os.environ["XLA_FLAGS"], input_sha256=[compare.digest(a) for a in left + right],
                  oracle_sha256=[[compare.digest(a) for a in row] for row in references])
    if actual != settings or sys.byteorder != "little":
        raise ValueError("expected the same devices and little-endian fixtures as the controls")
    for i in range(2):
        left[i].tofile(directory / f"left-{i}")
        right[i].tofile(directory / f"right-{i}")
        for rank in range(2):
            references[i][rank].tofile(directory / f"reference-{i}-{rank}")


def check_fabric(devices):
    """Match physical UUIDs to the NVLink topology before constructing the peer launcher."""
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    indices = {}
    for line in query.splitlines():
        index, uuid = line.split(",")
        indices[uuid.strip().removeprefix("GPU-")] = f"GPU{index.strip()}"
    first, second = [indices[uuid] for uuid in devices]
    topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    rows = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", topology).splitlines() if line.strip()]
    for local, peer in ((first, second), (second, first)):
        row, = [row for row in rows[1:] if row[0] == local]
        if not re.fullmatch("NV[1-9][0-9]*", row[1 + rows[0].index(peer)]):
            raise ValueError("the cuTile measurement requires an NVLink pair")


def measure(binary, directory, reverse, case, tuned):
    """Time complete submissions in Rust. Honor the test result before accepting any observations."""
    env = dict(os.environ, RYFT_COLLECTIVE_INPUTS=str(directory), RYFT_COLLECTIVE_TUNED="1" if tuned else "0",
               RYFT_COLLECTIVE_ORDER="reverse" if reverse else "forward")
    test = "test_provider" if case == "provider" else f"peer::test_{case}"
    output = subprocess.check_output([binary, "--nocapture", "--exact", test], text=True, env=env, timeout=600)
    if "test result: ok. 1 passed" not in output:
        raise ValueError("provider validation did not run")
    result = {}
    for line in output.splitlines():
        if line.startswith("provider " if case == "provider" else "peer "):
            _, key, value = line.split(maxsplit=2)
            result[key] = json.loads(value)
    return dict(result, reverse=reverse)


def main():
    """Save both orders together, then run the same checks used for offline analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="existing results directory produced by run.sh")
    parser.add_argument("--peer", action="store_true", help="include the cuTile kernel on an NVLink B200 pair")
    parser.add_argument("--staged", action="store_true", help="compare direct and staged cuTile reads (implies --peer)")
    parser.add_argument("--local", action="store_true", help="add the resident product (implies --staged and --peer)")
    parser.add_argument("--tuned", action="store_true", help="use the tuned cuTile schedules (requires --local)")
    args = parser.parse_args()
    if args.tuned and not args.local:
        parser.error("--tuned requires --local")
    staged = args.staged or args.local
    peer = args.peer or staged
    os.environ.update(OPENBLAS_NUM_THREADS="8", XLA_FLAGS="--xla_gpu_enable_command_buffer=")
    settings = summarize.summarize(args.directory, False)["settings"]
    destination = args.directory / "provider.json"
    if destination.exists():
        parser.error("provider.json already exists")
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        if peer:
            check_fabric(settings["devices"])
        binary = build(directory, peer)
        prepare(directory, settings)
        elements = settings["size"] ** 2
        size = 16 * elements
        result = dict(settings=settings, binary_sha256=run.analyze.digest(binary), trials=[],
                      resident_bytes_per_rank=size)
        cases = ["provider"]
        if peer:
            result["tuned"] = args.tuned
            result["peer"] = dict(trials=[], resident_bytes_per_rank=size + 4)
            cases.append("peer")
        if staged:
            result["staged"] = dict(trials=[])
            cases.append("staged")
        if args.local:
            result["local"] = dict(trials=[], resident_bytes_per_rank=14 * elements)
            cases.append("local")
        for reverse in (False, True):
            for case in reversed(cases) if reverse else cases:
                record = result if case == "provider" else result[case]
                record["trials"].append(measure(binary, directory, reverse, case, args.tuned))
        if staged:
            result["staged"]["resident_bytes_per_rank"] = size + 4 + result["staged"]["trials"][0]["staging_bytes"]
    with destination.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(summarize.summarize(args.directory, False, True), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
