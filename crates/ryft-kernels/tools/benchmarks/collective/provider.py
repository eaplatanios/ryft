#!/usr/bin/env python3
"""Run Ryft's two-rank provider against saved XLA and NCCL controls on the same GPUs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path

import summarize

# Share the isolated workspace builder with the single-GPU suite.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run


def build(directory):
    """Register the test only in a temporary workspace. No CUDA toolkit or extra dependencies are needed to build."""
    workspace = run.copy_workspace(directory)
    tests = workspace / "crates/ryft-cuda/tests"
    tests.mkdir(exist_ok=True)
    source = workspace / "crates/ryft-kernels/tools/benchmarks/collective/provider.rs"
    shutil.copy(source, tests / "provider.rs")
    run.resolve_workspace(workspace, "ryft-cuda")
    lines = run.command("cargo", "test", "--locked", "--release", "-p", "ryft-cuda", "--features", "collectives",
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


def measure(binary, directory, reverse):
    """Time complete submissions in Rust. Honor the test result before accepting any observations."""
    env = dict(os.environ, RYFT_COLLECTIVE_INPUTS=str(directory),
               RYFT_COLLECTIVE_ORDER="reverse" if reverse else "forward")
    output = subprocess.check_output([binary, "--nocapture", "--exact", "test_provider"],
                                     text=True, env=env, timeout=600)
    if "test result: ok. 1 passed" not in output:
        raise ValueError("provider validation did not run")
    result = {}
    for line in output.splitlines():
        if line.startswith("provider "):
            _, key, value = line.split(maxsplit=2)
            result[key] = json.loads(value)
    return dict(result, reverse=reverse)


def main():
    """Save both orders together, then run the same checks used for offline analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="existing results directory produced by run.sh")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="8", XLA_FLAGS="--xla_gpu_enable_command_buffer=")
    settings = summarize.summarize(args.directory, False)["settings"]
    destination = args.directory / "provider.json"
    if destination.exists():
        parser.error("provider.json already exists")
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        binary = build(directory)
        prepare(directory, settings)
        trials = [measure(binary, directory, reverse) for reverse in (False, True)]
        result = dict(settings=settings, binary_sha256=run.analyze.digest(binary), trials=trials,
                      resident_bytes_per_rank=16 * settings["size"] ** 2)
    with destination.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(summarize.summarize(args.directory, False, True), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
