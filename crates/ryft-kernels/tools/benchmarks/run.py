#!/usr/bin/env python3
"""Compare the kernel and macro sources of a Git revision with the working sources on one CUDA 13 GPU."""

import argparse
import csv
import ctypes
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import tomllib

from contextlib import closing
from pathlib import Path
from uuid import UUID

import analyze
import cuda
import workloads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "ryft-kernels-benchmarks"
SOURCES = ("crates/ryft-kernels/src", "crates/ryft-macros/src")
IGNORE = shutil.ignore_patterns("target", "bazel-*", "__pycache__", ".DS_Store", "*.pyc", ".git")


def command(*args, cwd=ROOT):
    """Read a short command's output without invoking a shell."""
    return subprocess.check_output(args, cwd=cwd, text=True, timeout=600).strip()


def revision(name):
    """Resolve a Git reference once, before collecting any build inputs."""
    return command("git", "rev-parse", "--verify", "--end-of-options", f"{name}^{{commit}}")


def copy_workspace(directory):
    """Copy only the Ryft workspace members and build inputs into a private directory."""
    workspace = directory / "workspace"
    workspace.mkdir()
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "LICENSE-APACHE", "LICENSE-MIT", "NOTICE"):
        shutil.copy(ROOT / name, workspace)

    # Keep the Ryft packages even when other workspace members are unavailable in a source export.
    root = workspace / "Cargo.toml"
    text = root.read_text()
    members = [path for path in tomllib.loads(text)["workspace"]["members"] if path.startswith("crates/ryft")]
    text = re.sub(r"(?ms)^members\s*=\s*\[.*?\]", "members = " + json.dumps(members), text, count=1)
    if tomllib.loads(text)["workspace"]["members"] != members:
        raise ValueError("unexpected workspace membership declaration")
    root.write_text(text)
    for member in members:
        shutil.copytree(ROOT / member, workspace / member, ignore=IGNORE, copy_function=shutil.copy)

    return workspace


def snapshot(directory, baseline, exported):
    """Freeze a shared workspace and two sets of sources without changing the checkout or its index."""
    workspace = copy_workspace(directory)
    # Register an integration target only here. It can use every accelerator without changing feature resolution,
    # package contents or development dependencies in the user's checkout.
    package = workspace / "crates/ryft-kernels"
    manifest = package / "Cargo.toml"
    text = manifest.read_text()
    fixtures = package / "tools/benchmarks"
    target, sections = (fixtures / "benchmark.toml").read_text().split("[features]")
    features, dependencies = sections.split("[dev-dependencies]")

    for header, body in (("[features]", features), ("[dev-dependencies]", dependencies)):
        if text.count(header) != 1:
            raise ValueError(f"missing {header} in {manifest}")
        text = text.replace(header, header + body.rstrip())
    manifest.write_text(text + "\n" + target)
    tomllib.loads(manifest.read_text())

    for path in SOURCES:
        source = workspace / path
        (directory / "B" / path).parent.mkdir(parents=True)
        source.rename(directory / "B" / path)
    earlier = directory / "A"
    earlier.mkdir()
    if exported:
        for path in SOURCES:
            shutil.copytree(exported / path, earlier / path, ignore=IGNORE)

        reference = f"export:{exported.resolve().name}"
    else:
        reference = revision(baseline)
        archive = subprocess.check_output(["git", "archive", reference, *SOURCES], cwd=ROOT, timeout=600)
        subprocess.run(["tar", "-xf", "-"], cwd=earlier, input=archive, check=True, timeout=600)
    return dict(baseline=reference, head=revision("HEAD") if (ROOT / ".git").exists() else None,
                shared=analyze.tree_digest(workspace), lock=analyze.digest(workspace / "Cargo.lock"),
                fixtures=analyze.tree_digest(fixtures),
                attention=analyze.digest(fixtures / "kernels/attention.rs"),
                sources={label: analyze.tree_digest(directory / label) for label in "AB"})


def resolve_workspace(workspace, package):
    """Allow changed local edges in a private workspace while preserving external versions and checksums."""
    lock = workspace / "Cargo.lock"
    original = tomllib.loads(lock.read_text())["package"]
    command("cargo", "tree", "-p", package, "--depth", "0", cwd=workspace)
    for dependency in tomllib.loads(lock.read_text())["package"]:
        if "source" in dependency and dependency not in original:
            raise ValueError(f"changed external dependency {dependency['name']}")


def build(directory, label, check, features):
    """Build in the same workspace with the same lockfile. Save A before Cargo can replace its binary."""
    workspace = directory / "workspace"
    for path in SOURCES:
        # Refresh timestamps even if the archived sources predate an existing Cargo fingerprint.
        (directory / label / path).rename(workspace / path)
        (workspace / path / "lib.rs").touch()
    args = ["cargo", "check" if check else "test", "--locked", "-p", "ryft-kernels",
            "--test", "kernel_benchmarks", "--target-dir", TARGET / "build"]
    if features:
        args.extend(["--features", features])
    if label == "A":
        resolve_workspace(workspace, "ryft-kernels")
    if check:
        subprocess.run(args, cwd=workspace, check=True, timeout=600)
    else:
        messages = command(*args, "--release", "--no-run", "--message-format=json-render-diagnostics", cwd=workspace)

        artifacts = (json.loads(line) for line in messages.splitlines())
        (executable,) = (item["executable"] for item in artifacts if item.get("executable"))
        shutil.copy(executable, directory / f"test-{label}")
    if label == "A":
        for path in SOURCES:
            (workspace / path).rename(directory / label / path)


def visible_gpus():
    """Ask the driver to resolve the inherited visibility mask and CUDA device order before pinning a child."""
    def check(function, *args):
        status = function(*args)
        if status:
            raise ValueError(f"{function.__name__} returned CUDA error {status} while enumerating visible GPUs")

    cuda = ctypes.CDLL("libcuda.so.1")
    check(cuda.cuInit, ctypes.c_uint(0))
    count = ctypes.c_int()
    check(cuda.cuDeviceGetCount, ctypes.byref(count))
    visible = set()
    for ordinal in range(count.value):
        device = ctypes.c_int()
        check(cuda.cuDeviceGet, ctypes.byref(device), ordinal)

        # CUuuid holds 16 bytes. The v2 API distinguishes a MIG instance from its physical parent.
        identity = (ctypes.c_ubyte * 16)()
        check(cuda.cuDeviceGetUuid_v2, ctypes.byref(identity), device)
        visible.add(f"GPU-{UUID(bytes=bytes(identity))}")
    return visible


def machine(profile, gpu=None):
    """Match the physical GPU requested by index or full UUID to a device visible to this process."""
    visible = visible_gpus()
    if not visible:
        raise ValueError("no CUDA devices are visible")
    if gpu is None and len(visible) > 1:
        raise ValueError("multiple CUDA devices are visible, select one with --gpu INDEX or --gpu GPU-UUID")

    devices = command("nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,driver_version", "--format=csv,noheader")
    matches = []
    for index, uuid, name, capability, driver in csv.reader(devices.splitlines(), skipinitialspace=True):
        if uuid in visible and (gpu is None or gpu in (index, uuid)):
            matches.append(dict(index=int(index), uuid=uuid, name=name, capability=capability, driver=driver))
    if len(matches) != 1:
        raise ValueError(f"expected one visible physical GPU matching {gpu or 'the CUDA device UUID'}")

    info = matches[0]
    info.update(compiler=command("rustc", "-Vv"), cargo=command("cargo", "-V"),
                cpu_affinity=sorted(os.sched_getaffinity(0)), rustflags=os.getenv("RUSTFLAGS"))
    assembler = os.getenv("RYFT_CUTILE_TILEIRAS") or os.getenv("CUTILE_TILEIRAS_PATH")
    if assembler:
        info["tileiras"] = command(assembler, "--version")
    if profile:
        info["nsys"] = command("nsys", "--version")
    return info


def invoke(directory, output, job, device, profile):
    """Keep failed logs. Only a successful exit, including teardown, can publish a trial."""
    name = job["id"]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("RYFT_KERNEL_", "RYFT_PJRT_RUN_"))}

    # Nsight Systems and the test process it launches inherit the same physical device as ordinary trials.
    env.update(job["env"], CUDA_VISIBLE_DEVICES=device["uuid"])
    args = [directory / f"test-{job['build']}", "--exact", job["test"], "--nocapture", "--test-threads=1"]
    if job["workload"] == "tensor_memory":
        args.append("--include-ignored")
    if profile:
        args = ["nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node", "--cuda-memory-usage=true",
                "--sample=none", "--cpuctxsw=none", "--export=sqlite", "-o", directory / name, *args]

    partial = output / f"{name}.partial"
    with partial.open("xb") as log:
        subprocess.run(args, env=env, cwd=directory / "workspace", stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=600)

    files = {}
    if profile:
        trace = output / f"{name}.sqlite"
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            source = directory / f"{name}.sqlite"
            if job["workload"] == "matrix":
                workloads.matrix.extract(db, source)
            else:
                cuda.extract(db, source, invocations=job["workload"] == "tensor_memory")
            trace.write_bytes(db.serialize())
        files[trace.name] = analyze.digest(trace)

    log = partial.rename(output / f"{name}.log")
    files[log.name] = analyze.digest(log)
    return files


def measure(directory, metadata, selection):
    """Preserve the entire request on failure and seal only a validated set of measurements."""
    output = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=TARGET))
    print(f"Saving results in {output}", flush=True)
    plan = workloads.protocol(**selection)
    manifest = dict(**metadata, selection=selection, plan=plan, files={})
    pending = output / "pending.json"
    analyze.write(pending, manifest)

    for job in plan["jobs"]:
        print(f"Running {job['id']} {job['order']}", flush=True)
        try:
            files = invoke(directory, output, job, metadata["device"], selection["profile"])
            manifest["files"].update(files)
            analyze.read_trial(output, manifest, job)
        except (OSError, subprocess.SubprocessError, sqlite3.Error, ValueError, KeyError) as error:
            analyze.write(output / "failed.json", dict(job=job["id"], status="failed", error=str(error)))
            raise
    try:
        report = analyze.evaluate(output, manifest)
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        analyze.write(output / "failed.json", dict(status="failed", error=str(error)))
        raise
    analyze.write(pending, manifest)

    path = pending.rename(output / "run.json")
    (output / "run.sha256").write_text(analyze.digest(path) + "\n")
    analyze.write(output / "report.json", report)
    analyze.show(report)


def main():
    """Compile both sides once and run ordinary trials before any optional profiling."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--baseline", default="HEAD", help="Git revision for A (default HEAD)")
    source.add_argument("--baseline-dir", type=Path, help="exported baseline workspace containing both source trees")
    parser.add_argument("--workloads", nargs="+", choices=workloads.TESTS, default=workloads.DEFAULTS,
                        help="default pages transfers matrix")
    parser.add_argument("--adapters", nargs="+", choices=workloads.SWITCHES, help="default all applicable adapters")
    parser.add_argument("--gpu", help="physical nvidia-smi index or full GPU UUID (default the sole visible GPU)")
    parser.add_argument("--profile", action="store_true", help="also collect a separate pair of Nsight Systems traces")
    parser.add_argument("--check", action="store_true", help="type-check both sets of sources without a GPU")

    args = parser.parse_args()
    defaults = ["Mosaic"] if set(args.workloads) <= workloads.MOSAIC_ONLY else list(workloads.SWITCHES)
    adapters = args.adapters or defaults
    selection = dict(workloads=args.workloads, adapters=adapters, profile=False)
    workloads.protocol(**dict(selection, profile=args.profile))
    features = workloads.features(args.workloads, check=args.check)
    device = None if args.check else machine(args.profile, args.gpu)
    TARGET.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ryft-kernels-") as temporary:
        directory = Path(temporary)
        inputs = snapshot(directory, args.baseline, args.baseline_dir)
        for label in "AB":
            build(directory, label, args.check, features)
        inputs["resolved_lock"] = analyze.digest(directory / "workspace/Cargo.lock")
        if args.check:
            return

        # Keep host qualification and repeated device buffer reuse outside both timing traces.
        checks = []
        if {"pages", "transfers"}.intersection(args.workloads):
            checks.append(("kernels::profile::test_routed_profile", None))

        if "tensor_memory" in args.workloads:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device["uuid"], XLA_FLAGS=workloads.FLAGS,
                       RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS="1")
            checks.append(("kernels::tensor_memory::test_tensor_memory_reuse_on_cuda", env))

        for test, env in checks:
            for label in "AB":
                result = subprocess.run([directory / f"test-{label}", "--include-ignored", "--exact", test], env=env,
                                        cwd=directory / "workspace", stdout=subprocess.PIPE, text=True, timeout=600)
                if result.returncode or f"test {test} ... ok" not in result.stdout:
                    raise ValueError(f"{test} failed on build {label}\n{result.stdout}")

        metadata = dict(schema=2, inputs=inputs, device=dict(device, features=features), tools=analyze.tool_digests(),
                        binaries={label: analyze.digest(directory / f"test-{label}") for label in "AB"})

        measure(directory, metadata, selection)
        if args.profile:
            measure(directory, metadata, dict(selection, profile=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, sqlite3.Error, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
