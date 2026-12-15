#!/usr/bin/env python3
"""Compare a Git revision of ryft-cuda with the working crate on one DGX Spark."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import analyze


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "ryft-cuda-benchmarks"


def command(*arguments, cwd=ROOT):
    """Read a short command's output without invoking a shell."""
    return subprocess.check_output(arguments, cwd=cwd, text=True, timeout=600).strip()


def revision(name):
    """Resolve a baseline once so branch changes cannot change which sources are compared."""
    return command("git", "rev-parse", "--verify", "--end-of-options", f"{name}^{{commit}}")


def digest(path):
    """Identify a binary or a source input in the saved run manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(workspace, baseline):
    """Share the working dependencies while keeping both CUDA packages and the lockfile private."""
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "clippy.toml"):
        shutil.copy2(ROOT / name, workspace)
    # Compare launchers with one compiler. Both copies validate the manifest against its source digest.
    archive = subprocess.check_output(
        ["git", "archive", baseline, "crates/ryft-cuda/src", ":(exclude)crates/ryft-cuda/src/kernels"],
        cwd=ROOT, timeout=600,
    )
    subprocess.run(["tar", "-xf", "-"], cwd=workspace, input=archive, check=True, timeout=600)
    crates = workspace / "crates"
    current = crates / "ryft-cuda"
    earlier = current.rename(crates / "ryft-cuda-before")
    shutil.copytree(HERE.parents[1] / "src", current / "src")
    shutil.copy2(HERE.parents[1] / "Cargo.toml", current)
    shutil.copytree(current / "src/kernels", earlier / "src/kernels")
    shutil.copy2(current / "Cargo.toml", earlier)
    for crate in (ROOT / "crates").iterdir():
        if crate.name != current.name and (crate / "Cargo.toml").is_file():
            (crates / crate.name).symlink_to(crate, target_is_directory=True)

    # Cargo checks timestamps in the shared build directory. An older baseline or working tree can
    # otherwise reuse a previous launcher. Refresh both crate roots and copy the example with fresh times.
    for crate in (earlier, current):
        (crate / "src/lib.rs").touch()

    # Hash the original inputs before renaming the baseline or enabling any instrumentation.
    sources = {str(path.relative_to(workspace)): digest(path) for crate in (earlier, current)
               for path in [crate / "Cargo.toml", *sorted((crate / "src").rglob("*.rs"))]}
    manifest = earlier / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace('name = "ryft-cuda"', 'name = "ryft-cuda-before"', 1))
    manifest = current / "Cargo.toml"
    dependency = 'ryft-cuda-before = { path = "../ryft-cuda-before", features = ["cutile"] }'
    text = manifest.read_text().replace("[dev-dependencies]", f"[dev-dependencies]\n{dependency}", 1)
    manifest.write_text(text.replace("[features]", "[features]\nbenchmark-crossover = []", 1))
    example = current / "examples" / "launches"
    example.mkdir(parents=True)
    for source in HERE.glob("*.rs"):
        shutil.copy(source, example)
    return sources


def build(workspace, crossover, check):
    """Build and retain the ordinary executable before patching either temporary graph wrapper."""
    features = "cutile"
    if crossover:
        for name in ("ryft-cuda-before", "ryft-cuda"):
            graph = workspace / "crates" / name / "src/graphs.rs"
            subprocess.run(["patch", "-f", "-F", "0", graph], input=(HERE / "graphs.patch").read_bytes(),
                           cwd=workspace, check=True, timeout=600)
        features += ",benchmark-crossover"

    options = ["-p", "ryft-cuda", "--features", features, "--example", "launches", "--target-dir", TARGET / "build"]
    if check:
        subprocess.run(["cargo", "check", *options], cwd=workspace, check=True, timeout=600)
        return

    # Ask Cargo for the executable path. An explicit build target changes the output directory.
    messages = command(
        "cargo", "build", "--release", "--message-format=json-render-diagnostics", *options, cwd=workspace
    )
    artifacts = (json.loads(line) for line in messages.splitlines())
    (executable,) = (item["executable"] for item in artifacts if item.get("executable"))
    shutil.copy2(executable, workspace / ("crossover" if crossover else "launches"))


def measure(workspace, workloads, runs, sources):
    """Run the builds serially in fresh processes and preserve the logs even when a check fails."""
    output = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=TARGET))
    print(f"Saving results in {output}", flush=True)
    metadata = dict(runs=runs, workloads=workloads, sources=sources,
                    binaries={name: digest(workspace / name) for name in set(workloads.values())},
                    tools={p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".rs", ".py", ".patch")},
                    compiler=command("rustc", "-Vv"), cargo=command("cargo", "--version"),
                    cpu_affinity=sorted(os.sched_getaffinity(0)), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    # Automatic discovery also searches Python environments and CUDA installations before PATH.
    assembler = os.getenv("RYFT_CUTILE_TILEIRAS") or os.getenv("CUTILE_TILEIRAS_PATH")
    if assembler:
        metadata["tileiras"] = command(assembler, "--version", cwd=workspace)
    if shutil.which("nvidia-smi"):
        metadata["devices"] = command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    (output / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    for run in range(runs):
        for workload, executable in workloads.items():
            name = output / f"{workload}-{run}"
            print(f"Running {name.name}", flush=True)
            # Cleanup can still fail after the final measurement. Publish only complete processes.
            pending = name.with_suffix(".partial")
            with name.with_suffix(".log").open("x") as log:
                subprocess.run([workspace / executable, workload, str(run), pending],
                               cwd=workspace, stdout=log, check=True, timeout=600)
            pending.rename(name.with_suffix(".csv"))
    analyze.report(output)


def main():
    """Build each requested variant once. A check needs neither a CUDA driver nor an assembler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="HEAD", help="Git revision for A (default: HEAD)")
    parser.add_argument("--crossover", action="store_true", help="also submit each captured graph through both hosts")
    parser.add_argument("--runs", type=int, choices=(4, 8), default=4, help="processes per workload (default: 4)")
    parser.add_argument("--cpu", type=int, help="pin each measurement process to this CPU")
    parser.add_argument("--check", action="store_true", help="type-check without running on a GPU")
    options = parser.parse_args()
    if not options.check and not __debug__:
        parser.error("validation requires Python assertions")
    baseline = revision(options.baseline)
    workloads = {workload: "launches" for workload in ("sync", "fixed", "rotating")}
    with tempfile.TemporaryDirectory(prefix="ryft-cuda-") as temporary:
        workspace = Path(temporary)
        sources = prepare(workspace, baseline)
        sources.update(baseline=baseline, head=revision("HEAD"), input_lockfile=digest(workspace / "Cargo.lock"))
        build(workspace, False, options.check)
        if options.crossover:
            build(workspace, True, options.check)
            workloads["crossover"] = "crossover"
        if not options.check:
            sources["resolved_lockfile"] = digest(workspace / "Cargo.lock")
            if options.cpu is not None:
                os.sched_setaffinity(0, {options.cpu})
            measure(workspace, workloads, options.runs, sources)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise SystemExit(str(error)) from error
