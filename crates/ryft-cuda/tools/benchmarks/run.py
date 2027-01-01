#!/usr/bin/env python3
"""Compare a Git revision of ryft-cuda with the working crate on one DGX Spark."""

import argparse
import hashlib
import json
import os
import re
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
    for name in ("Cargo.lock", "rust-toolchain.toml", "clippy.toml"):
        shutil.copy2(ROOT / name, workspace)

    # Cargo loads every listed member, even for a package-specific build. A glob also matches the baseline launcher,
    # which only this snapshot contains.
    root = (ROOT / "Cargo.toml").read_text()
    root, count = re.subn(r"(?ms)^members\s*=\s*\[.*?\]", 'members = ["crates/ryft*"]', root)
    if count != 1:
        raise ValueError("unexpected workspace membership declaration")

    # The private copy of ryft needs the full dependency table for its optional compiler features.
    (workspace / "Cargo.toml").write_text(root)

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
    shutil.copytree(current / "src/kernels", earlier / "src/kernels")

    # TODO(eaplatanios): Remove this once every useful baseline has `CudaKernelArtifact::with_cluster`. The shared
    # compiler preserves cluster declarations, which earlier launchers cannot store. No benchmark declares a cluster.
    artifacts = earlier / "src/artifacts.rs"
    if "fn with_cluster(" not in artifacts.read_text():
        with artifacts.open("a") as source:
            source.write("""
impl CudaKernelArtifact {
    pub(crate) fn cluster(&self) -> Option<[u32; 3]> {
        None
    }

    pub(crate) fn with_cluster(self, _: [u32; 3]) -> Result<Self, Error> {
        Ok(self)
    }
}
""")

    for name in ("Cargo.toml", "build.rs"):
        shutil.copy2(HERE.parents[1] / name, current)
        shutil.copy2(current / name, earlier)

    # Only this private copy of ryft exposes the second launcher. Never write through a checkout symlink.
    facade = crates / "ryft"
    shutil.copytree(ROOT / "crates/ryft/src", facade / "src")
    shutil.copy2(ROOT / "crates/ryft/Cargo.toml", facade)
    (facade / "examples").symlink_to(ROOT / "crates/ryft/examples", target_is_directory=True)
    with (facade / "Cargo.toml").open("a") as manifest:
        manifest.write('\n[dependencies.ryft-cuda-before]\n'
                       'path = "../ryft-cuda-before"\nfeatures = ["cutile"]\n')
    with (facade / "src/lib.rs").open("a") as library:
        library.write("\npub use ryft_cuda_before as cuda_before;\n")

    for crate in (ROOT / "crates").glob("ryft*"):
        if crate.name not in (current.name, earlier.name, facade.name) and (crate / "Cargo.toml").is_file():
            (crates / crate.name).symlink_to(crate, target_is_directory=True)

    # Cargo checks timestamps in the shared build directory. An older baseline or working tree can otherwise reuse a
    # previous launcher. Refresh both crate roots and copy the example with fresh times.
    for crate in (earlier, current):
        (crate / "src/lib.rs").touch()

    # Hash the private facade and the original CUDA inputs before renaming or instrumenting either launcher.
    sources = {str(path.relative_to(workspace)): digest(path) for crate in (earlier, current, facade)
               for path in [crate / "Cargo.toml", *crate.glob("build.rs"), *sorted((crate / "src").rglob("*.rs"))]}
    manifest = earlier / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace('name = "ryft-cuda"', 'name = "ryft-cuda-before"', 1))

    # Hash the same manifest and sources that the two builds will use, even if the checkout changes.
    example = current / "tools/benchmarks"
    example.mkdir(parents=True)
    tools = {}
    for source in HERE.iterdir():
        if source.suffix in (".rs", ".py", ".patch", ".toml"):
            shutil.copy(source, example)
            tools[source.name] = digest(example / source.name)

    # Only the working copy hosts the example. The baseline must never depend on itself.
    manifest = current / "Cargo.toml"
    text = manifest.read_text()
    target, sections = (example / "benchmark.toml").read_text().split("[features]")
    features, dependencies = sections.split("[dev-dependencies]")
    for header, body in (("[features]", features), ("[dev-dependencies]", dependencies)):
        if text.count(header) != 1:
            raise ValueError(f"missing or repeated {header} in {manifest}")
        text = text.replace(header, header + body.rstrip())
    manifest.write_text(text + "\n" + target)
    return sources, tools


def build(workspace, crossover, check):
    """Build and retain the ordinary executable before patching either temporary graph wrapper."""
    features = "cutile"
    if crossover:
        patch = (workspace / "crates/ryft-cuda/tools/benchmarks/graphs.patch").read_bytes()
        for name in ("ryft-cuda-before", "ryft-cuda"):
            graph = workspace / "crates" / name / "src/graphs.rs"
            subprocess.run(["patch", "-f", "-F", "0", graph], input=patch, cwd=workspace, check=True, timeout=600)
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


def measure(workspace, workloads, runs, sources, tools):
    """Run the builds serially in fresh processes and preserve the logs even when a check fails."""
    output = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=TARGET))
    print(f"Saving results in {output}", flush=True)
    metadata = dict(runs=runs, workloads=workloads, sources=sources, tools=tools,
                    binaries={name: digest(workspace / name) for name in set(workloads.values())},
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
        sources, tools = prepare(workspace, baseline)
        sources.update(baseline=baseline, head=revision("HEAD"), input_lockfile=digest(workspace / "Cargo.lock"))
        build(workspace, False, options.check)
        if options.crossover:
            build(workspace, True, options.check)
            workloads["crossover"] = "crossover"

        if not options.check:
            sources["resolved_lockfile"] = digest(workspace / "Cargo.lock")
            if options.cpu is not None:
                os.sched_setaffinity(0, {options.cpu})
            measure(workspace, workloads, options.runs, sources, tools)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise SystemExit(str(error)) from error
