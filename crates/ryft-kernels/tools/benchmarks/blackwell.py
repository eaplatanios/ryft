#!/usr/bin/env python3
"""Check native Blackwell bindings or compare them with Tile IR in the private CUDA test workspace."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import run


def prepare(workspace):
    """Register the fixtures only in the disposable copy so they can share the driver's test context."""
    tools = workspace / "crates/ryft-kernels/tools/benchmarks"
    source = workspace / "crates/ryft-cuda/src"
    cutile = source / "kernels/cutile"
    tests = cutile / "benchmarks"
    shutil.copytree(tools / "blackwell", tests)
    shutil.copy(tools / "kernels/attention.rs", tests / "portable.rs")
    with (cutile / "mod.rs").open("a") as file:
        file.write("\n#[cfg(test)]\nmod benchmarks;\n")
    with (source / "lib.rs").open("a") as file:
        file.write("\n#[cfg(test)]\nextern crate self as ryft_cuda;\n")


def main():
    """Run host checks first. Hardware runs compare both candidate orders with the same compiled test binary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", action="store_true", help="assemble and restore all attention targets")
    parser.add_argument("--execute", action="store_true", help="compare warmed launches on the first visible GPU")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ryft-blackwell-") as directory:
        workspace = run.copy_workspace(Path(directory))
        prepare(workspace)
        run.resolve_workspace(workspace, "ryft-cuda")
        command = ["cargo", "test", "--locked", "--release", "-p", "ryft-cuda", "--features", "cutile", "--lib"]
        env = dict(os.environ, CARGO_TARGET_DIR=str(run.TARGET))
        env.pop("RYFT_BLACKWELL_REVERSE", None)

        def check(name, *flags):
            """Select the requested tests and expose their launch measurements."""
            subprocess.run([*command, "--", "cutile::benchmarks::" + name, "--test-threads=1", "--nocapture", *flags],
                           cwd=workspace, env=env, check=True, timeout=600)

        check("")
        if args.assemble:
            check("attention::tests::test_paged_attention_compilation", "--ignored")
        if args.execute:
            for order in ("forward", "reverse"):
                print(f"Candidate order {order}", flush=True)
                if order == "reverse":
                    env["RYFT_BLACKWELL_REVERSE"] = "1"
                check("", "--ignored", "--skip", "test_paged_attention_compilation")


if __name__ == "__main__":
    main()
