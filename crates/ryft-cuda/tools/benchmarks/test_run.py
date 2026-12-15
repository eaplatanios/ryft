"""Check the temporary CUDA benchmark workspace without building or loading the CUDA driver."""

import json
import tempfile
import unittest
from pathlib import Path

import run


class WorkspaceTests(unittest.TestCase):
    """Resolve the paired launcher example using Cargo's view of the private manifests."""

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            sources, tools = run.prepare(workspace, "HEAD")
            self.assertFalse((workspace / "crates/experimental").exists())
            metadata = json.loads(run.command(
                "cargo", "metadata", "--offline", "--no-deps", "--format-version", "1", cwd=workspace,
            ))
            packages = {package["name"]: package for package in metadata["packages"]}
            self.assertNotIn("ryft-experimental", packages)
            current = packages["ryft-cuda"]
            earlier = packages["ryft-cuda-before"]

            # Only the working launcher owns the example and links the baseline as a development dependency.
            example, = (target for target in current["targets"] if target["name"] == "launches")
            self.assertEqual(example["kind"], ["example"])
            self.assertEqual(example["required-features"], ["cutile"])
            self.assertIn("benchmark-crossover", current["features"])
            self.assertNotIn("benchmark-crossover", earlier["features"])
            self.assertNotIn("launches", [target["name"] for target in earlier["targets"]])
            dependency, = (item for item in current["dependencies"] if item["name"] == earlier["name"])
            self.assertEqual(dependency["kind"], "dev")
            self.assertEqual(dependency["features"], ["cutile"])
            self.assertEqual(Path(dependency["path"]), Path(earlier["manifest_path"]).parent)

            # Both hashes describe the original package. The benchmark additions have their own recorded inputs.
            original = run.digest(run.HERE.parents[1] / "Cargo.toml")
            for name in ("ryft-cuda", "ryft-cuda-before"):
                self.assertEqual(sources[f"crates/{name}/Cargo.toml"], original)
            fixture = Path(example["src_path"]).parent
            for name in ("main.rs", "device.rs", "crossover.rs", "graphs.patch", "benchmark.toml"):
                self.assertEqual(tools[name], run.digest(fixture / name))
                self.assertEqual(tools[name], run.digest(run.HERE / name))


if __name__ == "__main__":
    unittest.main()
