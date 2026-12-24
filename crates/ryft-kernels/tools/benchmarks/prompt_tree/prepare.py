"""Build the prompt-tree controls in a fresh directory in a private checkout."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "ryft/examples/kernels/prompt_tree_attention/kernels.rs"


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} copies of {old!r} in {SOURCE}")
    return text.replace(old, new)


def variant(source, backend, global_layer):
    """Preserve the example's mask and arithmetic in both directions for every implementation."""
    members = 8 if global_layer else 2
    source = replace(source, "use super::MEMBERS;", f"const MEMBERS: usize = {members};")
    if backend != "mosaic":
        source = replace(source, "        #[pipeline(stages = STAGES)]\n", "", 2)
        source = replace(source, ", const STAGES: usize", "", 2)
    if global_layer and backend != "mosaic":
        source = replace(source, "const ROWS: usize = 128;", "const ROWS: usize = 64;")
        source = replace(source, "Each program owns 128 output rows", "Each program owns 64 output rows")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    for path in HERE.glob("*.rs"):
        (args.destination / path.name).write_bytes(path.read_bytes())

    (args.destination / "fused.rs").write_bytes(SOURCE.with_name("fused.rs").read_bytes())
    source = SOURCE.read_text()
    for backend in ("mosaic", "cutile"):
        for layer in ("local", "global"):
            name = args.destination / f"{backend}_{layer}.rs"
            name.write_text(variant(source, backend, layer == "global"))


if __name__ == "__main__":
    main()
