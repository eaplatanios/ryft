"""Build the six prompt-tree controls in a fresh directory in a private checkout."""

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
    if global_layer or backend != "mosaic":
        source = replace(source, "        #[pipeline(stages = 4)]\n", "", 2)
    if global_layer and backend != "mosaic":
        source = replace(source, "const ROWS: usize = 128;", "const ROWS: usize = 64;")
        source = replace(source, "Each program owns 128 output rows", "Each program owns 64 output rows")
    if backend == "absolute" or (backend == "mosaic" and global_layer):
        # The unrolled window loop has one iteration at offset zero. The runtime loop covers the whole row.
        source = replace(source, "data_type = U8, rank = 2", "data_type = U32, rank = 2", 4)
        source = replace(
            source, "tiles.shape()[1] == tile_counts.shape()[1] * WINDOW_TILES", "tile_counts.shape()[1] == 1", 4
        )
        source = replace(source, "#[bound(WINDOW_TILES)]", "#[bound(tiles.shape()[1])]", 4)
        source = replace(source, "first + (row as u32)", "first + row", 4)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    for path in HERE.glob("*.rs"):
        (args.destination / path.name).write_bytes(path.read_bytes())

    source = SOURCE.read_text()
    for backend in ("mosaic", "cutile", "absolute"):
        for layer in ("local", "global"):
            name = args.destination / f"{backend}_{layer}.rs"
            name.write_text(variant(source, backend, layer == "global"))


if __name__ == "__main__":
    main()
