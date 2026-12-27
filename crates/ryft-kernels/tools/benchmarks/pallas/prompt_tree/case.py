"""Read the dense inputs, visit tables and BF16 results exported by the Ryft tree benchmark."""

import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np


def visit_width(name, channels):
    """The global layer halves the visit width to stage twice as many channels."""
    return (32 if name in ("dq", "dk") else 64) * 256 // channels


def _merge_rows(tiles, live):
    """A tensor core block processes 128 rows. Visit the ordered union of the two 64-row lists once."""
    rows, windows, width = live.shape
    active = np.zeros((rows // 2, windows, width), dtype=bool)
    row, window, slot = np.nonzero(live)
    active[row // 2, window, tiles.reshape(live.shape)[row, window, slot]] = True
    counts = active.sum(axis=2, dtype=np.uint32)
    indices = np.argsort(~active, axis=2, kind="stable").astype(np.uint8)
    return indices.reshape(rows // 2, -1), counts


def read_case(directory: Path):
    """Map the arrays read-only in row-major order and check all tile addresses used by the kernels."""
    manifest = json.loads((directory / "manifest.json").read_text())
    dtypes = {"bf16": np.dtype(jnp.bfloat16), "u32": np.dtype("<u4"), "f32": np.dtype("<f4"), "u8": np.dtype("u1")}

    def read(name, dtype, shape):
        path = directory / f"{name}.bin"
        if manifest.get(name) != {"file": path.name, "dtype": dtype, "shape": list(shape)}:
            raise ValueError(f"Expected {name} to be a {dtype} array of shape {shape}")
        element = dtypes[dtype]
        if path.stat().st_size != math.prod(shape) * element.itemsize:
            raise ValueError(f"Incorrect byte length for {path.name}")
        return np.memmap(path, mode="r", dtype=element, shape=shape, order="C")

    tokens, heads, channels = manifest["q"]["shape"]
    groups = manifest["k"]["shape"][1]
    if any(type(n) is not int or n <= 0 for n in (tokens, heads, channels, groups)):
        raise ValueError("Expected positive integer matrix dimensions")
    if tokens % 128 or tokens > 65536 or channels not in (256, 512) or heads % groups:
        raise ValueError("Expected complete 128-token tiles up to 65,536 tokens, 256 or 512 channels and grouped heads")

    def matrix(name):
        count = groups if name in ("k", "v", "dk", "dv") else heads
        return read(name, "bf16", (tokens, count, channels))

    inputs = {name: matrix(name) for name in ("q", "k", "v", "dy")}
    inputs["ends"] = read("ends", "u32", (tokens,))
    for name in ("forward", "dq", "dk", "dv"):
        width = visit_width(name, channels)
        rows, windows = manifest[f"{name}_counts"]["shape"]
        if rows != tokens // 128 and not (channels == 512 and rows == tokens // 64):
            raise ValueError(f"Invalid output tile count for {name}")
        if windows not in (math.ceil(tokens / (256 * width)), 65536 // (256 * width)):
            raise ValueError(f"Invalid window count for {name}")
        counts = read(f"{name}_counts", "u32", (rows, windows))
        tiles = read(f"{name}_tiles", "u8", (rows, windows * 256))
        if np.any(counts > 256):
            raise ValueError(f"{name} has more than 256 visits in a window")

        # Each byte is a tile number relative to its window. Ignore unused bytes after the live prefix.
        live = np.arange(256) < counts[..., None]
        indices = np.arange(windows)[:, None] * 256 + tiles.reshape(-1, windows, 256)
        if np.any(live & (indices >= tokens // width)):
            raise ValueError(f"{name} selects a tile outside the token sequence")
        visits = counts.sum()
        if rows == tokens // 64:
            tiles, counts = _merge_rows(tiles, live)
        print(f"{name} source_visits={visits} source_rows={tokens // rows} "
              f"visits={counts.sum()} rows=128 width={width}")
        inputs[f"{name}_tiles"] = tiles
        inputs[f"{name}_counts"] = counts

    expected = {name: matrix(name) for name in ("o", "dq", "dk", "dv")}
    for name in ("max", "norm", "projection"):
        expected[name] = read(name, "f32", (heads, tokens))
    return inputs, expected
