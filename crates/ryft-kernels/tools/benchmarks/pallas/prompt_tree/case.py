"""Read the dense inputs, visit tables and BF16 results exported by the Ryft tree benchmark."""

import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np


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
    if tokens % 128 or tokens > 65536 or channels != 256 or heads % groups:
        raise ValueError("Expected complete 128-token tiles up to 65,536 tokens, 256 channels and evenly grouped heads")

    def matrix(name):
        count = groups if name in ("k", "v", "dk", "dv") else heads
        return read(name, "bf16", (tokens, count, channels))

    inputs = {name: matrix(name) for name in ("q", "k", "v", "dy")}
    inputs["ends"] = read("ends", "u32", (tokens,))
    for name, width in (("forward", 64), ("dq", 32), ("dk", 32), ("dv", 64)):
        windows = 65536 // (256 * width)
        counts = read(f"{name}_counts", "u32", (tokens // 128, windows))
        tiles = read(f"{name}_tiles", "u8", (tokens // 128, windows * 256))
        if np.any(counts > 256):
            raise ValueError(f"{name} has more than 256 visits in a window")

        # Each byte is a tile number relative to its window. Ignore unused bytes after the live prefix.
        live = np.arange(256) < counts[..., None]
        indices = np.arange(windows)[:, None] * 256 + tiles.reshape(-1, windows, 256)
        if np.any(live & (indices >= tokens // width)):
            raise ValueError(f"{name} selects a tile outside the token sequence")
        inputs[f"{name}_tiles"] = tiles
        inputs[f"{name}_counts"] = counts

    expected = {name: matrix(name) for name in ("o", "dq", "dk", "dv")}
    for name in ("max", "norm", "projection"):
        expected[name] = read(name, "f32", (heads, tokens))
    return inputs, expected
