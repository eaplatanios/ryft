"""A small branching forest and an independent dense float64 attention reference."""

import jax.numpy as jnp
import numpy as np

from case import visit_width


def inputs(channels=256):
    """Match the shared prefix, independent prompt and single-token prompt in the Rust CUDA example."""
    ends = np.empty(256, dtype=np.uint32)
    ends[:16] = 192
    ends[16:99] = 99
    ends[99:192] = 192
    ends[192:255] = 255
    ends[255] = 256

    def matrix(heads, state):
        values = np.empty(len(ends) * heads * channels, dtype=np.float32)
        for index in range(values.size):
            state = (state * 1664525 + 1013904223) % (1 << 32)
            values[index] = (state >> 16) / 262144.0 - 0.125
        return jnp.asarray(values.reshape(len(ends), heads, channels), dtype=jnp.bfloat16)

    data = dict(q=matrix(2, 1), k=matrix(1, 2), v=matrix(1, 3), dy=matrix(2, 4), ends=jnp.asarray(ends))
    tokens = np.arange(len(ends))
    allowed = (tokens[:, None] >= tokens) & (tokens[:, None] < ends)
    for name in ("forward", "dq", "dk", "dv"):
        width = visit_width(name, channels)
        mask = allowed.T if name in ("dk", "dv") else allowed
        active = mask.reshape(len(ends) // 128, 128, -1, width).any(axis=(1, 3))

        tiles = np.zeros((len(active), 256), dtype=np.uint8)
        counts = np.zeros((len(active), 1), dtype=np.uint32)
        for row, selected in enumerate(active):
            indices = np.flatnonzero(selected)
            tiles[row, :len(indices)] = indices
            counts[row, 0] = len(indices)
        data[f"{name}_tiles"] = jnp.asarray(tiles)
        data[f"{name}_counts"] = jnp.asarray(counts)
    return data


def outputs(data):
    """Compute the output and all three gradients without consulting the visit tables or saved statistics."""
    q, k, v, dy = (np.asarray(data[name], dtype=np.float64).swapaxes(0, 1) for name in ("q", "k", "v", "dy"))
    groups, length, channels = k.shape
    members = len(q) // groups
    k = np.repeat(k, members, axis=0)
    v = np.repeat(v, members, axis=0)

    i = np.arange(length)
    allowed = (i[:, None] >= i) & (i[:, None] < np.asarray(data["ends"]))
    scores = np.where(allowed, q @ k.swapaxes(1, 2), -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    output = weights @ v
    projection = (dy * output).sum(axis=-1, keepdims=True)
    derivative = weights * (dy @ v.swapaxes(1, 2) - projection)

    def grouped(x):
        return x.reshape(groups, members, length, channels).sum(axis=1).swapaxes(0, 1)

    return dict(
        o=output.swapaxes(0, 1),
        dq=(derivative @ k).swapaxes(0, 1),
        dk=grouped(derivative.swapaxes(1, 2) @ q),
        dv=grouped(weights.swapaxes(1, 2) @ dy),
    )
