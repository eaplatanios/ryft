#!/usr/bin/env python3
"""Measure complete JAX attention callers on the three snapshots exported by the Rust benchmark."""

import hashlib
import json
import os

from pathlib import Path
from time import perf_counter_ns as clock

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from jax.experimental import serialize_executable


def load(directory, seeds):
    """Match the Rust sample_digest including shape, element type and independent host output."""
    digest = hashlib.sha256()
    result = []
    pool = (8, 4, 16, 128)
    query = (2, 32, 128)
    for seed in seeds:
        arrays = []
        for i, shape in enumerate((query, pool, pool, (2, 1, 2), (2, 1), query)):
            if i in (0, 5):
                digest.update((5 if i == 0 else 1).to_bytes(8, "little"))
            name, dtype = ("u32", np.uint32) if i in (3, 4) else ("bf16", jnp.bfloat16)
            data = (directory / f"{seed}-{i}").read_bytes()
            for value in ((name + str(list(shape))).encode(), data):
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(value)
            arrays.append(np.frombuffer(data, dtype=dtype).reshape(shape))
        result.append((jax.device_put(tuple(arrays[:-1])), arrays[-1].astype(np.float32)))
    return result, digest.hexdigest()


def attention(implementation):
    """Gather both pages per row and mask padding in the same compiled call as attention."""
    def decode(query, keys, values, table, lengths):
        live = jnp.arange(32, dtype=jnp.uint32) < lengths

        def gather(pool):
            tiles = pool.transpose(1, 2, 0, 3)[table.reshape(2, 2)]
            return jnp.where(live[:, :, None, None], tiles.reshape(2, 32, 8, 128), 0)

        keys, values = gather(keys), gather(values)
        result = jax.nn.dot_product_attention(
            query[:, None], keys, values, mask=live[:, None, None, :], implementation=implementation
        )
        return jnp.where((lengths > 0)[:, :, None], result[:, 0], 0)

    return jax.jit(decode)


def measure(name, inputs, held_out):
    """Keep transfers and output qualification outside the resident submit-through-completion samples."""
    start = clock()
    caller = attention(name)
    compiled = caller.lower(*inputs[0][0]).compile()
    compile_ns = clock() - start
    errors = []
    for args, expected in inputs + held_out:
        actual = np.asarray(caller(*args), dtype=np.float32)
        if actual.shape != expected.shape:
            raise ValueError(f"unexpected result shape {actual.shape}")
        errors.append(int(np.count_nonzero(~(np.abs(actual - expected) <= np.abs(expected) / 128))))

    samples = []
    for i in range(104):
        args = inputs[i % 2][0]
        start = clock()
        caller(*args).block_until_ready()
        elapsed = clock() - start
        if i >= 8:
            samples.append(elapsed)
    start = clock()
    artifact = serialize_executable.serialize(compiled)
    restored = serialize_executable.deserialize_and_load(*artifact)
    reload_ns = clock() - start
    for args, expected in held_out:
        actual = np.asarray(restored(*args), dtype=np.float32)
        errors.append(int(np.count_nonzero(~(np.abs(actual - expected) <= np.abs(expected) / 128))))
    return dict(compile_ns=compile_ns, reload_ns=reload_ns, errors=errors, samples_ns=samples,
                scratch_bytes=compiled.memory_analysis().temp_size_in_bytes,
                artifact_bytes=len(artifact[0]))


def main():
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise ValueError("select exactly one GPU")
    if os.environ["XLA_FLAGS"] != "--xla_gpu_enable_command_buffer=":
        raise ValueError("disable command buffers for both callers")
    directory = Path(os.environ["RYFT_BOUNDARY_INPUTS"])
    inputs, seeds = load(directory, [0, 1])
    held_out, validation = load(directory, [2])
    jax.block_until_ready([args for args, _ in inputs + held_out])
    names = ["xla", "cudnn"]
    if os.environ.get("RYFT_BOUNDARY_ORDER") == "reverse":
        names.reverse()
    for name in names:
        row = dict(provider=name, jax=jax.__version__, jaxlib=jaxlib.__version__, device=jax.devices()[0].device_kind,
                   visible=os.environ["CUDA_VISIBLE_DEVICES"], seeds=seeds, held_out=validation)
        try:
            row.update(measure(name, inputs, held_out))
        except (ValueError, RuntimeError, NotImplementedError) as error:
            row["rejection"] = str(error)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
