#!/usr/bin/env python3
"""Measure a resident Pallas forward and backward call on Ryft's prompt tree workload."""

import argparse
import math
import os

from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

import kernels
import reference

from case import read_case


def attention(data, statistics=False):
    """Use the statistics of this forward pass for all three gradients."""
    q, k, v, dy, ends = (data[name] for name in ("q", "k", "v", "dy", "ends"))
    output, maximum, normalizer = kernels.forward(q, k, v, ends, data["forward_tiles"], data["forward_counts"])
    projection = (output.astype(jnp.float32) * dy.astype(jnp.float32)).sum(axis=2).T
    if statistics:
        return {"max": maximum, "norm": normalizer, "projection": projection}

    saved = (maximum, normalizer, projection)
    return {
        "dq": kernels.dq(q, k, v, dy, *saved, ends, data["dq_tiles"], data["dq_counts"]),
        "dk": kernels.dk(q, k, v, dy, *saved, ends, data["dk_tiles"], data["dk_counts"]),
        "dv": kernels.dv(q, k, dy, maximum, normalizer, ends, data["dv_tiles"], data["dv_counts"]),
        "o": output,
    }


def check(outputs, expected):
    """Accumulate errors in chunks to avoid keeping several full FP64 matrices in memory."""
    for name, value in outputs.items():
        actual, target = np.asarray(value), expected[name]
        dtype = jnp.float32 if name in ("max", "norm", "projection") else jnp.bfloat16
        if actual.shape != target.shape or actual.dtype != dtype:
            raise ValueError(f"Unexpected output layout for {name}")
        error, norm = 0.0, 0.0
        for start in range(0, len(actual), 256):
            reference_rows = target[start:start + 256].astype(np.float64)
            difference = actual[start:start + 256].astype(np.float64) - reference_rows
            error += np.square(difference).sum()
            norm += np.square(reference_rows).sum()
        relative = math.sqrt(error / norm) if norm else math.sqrt(error)
        print(f"{name} elements={actual.size} relative_l2={relative:.9g}")
        if not relative < 0.01:
            raise ValueError(f"{name} failed the numerical check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, help="Ryft row-major comparison directory")
    parser.add_argument("--calls", type=int, default=7)
    parser.add_argument("--lower", action="store_true", help="Lower to CUDA without executing")
    args = parser.parse_args()
    if args.calls <= 0:
        parser.error("--calls must be positive")
    if args.case is None:
        inputs = reference.inputs()
        expected = reference.outputs(inputs)
    else:
        inputs, expected = read_case(args.case)

    print(f"jax={jax.__version__} jaxlib={jaxlib.__version__} shape={inputs['q'].shape}")
    if args.lower:
        print("MLIR characters", len(jax.jit(attention).trace(inputs).lower(lowering_platforms=("cuda",)).as_text()))
        return
    if os.environ.get("XLA_FLAGS") != "--xla_gpu_enable_command_buffer=":
        parser.error("set XLA_FLAGS=--xla_gpu_enable_command_buffer= to match the Ryft benchmark")
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError("Expected a single visible GPU")
    print(devices[0].device_kind)
    resident = jax.block_until_ready(jax.device_put(inputs))
    if args.case is not None:
        saved = jax.jit(lambda data: attention(data, statistics=True))(resident)
        check(saved, expected)
        del saved

    start = perf_counter()
    program = jax.jit(attention).lower(resident).compile()
    print(f"compile_s={perf_counter() - start:.4f} memory={program.memory_analysis()}")
    check(jax.block_until_ready(program(resident)), expected)

    # Warm the executable again after the host readback. Release each result outside the following timed interval.
    jax.block_until_ready(program(resident))
    times = []
    for index in range(args.calls):
        start = perf_counter()
        outputs = jax.block_until_ready(program(resident))
        times.append((perf_counter() - start) * 1000)
        if index + 1 < args.calls:
            del outputs
    print(f"calls={args.calls} median_ms={median(times):.6f} min_ms={min(times):.6f} max_ms={max(times):.6f}")
    check(outputs, expected)


if __name__ == "__main__":
    main()
