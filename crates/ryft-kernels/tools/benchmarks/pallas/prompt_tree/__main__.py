#!/usr/bin/env python3
"""Compare resident Pallas attention calls with the Ryft prompt tree controls."""

import argparse
import json
import math
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

import kernels
import reference

from case import read_case


PASSES = ("forward", "dq", "dk", "dv", "backward", "joint")


def attention(data, stage):
    """Use common saved values for independent gradients and this call's statistics for joint execution."""
    q, k, v, dy, ends = (data[name] for name in ("q", "k", "v", "dy", "ends"))
    results = {}
    if stage in ("forward", "statistics", "joint"):
        output, maximum, norm = kernels.forward(q, k, v, ends, data["forward_tiles"], data["forward_counts"])
        if stage == "forward":
            return {"o": output, "max": maximum, "norm": norm}
        results["o"] = output
    else:
        output, maximum, norm = data["o"], data["max"], data["norm"]

    if stage in ("statistics", "backward", "joint"):
        projection = (output.astype(jnp.float32) * dy.astype(jnp.float32)).sum(axis=2).T
        if stage == "statistics":
            return {"max": maximum, "norm": norm, "projection": projection}
    else:
        projection = data["projection"]

    saved = (maximum, norm, projection)
    if stage in ("dq", "backward", "joint"):
        results["dq"] = kernels.dq(q, k, v, dy, *saved, ends, data["dq_tiles"], data["dq_counts"])
    if stage in ("dk", "backward", "joint"):
        results["dk"] = kernels.dk(q, k, v, dy, *saved, ends, data["dk_tiles"], data["dk_counts"])
    if stage in ("dv", "backward", "joint"):
        results["dv"] = kernels.dv(q, k, dy, maximum, norm, ends, data["dv_tiles"], data["dv_counts"])
    return results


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


def measure(stage, data, expected, dense, args):
    """Hold every result in a batch until all its arrays are ready. Release it outside the next interval."""
    call = jax.jit(partial(attention, stage=stage))
    if args.lower:
        print(stage, "MLIR characters", len(call.trace(data).lower(lowering_platforms=("cuda",)).as_text()))
        return

    start = perf_counter_ns()
    program = call.lower(data).compile()
    compile_ns = perf_counter_ns() - start
    print(f"{stage} compile_ns={compile_ns} memory={program.memory_analysis()}")
    outputs = jax.block_until_ready(program(data))
    check(outputs, expected)
    if dense is not None:
        print("Comparing against dense float64")
        check({name: output for name, output in outputs.items() if name in dense}, dense)
    del outputs
    if args.calls == 0:
        return

    if args.profile:
        from nvtx import annotate

    def batch(size):
        return jax.block_until_ready([program(data) for _ in range(size)])

    for size in (1, args.queued) if args.queued else (1,):
        batch(size)
        times = []
        for index in range(args.calls):
            marker = f"tree/{stage}/{size}/{index}"
            with annotate(marker) if args.profile else nullcontext():
                start = perf_counter_ns()
                results = batch(size)
                times.append(perf_counter_ns() - start)
            if index + 1 < args.calls:
                del results
        check(results[-1], expected)
        del results
        record = dict(stage=stage, shape=data["q"].shape, calls=args.calls, batch_size=size, batch_ns=times,
                      median_ms=median(times) / (size * 1e6), min_ms=min(times) / (size * 1e6),
                      max_ms=max(times) / (size * 1e6), reverse=args.reverse, profile=args.profile)
        print("pallas", json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", type=Path, help="Ryft row-major comparison directory")
    source.add_argument("--channels", type=int, choices=(256, 512), default=256, help="Generated example width")
    parser.add_argument("--pass", dest="stage", choices=(*PASSES, "all"), default="joint")
    parser.add_argument("--calls", type=int, default=7, help="Timed samples per pass, zero for checks only")
    parser.add_argument("--queued", type=int, default=0, help="Also time batches of this many resident calls")
    parser.add_argument("--reverse", action="store_true", help="Reverse pass order")
    parser.add_argument("--reference", action="store_true", help="Check an export against dense float64")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lower", action="store_true", help="Lower to CUDA without executing")
    mode.add_argument("--profile", action="store_true", help="Mark each timed batch with NVTX")
    args = parser.parse_args()
    if args.calls < 0 or args.queued < 0 or args.queued == 1:
        parser.error("--calls must be nonnegative and --queued must be zero or at least two")
    if args.case is None and (args.stage != "joint" or args.reference):
        parser.error("standalone passes and --reference require --case")
    if not args.lower:
        if os.environ.get("XLA_FLAGS") != "--xla_gpu_enable_command_buffer=":
            parser.error("set XLA_FLAGS=--xla_gpu_enable_command_buffer= to match the Ryft benchmark")
        devices = jax.devices()
        if len(devices) != 1 or devices[0].platform != "gpu":
            raise RuntimeError("Expected a single visible GPU")
        print(devices[0].device_kind)

    dense = None
    if args.case is None:
        inputs = reference.inputs(args.channels)
        expected = reference.outputs(inputs)
    else:
        inputs, expected = read_case(args.case)
        if args.reference:
            if len(inputs["q"]) > 2048:
                parser.error("--reference is limited to 2,048 tokens")
            dense = reference.outputs(inputs)
        if args.stage not in ("forward", "joint"):
            inputs.update({name: expected[name] for name in ("o", "max", "norm", "projection")})

    print(f"jax={jax.__version__} jaxlib={jaxlib.__version__} shape={inputs['q'].shape}")
    resident = inputs if args.lower else jax.block_until_ready(jax.device_put(inputs))
    if not args.lower and args.case is not None and args.stage in ("joint", "all"):
        check(jax.jit(partial(attention, stage="statistics"))(resident), expected)

    stages = PASSES if args.stage == "all" else (args.stage,)
    for stage in reversed(stages) if args.reverse else stages:
        measure(stage, resident, expected, dense, args)
    if not args.lower:
        memory = devices[0].memory_stats() or {}
        print("peak_bytes_in_use", memory.get("peak_bytes_in_use"))


if __name__ == "__main__":
    main()
