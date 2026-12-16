#!/usr/bin/env python3
"""Compare Pallas Mosaic GPU tensor-memory products and JAX/XLA on a single Blackwell GPU."""

import argparse
import hashlib
import json
import os

from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns as clock

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from jax.experimental import pallas as pl
from jax.experimental import serialize_executable
from jax.experimental.pallas import mosaic_gpu as gpu

from analyze_tensor import CASES, DIGEST, M, K, N, SAMPLES, WARMUP, XLA_FLAGS, p95


def samples(products):
    """Compute both seeds in integer arithmetic and match Ryft's sample_digest byte for byte."""
    digest = hashlib.sha256()
    cases = []
    for seed in (0, 1):
        args = []
        expected = np.zeros((M, N), dtype=np.int32)
        for pair in range(products):
            offset = 2 * seed + pair
            a = (73 * np.arange(M * K, dtype=np.int32).reshape(M, K) + 37 * offset) % 251 - 125
            b = (131 * np.arange(K * N, dtype=np.int32).reshape(K, N) + 97 * offset) % 251 - 125
            expected += a @ b
            args.extend([a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)])
        expected = expected.astype(np.float32)
        cases.append((args, expected))

        for arrays, dtype in ((args, "bf16"), ([expected], "f32")):
            digest.update(len(arrays).to_bytes(8, "little"))
            for x in arrays:
                for payload in ((dtype + str(list(x.shape))).encode(), x.tobytes()):
                    digest.update(len(payload).to_bytes(8, "little"))
                    digest.update(payload)

    if digest.hexdigest() != DIGEST[products]:
        raise ValueError(f"Inputs or integer reference differ from Ryft: {digest.hexdigest()}")
    return cases


def ordinary(*inputs):
    """Use the same `BF16` operands and `F32` accumulation as the ordinary Ryft control."""
    def dot(a, b):
        return jnp.matmul(a, b, preferred_element_type=jnp.float32)

    first = dot(*inputs[:2])
    return first if len(inputs) == 2 else first + dot(*inputs[2:])


def pallas(products, mode):
    """Keep each pair of operands resident until the last MMA completes in this single warpgroup."""
    # Both transforms use 32-byte swizzles since one `BF16` K tile is 16 elements.
    layout = (gpu.TilingTransform((8, 16)), gpu.SwizzleTransform(32))

    def body(*refs, left, right, acc, ready, done):
        *inputs, output = refs

        def transfer(i):
            gpu.copy_gmem_to_smem(inputs[2 * i], left.at[i], ready.at[i])
            gpu.copy_gmem_to_smem(inputs[2 * i + 1], right.at[i], ready.at[i])

        def issue(i):
            gpu.barrier_wait(ready.at[i])

            # The serial case waits after each MMA. The other cases have disjoint operand slots and can overlap the
            # second transfer with the first MMA.
            last = i == products - 1
            barrier = done if last or mode == "serial" else None
            gpu.tcgen05_mma(acc, left.at[i], right.at[i], barrier, accumulate=i != 0)
            if mode == "serial" and not last:
                gpu.barrier_wait(done)

        if mode == "warp":
            @gpu.warp_map
            def split(warp):
                @pl.when(warp == 0)
                def produce():
                    for i in range(products):
                        transfer(i)

                @pl.when(warp == 1)
                def consume():
                    for i in range(products):
                        issue(i)
        else:
            for i in range(products):
                transfer(i)
                issue(i)

        gpu.barrier_wait(done)
        output[...] = gpu.async_load_tmem(acc)
        gpu.wait_load_tmem()

    body.__name__ = f"mgpu_tcgen05_{products}_{mode}"
    return gpu.kernel(
        body, out_type=jax.ShapeDtypeStruct((M, N), jnp.float32),
        grid=(1,), grid_names=("tile",), num_threads=1, thread_name="wg",
        compiler_params=gpu.CompilerParams(lowering_semantics=gpu.LoweringSemantics.Warpgroup),
        scratch_types=dict(
            left=gpu.SMEM((products, M, K), jnp.bfloat16, transforms=layout),
            right=gpu.SMEM((products, K, N), jnp.bfloat16, transforms=layout),
            acc=gpu.TMEM((M, N), jnp.float32),
            ready=gpu.Barrier(num_arrivals=2, num_barriers=products),
            done=gpu.Barrier(num_arrivals=1, orders_tensor_core=True),
        ),
    )


def check(program, args, sample):
    """Check the full output and fresh copies of every preserved input outside the timed call."""
    original, expected = sample
    result = np.asarray(program(*args).block_until_ready())
    np.testing.assert_array_equal(result, expected, strict=True)
    if result.tobytes() != expected.tobytes():
        raise ValueError("output representation differs")
    for actual, source in zip(args, original, strict=True):
        if np.asarray(actual.copy()).tobytes() != source.tobytes():
            raise ValueError("input bytes changed")


def measure(options):
    """Compile and reload each case once, then rotate call order with the first seed resident."""
    jax.config.update("jax_enable_compilation_cache", False)
    if options.profile:
        from nvtx import annotate
    if not options.lower:
        if len(devices := jax.devices("gpu")) != 1:
            raise ValueError("select a single GPU using CUDA_VISIBLE_DEVICES")

        device, = devices
        flags = os.environ.get("XLA_FLAGS")
        if flags != XLA_FLAGS:
            raise ValueError(f"expected XLA_FLAGS={XLA_FLAGS}")
        print(json.dumps(dict(jax=jax.__version__, jaxlib=jaxlib.__version__, gpu=device.device_kind,
                              visible=os.environ.get("CUDA_VISIBLE_DEVICES"), xla_flags=flags)))

    for products, names in CASES.items():
        cases = samples(products)
        variants = names[::-1] if options.reverse else names
        programs = []
        for name in variants:
            print(f"Compiling {name} ({products})", flush=True)
            f = jax.jit(ordinary if name == "xla" else pallas(products, name))
            if options.lower:
                print(len(f.trace(*cases[0][0]).lower(lowering_platforms=("cuda",)).as_text()), "MLIR chars")
                continue

            start = clock()
            compiled = f.lower(*[jax.ShapeDtypeStruct(x.shape, x.dtype) for x in cases[0][0]]).compile()
            compile_ns = clock() - start

            start = clock()
            serialized = serialize_executable.serialize(compiled)
            artifact_bytes = len(serialized[0])
            compiled = serialize_executable.deserialize_and_load(*serialized)
            reload_ns = clock() - start

            values = jax.block_until_ready(jax.device_put(cases[0][0], may_alias=False))
            record = dict(variant=name, products=products, reverse=options.reverse, profile=options.profile,
                          samples_sha256=DIGEST[products], artifact_bytes=artifact_bytes, reload_ns=reload_ns,
                          compile_ns=compile_ns, temporary_bytes=compiled.memory_analysis().temp_size_in_bytes,
                          rows=M, contraction=K, columns=N, host_ns=[])
            programs.append((compiled, values, record))

        if options.lower:
            continue

        for compiled, values, record in programs:
            print("Checking", record["variant"], flush=True)
            check(compiled, values, cases[0])
        for i in range(WARMUP + SAMPLES):
            for j in range(len(programs)):
                compiled, values, record = programs[(i + j) % len(programs)]
                marker = f"tm/{products}/{record['variant']}/{i - WARMUP}"
                with annotate(marker) if options.profile and i >= WARMUP else nullcontext():
                    start = clock()
                    result = compiled(*values).block_until_ready()
                    elapsed = clock() - start
                if i >= WARMUP:
                    record["host_ns"].append(elapsed)
                del result

        for compiled, values, _ in programs:
            check(compiled, values, cases[0])
        for compiled, _, record in programs:
            replacement = jax.block_until_ready(jax.device_put(cases[1][0], may_alias=False))
            check(compiled, replacement, cases[1])
            times = record["host_ns"]
            record.update(validated=True, preserved_inputs=True, median_ns=median(times), p95_ns=p95(times))
            print("tensor_memory", json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lower", action="store_true", help="CUDA lowering smoke test without a GPU")
    mode.add_argument("--profile", action="store_true", help="mark timed calls with NVTX for Nsight Systems")
    mode.add_argument("--reverse", action="store_true", help="reverse compilation and measurement order")
    measure(parser.parse_args())
