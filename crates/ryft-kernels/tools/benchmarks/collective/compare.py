#!/usr/bin/env python3
"""Two-rank `BF16` all-gather plus `FP32` product on one host. Run XLA and native controls in separate processes."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import secrets

from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock
from uuid import UUID

import numpy as np

from ml_dtypes import bfloat16 as bf16

from summarize import CASES


def devices():
    """Record the ordered physical devices assigned by CUDA and verify peer access both ways."""
    driver = ct.CDLL("libcuda.so.1")

    def check(call, *arguments):
        status = call(*arguments)
        if status:
            raise ValueError(f"{call.__name__} returned CUDA error {status}")

    check(driver.cuInit, 0)
    count = ct.c_int()
    check(driver.cuDeviceGetCount, ct.byref(count))
    if count.value != 2:
        raise ValueError("select two peer GPUs with CUDA_VISIBLE_DEVICES")

    ranks = [ct.c_int(), ct.c_int()]
    for ordinal, rank in enumerate(ranks):
        check(driver.cuDeviceGet, ct.byref(rank), ordinal)
    uuids = []
    for local, peer in (ranks, ranks[::-1]):
        available = ct.c_int()
        check(driver.cuDeviceCanAccessPeer, ct.byref(available), local, peer)
        if not available.value:
            raise ValueError("the selected devices lack bidirectional peer access")

        identity = (ct.c_ubyte * 16)()
        check(driver.cuDeviceGetUuid_v2, ct.byref(identity), local)
        uuids.append(str(UUID(bytes=bytes(identity))))
    return uuids


def digest(array):
    """Hash the exact resident operand layout."""
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def operands(size):
    """Two dense input generations and two distinct right-hand shards with exact integer arithmetic.

    The 251-column period in each right-hand shard cuts the CPU oracle's work. Independent draws for all K
    entries and both ranks exercise different products on the two devices.
    Every partial sum has magnitude at most 9K, well within the integer range of `FP32`.
    """
    rng = np.random.default_rng(669)

    def values(shape):
        return rng.integers(-3, 4, size=shape, dtype=np.int8).astype(bf16)

    left = [values((2 * size, size)) for _ in range(2)]
    tiles = [values((size, min(251, size))) for _ in range(2)]
    right = [np.tile(tile, (1, math.ceil(size / tile.shape[1])))[:, :size].copy() for tile in tiles]
    references = [[a.astype(np.float32) @ b.astype(np.float32) for b in tiles] for a in left]
    return left, right, references


def check(actual, expected, label):
    """Validate every element, including the shapes and types exposed to consumers."""
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError(f"mismatched {label} at {actual.shape}, {actual.dtype}")


class Xla:
    """Compare one explicit collective and product with a separate blocking collective and product."""

    def __init__(self, left, right, backend, output):
        import jax
        import jaxlib
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        jax.config.update("jax_enable_compilation_cache", False)
        self.jax = jax
        pallas = backend == "pallas"
        self.names = CASES["pallas" if pallas else "xla"]
        self.devices = jax.local_devices(backend="cpu" if backend == "cpu" else "gpu")
        if len(self.devices) != 2:
            raise ValueError("expected exactly two addressable devices")
        # JAX 0.12.1 compares the characters of the Pallas collective axis name with the mesh axes.
        axis = "x" if pallas else "rank"
        mesh = Mesh(np.asarray(self.devices), (axis,))
        rows, columns, both = P(axis, None), P(None, axis), P()

        def place(x, spec):
            return jax.device_put(x, NamedSharding(mesh, spec), may_alias=False)

        self.left = [place(a, rows) for a in left]
        self.right = place(np.concatenate(right, axis=1), columns)
        jax.block_until_ready((self.left, self.right))
        self.info = dict(jax=jax.__version__, jaxlib=jaxlib.__version__,
                         devices=[device.device_kind for device in self.devices], executables={})

        def compile_case(name, call, specs, outputs, *operands):
            mapped = jax.shard_map(call, mesh=mesh, in_specs=specs, out_specs=outputs, check_vma=False)
            start = clock()
            program = jax.jit(mapped).lower(*operands).compile()
            compile_ns = clock() - start

            hlo = program.as_text()
            with output.with_suffix(f".{name}.hlo").open("x") as file:
                file.write(hlo)
            if name != "product" and pallas and 'custom_call_target="mosaic_gpu_v2"' not in hlo:
                raise ValueError("missing Pallas Mosaic GPU gather")
            if name != "product" and not pallas and "all-gather" not in hlo:
                raise ValueError("missing explicit XLA all-gather")

            memory = program.memory_analysis()
            self.info["executables"][name] = dict(
                compile_ns=compile_ns, hlo_sha256=hashlib.sha256(hlo.encode()).hexdigest(),
                temporary_bytes=memory.temp_size_in_bytes, argument_bytes=memory.argument_size_in_bytes,
                result_bytes=memory.output_size_in_bytes, alias_bytes=memory.alias_size_in_bytes,
            )
            return program

        def gather(a):
            if pallas:
                from jax.experimental.pallas.ops.gpu import all_gather_mgpu

                return all_gather_mgpu.all_gather(a, axis_name=axis)
            return jax.lax.all_gather(a, axis, axis=0, tiled=True)

        def product(a, b):
            return jnp.matmul(a, b, preferred_element_type=jnp.float32)

        def ordinary(a, b):
            received = gather(a)
            return received, product(received, b)

        self.ordinary = compile_case("ordinary", ordinary, (rows, columns), (both, columns), self.left[0], self.right)
        self.gather = compile_case("gather", gather, (rows,), both, self.left[0])
        full = jax.ShapeDtypeStruct(left[0].shape, jnp.bfloat16, sharding=NamedSharding(mesh, both))
        self.product = compile_case("product", product, (both, columns), columns, full, self.right)

    def run(self, name, generation):
        """Synchronize both outputs on both devices before ending a call."""
        a = self.left[generation]
        if name == self.names[0]:
            return self.jax.block_until_ready(self.ordinary(a, self.right))
        received = self.jax.block_until_ready(self.gather(a))
        return received, self.jax.block_until_ready(self.product(received, self.right))

    def read(self, rank, result):
        """Check a fresh device copy so earlier host materializations cannot hide changed inputs."""
        device = self.devices[rank]

        def shard(array):
            (local,) = [s for s in array.addressable_shards if s.device == device]
            return np.asarray(local.data.copy())

        return [shard(a) for a in self.left], shard(self.right), *(shard(a) for a in result)

    def close(self):
        """Record the allocator once results have been released. JAX itself owns the GPU contexts."""
        for device in self.devices:
            stats = device.memory_stats() or {}
            self.info.setdefault("memory", []).append({k: stats.get(k) for k in
                                                       ("bytes_in_use", "peak_bytes_in_use", "bytes_reserved")})


class Native:
    """NCCL AllGather and cuBLAS using the same inputs, outputs, layouts, streams and events in each case."""

    names = CASES["native"]

    def __init__(self, left, right, library):
        self.size = size = right[0].shape[0]
        lib = self.lib = ct.CDLL(str(library.resolve()))
        integer, pointer = ct.c_int, ct.c_void_p
        for fn, signature in [(lib.initialize, [integer, ct.POINTER(integer)]),
                              (lib.upload, [integer] + [pointer] * 3),
                              (lib.execute, [integer, integer]),
                              (lib.download, [integer] + [pointer] * 5), (lib.poison, []), (lib.close_ranks, [])]:
            fn.argtypes = signature
            fn.restype = None
        lib.download.restype = ct.c_longlong

        versions = (integer * 4)()
        lib.initialize(size, versions)
        self.info = dict(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                         versions=dict(zip(("nccl", "runtime", "driver", "cublas"), versions)),
                         resident_bytes_per_rank=size * size * 18, free_memory_drop={})
        for rank in range(2):
            lib.upload(rank, *(a[rank * size:].ctypes.data for a in left), right[rank].ctypes.data)

    def run(self, name, generation):
        """The native call waits for the two compute streams, including their NCCL dependencies."""
        self.lib.execute(self.names.index(name), generation)

    def read(self, rank, result):
        """Copy back all operands and both complete outputs after the call has synchronized."""
        n = self.size
        first, second, weight = [np.empty((n, n), dtype=bf16) for _ in range(3)]
        gathered = np.empty((2 * n, n), dtype=bf16)
        output = np.empty((2 * n, n), dtype=np.float32)
        delta = self.lib.download(rank, *(a.ctypes.data for a in (first, second, weight, gathered, output)))
        self.info["free_memory_drop"][rank] = delta
        return [first, second], weight, gathered, output

    def close(self):
        """Release both communicators while both device contexts remain alive."""
        self.lib.close_ranks()


def validate(engine, name, generation, left, right, references):
    """Check both rank-ordered gathers, output shards and input storage after completion."""
    if isinstance(engine, Native):
        engine.lib.poison()
    size = right[0].shape[0]
    result = engine.run(name, generation)

    for rank in range(2):
        inputs, weight, gathered, product = engine.read(rank, result)
        for actual, original in zip(inputs, left, strict=True):
            check(actual, original[rank * size:(rank + 1) * size], "preserved input")
        check(weight, right[rank], "preserved right shard")
        check(gathered, left[generation], "gather")

        reference = references[generation][rank]
        if product.shape != (2 * size, size):
            raise ValueError("unexpected output shape")
        for first in range(0, size, reference.shape[1]):
            slice_ = product[:, first:first + reference.shape[1]]
            check(slice_, reference[:, :slice_.shape[1]], "product")


def main():
    """Validate each mode on two generations before and after a balanced set of resident calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=[*CASES, "cpu"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, help="native shared library produced by run.sh")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--samples", type=int, default=36)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--reverse", action="store_true")

    args = parser.parse_args()
    if (args.backend == "native") != bool(args.library):
        parser.error("only native comparisons require --library")
    if not 32 <= args.size <= 8192 or args.samples < 6 or args.samples % 6 or args.warmup < 1:
        parser.error("require size 32..8192, positive warmups and samples in multiples of six")
    if args.output.exists():
        parser.error("use a new output path")
    if args.profile:
        if args.backend not in ("xla", "native"):
            parser.error("profiling supports only the XLA and native controls")
        from nvtx import annotate

    left, right, references = operands(args.size)
    metadata = dict(size=args.size, backend=args.backend, profile=args.profile, reverse=args.reverse,
                    visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), xla_flags=os.getenv("XLA_FLAGS"),
                    numpy=np.__version__, warmup=args.warmup, samples=args.samples, order=[],
                    input_sha256=[digest(a) for a in left + right],
                    oracle_sha256=[[digest(ref) for ref in generation] for generation in references])

    if args.profile:
        metadata["trace_id"] = secrets.token_hex(8)
    start = clock()
    if args.backend != "cpu":
        metadata["devices"] = devices()
    if args.backend == "native":
        engine = Native(left, right, args.library)
    else:
        engine = Xla(left, right, args.backend, args.output)

    metadata["setup_ns"] = clock() - start
    names = engine.names[::-1] if args.reverse else engine.names
    timings = {name: [] for name in names}
    try:
        # Include lazy initialization in the first-call cost. Rotate which case starts in the second process.
        start = clock()
        first = engine.run(names[0], 0)
        metadata["first_call_ns"] = clock() - start
        del first

        for name in names:
            for generation in (0, 1):
                validate(engine, name, generation, left, right, references)
        for i in range(args.warmup):
            for name in names:
                engine.run(name, i % 2)

        for i in range(args.samples):
            rotation = i % len(names)
            order = names[rotation:] + names[:rotation]
            metadata["order"].append(order)
            for name in order:
                marker = annotate(f"ag/{metadata['trace_id']}/{name}/{i}") if args.profile else nullcontext()
                with marker:
                    start = clock()
                    result = engine.run(name, i % 2)
                    elapsed = clock() - start
                timings[name].append(elapsed)
                del result

        for name in names:
            for generation in (1, 0):
                validate(engine, name, generation, left, right, references)
    finally:
        start = clock()
        engine.close()
        if args.backend == "native":
            metadata["close_ns"] = clock() - start

    metadata.update(details=engine.info, elapsed_ns=timings, validated=True)
    with args.output.open("x") as destination:
        json.dump(metadata, destination, sort_keys=True, indent=2)
        destination.write("\n")
    for name in names:
        times = timings[name]
        p95 = sorted(times)[math.ceil(.95 * len(times)) - 1]
        print(f"{name:12} p50 {median(times) / 1000:.1f} us   p95 {p95 / 1000:.1f} us")


if __name__ == "__main__":
    main()
