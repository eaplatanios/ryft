#!/usr/bin/env python3
"""Compare PyTorch FlexAttention with the Ryft prompt tree controls on the same exported inputs."""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
import torch._functorch.config
from torch.nn.attention.flex_attention import BlockMask, _compute_dq_write_order_from_block_mask, flex_attention


PASSES = ("forward", "backward", "joint")
DTYPES = {"bf16": np.dtype("<i2"), "u32": np.dtype("<u4")}


def read_case(directory):
    """Read the row-major inputs and expected results written by the Ryft runner. BF16 bits are held as integers."""
    manifest = json.loads((directory / "manifest.json").read_text())

    def read(name):
        entry = manifest[name]
        dtype, shape = DTYPES[entry["dtype"]], entry["shape"]
        path = directory / f"{name}.bin"
        if entry["file"] != path.name or path.stat().st_size != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"Unexpected file for {name}")
        array = torch.from_numpy(np.fromfile(path, dtype=dtype).reshape(shape))
        return array.view(torch.bfloat16) if entry["dtype"] == "bf16" else array.long()

    names = ("q", "k", "v", "dy", "ends", "o", "dq", "dk", "dv")
    return {name: read(name) for name in names}


def block_lists(ends, query_size, key_size):
    """Find the blocks that contain any visible pair. Separate the full ones, where the kernel can skip the mask."""
    tokens = len(ends)
    keys = torch.arange(tokens, device=ends.device)
    first = torch.arange(0, tokens, query_size, device=ends.device)
    last = first + query_size

    # Key k is visible to the queries in k..ends[k]. Unused rows of a short last block never make it full.
    padding = (0, 0, 0, -tokens % key_size)
    some = (keys[:, None] < last) & (ends[:, None] > first)
    every = (keys[:, None] <= first) & (ends[:, None] >= last)
    some, every = (torch.nn.functional.pad(x, padding).unflatten(0, (-1, key_size)) for x in (some, every))

    # Triton reads the lists as if they were contiguous and returns wrong results otherwise.
    some, every = some.any(dim=1).T.contiguous(), every.all(dim=1).T.contiguous()

    def compress(active):
        counts = active.sum(dim=1)
        indices = torch.argsort(~active, dim=1, stable=True)
        return counts.to(torch.int32)[None, None], indices.to(torch.int32)[None, None]

    return *compress(some & ~every), *compress(every)


def block_mask(ends, query_size, key_size, ordered):
    """Build the mask from the subtree ends without evaluating all pairs of tokens."""
    tokens = len(ends)
    lists = block_lists(ends, query_size, key_size)
    print(f"blocks={query_size}x{key_size} partial={lists[0].sum().item()} full={lists[2].sum().item()}")

    # The kernels also evaluate the mask on the unused rows of the last blocks.
    ends = torch.nn.functional.pad(ends, (0, max(query_size, key_size))).to(torch.int32)

    def visible(batch, head, query, key):
        return (key <= query) & (query < ends[key])

    build = partial(BlockMask.from_kv_blocks, *lists, BLOCK_SIZE=(query_size, key_size), mask_mod=visible,
                    seq_lengths=(tokens, tokens))
    if not ordered:
        return build()

    # `create_block_mask` can compute this order too, but only after evaluating every pair of tokens.
    partial_order, full_order = _compute_dq_write_order_from_block_mask(build(), True)
    return build(dq_write_order=partial_order, dq_write_order_full=full_order, dq_kv_order=True)


def dense_reference(case):
    """Compute the output and gradients in float64 without the block lists."""
    q, k, v, dy = (case[name].double().transpose(0, 1) for name in ("q", "k", "v", "dy"))
    members = len(q) // len(k)
    index = torch.arange(q.shape[1])
    allowed = (index[:, None] >= index) & (index[:, None] < case["ends"])
    results = {name: [] for name in ("o", "dq", "dk", "dv")}
    for group in range(len(k)):
        heads = slice(group * members, (group + 1) * members)
        weights = (q[heads] @ k[group].T).masked_fill(~allowed, -math.inf).softmax(dim=-1)
        output = weights @ v[group]
        projection = (dy[heads] * output).sum(dim=-1, keepdim=True)
        derivative = weights * (dy[heads] @ v[group].T - projection)
        results["o"].append(output)
        results["dq"].append(derivative @ k[group])
        results["dk"].append((derivative.transpose(1, 2) @ q[heads]).sum(dim=0, keepdim=True))
        results["dv"].append((weights.transpose(1, 2) @ dy[heads]).sum(dim=0, keepdim=True))
    return {name: torch.cat(parts).transpose(0, 1) for name, parts in results.items()}


def check(outputs, expected):
    """Bound the relative L2 error of each result, accumulated in float64 chunks on the GPU."""
    for name, value in outputs.items():
        actual, target = value[0].transpose(0, 1), expected[name]
        if actual.shape != target.shape or actual.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected output layout for {name}")
        error, norm = 0.0, 0.0
        for a, b in zip(actual.split(1024), target.split(1024)):
            b = b.cuda().double()
            error += (a.double() - b).square().sum().item()
            norm += b.square().sum().item()
        relative = math.sqrt(error / norm)
        print(f"{name} relative_l2={relative:.9g}")
        if not relative < 0.01:
            raise ValueError(f"{name} failed the numerical check")


def measure(stage, call, inputs, cotangent, expected, dense, args):
    """Time resident calls through completion. Compilation, warmup, checks and readback stay outside the timer."""
    names = ("dq", "dk", "dv")
    saved = call(*inputs) if stage == "backward" else None

    def run():
        if stage == "forward":
            with torch.no_grad():
                return {"o": call(*inputs)}
        output = call(*inputs) if saved is None else saved
        gradients = torch.autograd.grad(output, inputs, cotangent, retain_graph=saved is not None)
        results = dict(zip(names, gradients))
        return results if saved is not None else {"o": output.detach(), **results}

    def batch(size):
        results = [run() for _ in range(size)]
        torch.cuda.synchronize()
        return results

    start = perf_counter_ns()
    outputs = batch(1)[0]
    print(f"{stage} first_call_ns={perf_counter_ns() - start}")
    check(outputs, expected)
    if dense is not None:
        print("Comparing against dense float64")
        check(outputs, dense)
    del outputs
    if args.calls == 0:
        return

    for size in (1, args.queued) if args.queued else (1,):
        torch.cuda.reset_peak_memory_stats()
        batch(size)
        times = []
        for index in range(args.calls):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            results = batch(size)
            times.append(perf_counter_ns() - start)
            if index + 1 < args.calls:
                del results
        peak = torch.cuda.max_memory_allocated()
        check(results[-1], expected)
        del results
        record = dict(backend=args.backend, stage=stage, shape=list(cotangent.shape), blocks=args.blocks,
                      layout=args.layout, tune=args.tune, deterministic=args.deterministic, options=args.option,
                      calls=args.calls, batch_size=size, batch_ns=times, median_ms=median(times) / (size * 1e6),
                      min_ms=min(times) / (size * 1e6), max_ms=max(times) / (size * 1e6), reverse=args.reverse,
                      peak_bytes=peak)
        print("flex", json.dumps(record), flush=True)


def option(text):
    name, value = text.split("=")
    return name, int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Directory exported by the Ryft runner")
    parser.add_argument("--backend", choices=("triton", "flash"), required=True)
    parser.add_argument("--pass", dest="stage", choices=(*PASSES, "all"), default="joint")
    parser.add_argument("--blocks", type=int, nargs=2, default=(128, 128), metavar=("QUERY", "KEY"),
                        help="Tokens per block of the sparse mask")
    parser.add_argument("--layout", choices=("tokens", "heads"), default="tokens",
                        help="Store tokens first like the export or heads first like FlexAttention's documentation")
    parser.add_argument("--tune", action="store_true", help="Let torch.compile benchmark its Triton configurations")
    parser.add_argument("--deterministic", action="store_true",
                        help="Add up FLASH query gradients in a fixed order so that they repeat exactly")
    parser.add_argument("--option", type=option, action="append", default=[], metavar="NAME=VALUE",
                        help="Fix a FlexAttention kernel option such as fwd_BLOCK_M=64")
    parser.add_argument("--calls", type=int, default=7, help="Timed samples per pass, zero for checks only")
    parser.add_argument("--queued", type=int, default=0, help="Also time batches of this many resident calls")
    parser.add_argument("--reverse", action="store_true", help="Reverse pass order")
    parser.add_argument("--reference", action="store_true", help="Also check against dense float64")
    args = parser.parse_args()
    if args.calls < 0 or args.queued < 0 or args.queued == 1:
        parser.error("--calls must not be negative and --queued must be zero or at least two")
    if args.deterministic and args.backend != "flash":
        parser.error("--deterministic applies to the FLASH backend")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one GPU")

    case = read_case(args.case)
    tokens, heads, channels = case["q"].shape
    if args.reference and tokens > 2048:
        parser.error("--reference is limited to 2,048 tokens")
    dense = dense_reference(case) if args.reference else None
    print(f"torch={torch.__version__} device={torch.cuda.get_device_name()} shape={(tokens, heads, channels)} "
          f"groups={case['k'].shape[1]}")

    def resident(name):
        # Both layouts are views of shape [1, heads, tokens, channels] and differ only in their strides.
        array = case[name].cuda().transpose(0, 1)[None]
        return array.contiguous() if args.layout == "heads" else array

    inputs = [resident(name).requires_grad_() for name in ("q", "k", "v")]
    cotangent = resident("dy")
    # The backward pass reuses one saved output, so its buffers must survive each call.
    torch._functorch.config.donated_buffer = False
    torch.use_deterministic_algorithms(args.deterministic)
    mask = block_mask(case["ends"].cuda(), *args.blocks, args.deterministic)
    options = {"BACKEND": args.backend.upper(), **dict(args.option)}

    # Queries already include any scaling. Grouped heads share the original key and value arrays.
    call = torch.compile(
        partial(flex_attention, block_mask=mask, scale=1.0, enable_gqa=True, kernel_options=options),
        fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs" if args.tune else None,
    )
    stages = PASSES if args.stage == "all" else (args.stage,)
    for stage in reversed(stages) if args.reverse else stages:
        measure(stage, call, inputs, cotangent, case, dense, args)


if __name__ == "__main__":
    main()
