#!/usr/bin/env python3
"""Compare static workers and independent tickets on a ragged state update on one CUDA device.

Use the same 128-channel recurrence as the Ryft worker test. Adapt the grid-stride traversal from
https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html to these tasks.
An invocation has no outstanding producer when its inputs become readable. Each task owns both
result rows, and launch completion publishes them. No worker waits for another worker.
"""

import argparse
import json
from time import perf_counter_ns

import numpy as np
import torch
import triton
import triton.language as tl

POLICIES = ("direct", "cyclic", "chunked", "bucketed", "queue")
WIDTH = 128


@triton.jit
def update(values, starts, lengths, initial, state, delta, visits, owners, task, AUDIT: tl.constexpr):
    lanes = tl.arange(0, 128)
    destination = task * 128 + lanes
    original = tl.load(initial + destination)
    current = original
    start = tl.load(starts + task)
    length = tl.load(lengths + task)
    for step in range(length):
        row = tl.load(values + (start + step) * 128 + lanes)
        current = current * 0.5 + row
    tl.store(state + destination, current)
    tl.store(delta + destination, current - original)
    if AUDIT:
        tl.atomic_add(visits + task, 1, sem="relaxed", scope="gpu")
        tl.store(owners + task, tl.program_id(0))


@triton.jit
def run(values, starts, lengths, initial, state, delta, order, counter, visits, owners,
        COUNT: tl.constexpr, POLICY: tl.constexpr, AUDIT: tl.constexpr):
    worker = tl.program_id(0)
    if POLICY == "direct":
        if worker < COUNT:
            update(values, starts, lengths, initial, state, delta, visits, owners, worker, AUDIT)
    elif POLICY == "queue":
        # The scalar fetch-add gives one ticket to the whole program. The bound includes one
        # terminal ticket per worker. No memory is published through the counter.
        one = tl.full((), 1, tl.uint32)
        ticket = tl.atomic_add(counter, one, sem="relaxed", scope="gpu")
        while ticket < COUNT:
            task = ticket.to(tl.int32)
            update(values, starts, lengths, initial, state, delta, visits, owners, task, AUDIT)
            ticket = tl.atomic_add(counter, one, sem="relaxed", scope="gpu")
    else:
        chunk: tl.constexpr = 2 if POLICY == "chunked" else 1
        for base in tl.range(worker * chunk, COUNT, tl.num_programs(0) * chunk):
            for offset in tl.static_range(chunk):
                position = base + offset
                if position < COUNT:
                    if POLICY == "bucketed":
                        task = tl.load(order + position)
                    else:
                        task = position
                    update(values, starts, lengths, initial, state, delta, visits, owners, task, AUDIT)


def sample(count, profile, phase):
    """Pack live rows contiguously. Empty tasks may name the end of the buffer."""
    tasks = np.arange(count, dtype=np.int32)
    ranks = (tasks + phase) % 8
    lengths = np.select([ranks == 0, ranks < 4], [64, 5], 0).astype(np.int32)
    if profile == "full":
        lengths.fill(16)
    elif profile == "clustered":
        lengths = np.sort(lengths)[::-1].copy()
    starts = np.cumsum(lengths, dtype=np.int32) - lengths
    rows = int(lengths.sum())
    values = (np.arange(rows * WIDTH, dtype=np.int32) % 29 - 14 + phase).astype(np.float32).reshape(rows, WIDTH)
    initial = (np.arange(count * WIDTH, dtype=np.int32) % 17 - 8 + phase).astype(np.float32).reshape(count, WIDTH)
    expected = initial.copy()
    for step in range(64):
        live = lengths > step
        expected[live] = expected[live] * np.float32(0.5) + values[starts[live] + step]
    host = [torch.from_numpy(x).pin_memory() for x in (values, starts, lengths, initial)]
    return host, (expected, expected - initial)


def compare(count, workers, profile, reverse, smoke):
    """Keep allocations outside both timers. Include input planning and every transfer in fresh calls."""
    if not 0 < workers <= (2**31 - 1 - count) // 2 or not 0 <= count <= (2**31 - 1) // (WIDTH * 64):
        raise ValueError("invalid grid, address range or counter bound")
    samples = [sample(count, profile, phase) for phase in (0, 1)]
    inputs = [torch.empty(max(1, max(host[i].numel() for host, _ in samples)), dtype=tensor.dtype, device="cuda")
              for i, tensor in enumerate(samples[0][0])]
    outputs = [torch.empty((count, WIDTH), device="cuda") for _ in range(2)]
    result = [torch.empty_like(out, device="cpu", pin_memory=True) for out in outputs]
    counter = torch.empty(1, dtype=torch.uint32, device="cuda")
    order, visits, owners = [torch.empty(count, dtype=torch.int32, device="cuda") for _ in range(3)]
    indices = torch.empty(count, dtype=torch.int32, pin_memory=True)
    if counter.data_ptr() % 4:
        raise ValueError("unaligned counter")

    def prepare(policy, host):
        for device, source in zip(inputs, host):
            device[:source.numel()].copy_(source.flatten(), non_blocking=True)
        if policy == "bucketed":
            indices.numpy()[:] = np.argsort(-host[2].numpy(), kind="stable")
            order.copy_(indices, non_blocking=True)

    def launch(policy, audit=False):
        blocks = max(count, 1) if policy == "direct" else workers
        if policy == "queue":
            counter.zero_()
        return run[(blocks,)](*inputs, *outputs, order, counter, visits, owners, count, policy, audit, num_warps=4)

    def check(policy, expected):
        for actual, reference in zip(result, expected):
            np.testing.assert_array_equal(actual.numpy().view(np.uint32), reference.view(np.uint32))
        if policy == "queue" and counter.item() != count + workers:
            raise ValueError("incorrect terminal counter")

    def read():
        for target, source in zip(result, outputs):
            target.copy_(source, non_blocking=True)
        torch.cuda.synchronize()

    resources = {}
    for phase, (host, expected) in enumerate(samples):
        for policy in POLICIES:
            for audit in (True, False):
                visits.zero_()
                owners.fill_(-1)
                counter.fill_(123)
                for output in outputs:
                    output.fill_(float("nan"))
                inputs[0].fill_(float("nan"))
                prepare(policy, host)
                kernel = launch(policy, audit)
                read()
                check(policy, expected)
                for device, source in zip(inputs, host):
                    if not torch.equal(device[:source.numel()].cpu(), source.flatten()):
                        raise ValueError("kernel changed a read-only input")
                if audit:
                    np.testing.assert_array_equal(visits.cpu().numpy(), np.ones(count, np.int32))
                    blocks = max(count, 1) if policy == "direct" else workers
                    assigned = owners.cpu().numpy()
                    if np.any((assigned < 0) | (assigned >= blocks)):
                        raise ValueError("invalid owner")
                    if policy != "queue":
                        ids = indices.numpy() if policy == "bucketed" else np.arange(count)
                        chunk = 2 if policy == "chunked" else 1
                        np.testing.assert_array_equal(assigned[ids], np.arange(count) // chunk % blocks)
                    loads = np.bincount(assigned, weights=host[2].numpy(), minlength=blocks)
                    if phase == 0:
                        resources[policy] = dict(idle=int((loads == 0).sum()), maximum=int(loads.max()))
                elif phase == 0:
                    resources[policy].update(
                        registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared,
                    )
    if smoke:
        return

    # Restore the bucket order outside the resident timer. Never reuse it across fresh samples.
    prepare("bucketed", samples[0][0])
    torch.cuda.synchronize()
    for fresh in (False, True):
        times = {name: [] for name in POLICIES}
        for step in range(50):
            order_index = list(range(len(POLICIES)))
            if reverse != bool(step % 2):
                order_index.reverse()
            host, expected = samples[step % 2 if fresh else 0]
            for slot in order_index:
                policy = POLICIES[(slot + step) % len(POLICIES)]
                start = perf_counter_ns()
                if fresh:
                    prepare(policy, host)
                launch(policy)
                if fresh:
                    read()
                else:
                    torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
                if step >= 10:
                    times[policy].append(elapsed)
                if not fresh:
                    read()
                check(policy, expected)
        print(json.dumps(dict(profile=profile, count=count, workers=workers, fresh=fresh, reverse=reverse,
                              times_ns=times, resources=resources)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forward", "reverse", "smoke"))
    args = parser.parse_args()
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__)))
    reverse = args.mode == "reverse"
    smoke = args.mode == "smoke"
    compare(0, 48, "skewed", reverse, True)
    compare(17, 768, "skewed", reverse, True)
    for count, workers in ((257, 192), (1536, 192), (1536, 768)):
        for profile in ("full", "skewed", "clustered"):
            compare(count, workers, profile, reverse, smoke)
    print("verified")


if __name__ == "__main__":
    main()
