#!/usr/bin/env python3
"""Verify saved Pallas tensor-memory controls and optionally inspect a separate Nsight Systems trace."""

import argparse
import json
import math
import sqlite3

from contextlib import closing
from pathlib import Path
from statistics import median

M, K, N = 128, 16, 32
WARMUP, SAMPLES = 4, 32
XLA_FLAGS = "--xla_gpu_enable_command_buffer="
CASES = {1: ("serial", "xla"), 2: ("serial", "pipeline", "warp", "xla")}

# Pin both operand generations and their independently computed references to the Rust workload.
DIGEST = {
    1: "f84950b1425918d98630ac2681c1293236a27074231b1928b3f996beb947a6e8",
    2: "b2cb6ba9073a6a051858640689874fa8346f7df51e58ea4ab0759cdf04dee115",
}


def p95(values):
    """Return the nearest-rank 95th percentile."""
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def read_trials(path, reverse, profiled):
    """Require the complete set of validated resident calls in the expected process order."""
    trials = {}
    lines = path.read_text().splitlines()
    settings, = [json.loads(line) for line in lines if line.startswith("{")]
    if settings["xla_flags"] != XLA_FLAGS or not all(settings[k] for k in ("jax", "jaxlib", "gpu")):
        raise ValueError("missing runtime versions or unexpected XLA settings")

    for line in lines:
        if not line.startswith("tensor_memory "):
            continue
        trial = json.loads(line.split(" ", 1)[1])
        key = f"{trial['products']}/{trial['variant']}"
        shape = trial["rows"], trial["contraction"], trial["columns"]
        if (key in trials or trial["reverse"] is not reverse or trial["profile"] is not profiled
                or trial["preserved_inputs"] is not True or trial["validated"] is not True
                or shape != (M, K, N) or trial["samples_sha256"] != DIGEST[trial["products"]]):
            raise ValueError(f"unexpected trial or failed reference check for {key}")

        times = trial["host_ns"]
        if (len(times) != SAMPLES or any(type(t) is not int or t <= 0 for t in times)
                or trial["median_ns"] != median(times) or trial["p95_ns"] != p95(times)
                or min(trial["artifact_bytes"], trial["compile_ns"], trial["reload_ns"]) <= 0):
            raise ValueError(f"invalid measurements for {key}")
        trials[key] = trial

    order = [f"{p}/{v}" for p, names in CASES.items() for v in (names[::-1] if reverse else names)]
    if list(trials) != order:
        raise ValueError(f"missing or reordered trials in {path}")
    return settings, trials


def intervals(active):
    """Measure the full launch span and the union of GPU intervals, counting intersections once."""
    finish = busy = 0
    for start, stop, *_ in active:
        busy += max(0, stop - max(start, finish))
        finish = max(finish, stop)
    return finish - active[0][0], busy


def profile(path, trials, visible):
    """Verify ordered host windows, device identity and stable launch dimensions in the profiled process."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        ((gpu, uuid),) = db.execute("SELECT cudaId, uuid FROM TARGET_INFO_CUDA_DEVICE")
        if visible and visible.startswith("GPU-") and visible != f"GPU-{uuid}":
            raise ValueError("profiled GPU differs from CUDA_VISIBLE_DEVICES")

        windows = list(db.execute("""
            SELECT coalesce(n.text, s.value), n.start, n.end
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE coalesce(n.text, s.value) LIKE 'tm/%' ORDER BY n.start
        """))
        kernels = list(db.execute("""
            SELECT k.start, k.end, k.deviceId, k.graphNodeId, s.value,
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.staticSharedMemory + k.dynamicSharedMemory, k.registersPerThread, k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName ORDER BY k.start
        """))
        copies = []
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                copies.extend(db.execute(f"SELECT start, end FROM {table}"))

    expected = [f"tm/{p}/{names[(i + j + WARMUP) % len(names)]}/{i}" for p, names in CASES.items()
                for i in range(SAMPLES) for j in range(len(names))]
    if [r[0] for r in windows] != expected:
        raise ValueError("missing or reordered NVTX ranges")

    results = {}
    previous = 0
    for label, begin, end in windows:
        key, index = label[3:].rsplit("/", 1)
        if end is None or begin < previous or end - begin < trials[key]["host_ns"][int(index)]:
            raise ValueError(f"overlapping or short host window {label}")
        previous = end

        active = [k for k in kernels if k[0] < end and k[1] > begin]
        if not active or any(k[2] != gpu or k[3] or not begin <= k[0] < k[1] <= end for k in active):
            raise ValueError(f"invalid device, graph or kernel interval for {label}")
        if not key.endswith("/xla"):
            prefix = "mgpu_tcgen05_" + key.replace("/", "_")
            if len(active) != 1 or not active[0][4].startswith(prefix) or active[0][5:11] != (1, 1, 1, 128, 1, 1):
                raise ValueError(f"unexpected Pallas kernel for {label}")

        signature = [k[4:] for k in active]
        record = results.setdefault(key, dict(kernels=signature, span_ns=[], busy_ns=[], copy_count=[]))
        if record["kernels"] != signature:
            raise ValueError(f"changed kernel signatures for {label}")
        span, busy = intervals(active)
        record["span_ns"].append(span)
        record["busy_ns"].append(busy)
        record["copy_count"].append(sum(a < end and b > begin for a, b in copies))

    for record in results.values():
        for field in ("span_ns", "busy_ns", "copy_count"):
            values = record[field]
            record[field] = dict(median=median(values), p95=p95(values), max=max(values))
    return dict(uuid=uuid, rank=gpu, samples=SAMPLES, cases=results)


def summarize(directory, include_profile):
    """Keep the profiled process separate from both unprofiled host timing distributions."""
    fields = ("median_ns", "p95_ns", "artifact_bytes", "compile_ns", "reload_ns", "temporary_bytes")
    report = {}
    reference = None
    for name in ("forward", "reverse", "profile") if include_profile else ("forward", "reverse"):
        settings, trials = read_trials(directory / f"{name}.log", name == "reverse", name == "profile")
        if reference is not None and settings != reference:
            raise ValueError("inconsistent devices or library versions")
        reference = settings
        if name == "profile":
            report["device"] = profile(directory / "trace.sqlite", trials, settings["visible"])
        else:
            report[name] = {key: {field: t[field] for field in fields} for key, t in trials.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.directory, args.profile), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
