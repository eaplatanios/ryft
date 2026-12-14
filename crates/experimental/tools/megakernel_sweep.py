#!/usr/bin/env python3
"""Summarize one completed resident attention sweep, optionally with its Nsight Systems CUDA trace.

Use a separate invocation for every process. Two sentinel readbacks enclose warmup and measured rounds.
Their transfer size identifies the series. Reconstruct the actual invocation order and check every launch,
including the warmups, before reporting any results. Host times are synchronized calls. Kernel time counts
the union of CUDA kernel intervals, and the span includes the gaps between them. Device copies can occur
in those gaps. Allocation sizes describe generated kernels and do not measure spills or memory traffic.
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
import warnings
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import median

from megakernel_trace import KERNELS, durations

RECORD = re.compile(r"sweep_(lengths|begin|order|marker|end|ns) (\w+) (\w+) (\w+)(?: (.+))?")
SHAPE = re.compile(r"r([1-9]\d*)g([1-9]\d*)s([1-9]\d*)n([1-9]\d*)p(16|32|64)")
VARIANT = re.compile(r"(single|guarded|bounded|sequential|fused)(?:_alt|_s[13])?")
RESOURCES = (
    "kernel", "grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z", "registers_per_thread",
    "static_shared_bytes", "dynamic_shared_bytes", "local_bytes_per_thread",
)


@dataclass
class Series:
    """One measured workload. Calls with negative round numbers are warmups."""

    key: dict
    marker_bytes: int
    grids: dict[str, list[int]]
    calls: list[dict]


def cases(text: str) -> list[Series]:
    """Reconstruct paired rounds from the candidate vectors and their balanced execution order."""
    if text.count("test result:") != 1 or not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;", text):
        raise ValueError("expected one successful sweep test")
    records = []
    labels = ("sweep_lengths ", "sweep_begin ", "sweep_order ", "sweep_marker ", "sweep_end ", "sweep_ns ")
    for line in text.splitlines():
        if line.startswith(labels):
            match = RECORD.fullmatch(line)
            if not match:
                raise ValueError(f"invalid observation {line}")
            records.append(match.groups())
    if not records:
        raise ValueError("missing sweep observations")
    result = []
    seen = set()
    for key, group in groupby(records, lambda record: record[1:4]):
        backend, shape, pattern = key
        match = SHAPE.fullmatch(shape)
        if key in seen or backend not in KERNELS or not match or pattern not in {
            "empty", "full", "skewed", "permuted", "rescale",
        }:
            raise ValueError(f"unexpected series {key}")
        seen.add(key)
        rows, groups, splits, slots, page = map(int, match.groups())
        workers = rows * groups
        lengths, *items = group
        kinds = [item[0] for item in items]
        if lengths[0] != "lengths" or kinds[:4] != ["begin", "order", "marker", "end"] or items[3][-1] is not None:
            raise ValueError(f"incomplete measurement boundaries for {key}")
        lengths = json.loads(lengths[-1])
        if len(lengths) != rows * splits or any(type(n) is not int or not 0 <= n <= slots * page for n in lengths):
            raise ValueError(f"invalid split lengths for {key}")
        rounds, warmups, names = items[0][-1].split(" ", 2)
        rounds, warmups, names = int(rounds), int(warmups), json.loads(names)
        if (not isinstance(names, list) or names[:6] != ["xla", "single", "guarded", "bounded", "sequential", "fused"]
                or len(set(names)) != len(names) or kinds[4:] != ["ns"] * len(names)):
            raise ValueError(f"incomplete candidate set for {key}")
        grids = {"xla": []}
        for name in names[1:]:
            match = VARIANT.fullmatch(name)
            if not match:
                raise ValueError(f"unknown candidate {name}")
            base = match.group(1)
            grids[name] = [workers * splits if base in ("guarded", "bounded") else workers]
            if base in ("guarded", "bounded", "sequential"):
                grids[name].append(4 * workers)
        cycle = json.loads(items[1][-1])
        size = len(names)
        repeats = 1 + size % 2
        pairs = Counter(pair for order in cycle for pair in zip(order, order[1:]))
        if (len(cycle) != size * repeats or warmups != 2 * len(cycle) or rounds < 32 or rounds % len(cycle)
                or any(sorted(order) != list(range(size)) for order in cycle)
                or any(sorted(column) != sorted(list(range(size)) * repeats) for column in zip(*cycle))
                or set(pairs.values()) != {repeats}):
            raise ValueError(f"invalid balanced rounds for {key}")
        marker, counts = items[2][-1].split(" ", 1)
        if int(marker) != 4 * (257 + len(result)) or json.loads(counts) != list(map(len, grids.values())):
            raise ValueError(f"unexpected marker or launch counts for {key}")
        samples = {}
        for expected, item in zip(names, items[4:]):
            name, values = item[-1].split(" ", 1)
            times = json.loads(values)
            if name != expected or len(times) != rounds or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError(f"incomplete samples for {key} {expected}")
            samples[name] = times
        fields = dict(
            backend=backend, shape=shape, pattern=pattern, live_splits=sum(n > 0 for n in lengths),
            live_pages=sum((n + page - 1) // page for n in lengths), tokens=sum(lengths),
        )
        calls = []
        for index in range(-warmups, rounds):
            for position, candidate in enumerate(cycle[index % len(cycle)]):
                name = names[candidate]
                elapsed = samples[name][index] if index >= 0 else None
                calls.append(dict(**fields, variant=name, round=index, position=position, host_ns=elapsed))
        result.append(Series(fields, int(marker), grids, calls))
    if re.findall(r"^sweep_series (\d+)$", text, re.MULTILINE) != [str(len(result))]:
        raise ValueError("incomplete sweep")
    return result


def attach(db: sqlite3.Connection, series: list[Series]) -> list[dict]:
    """Check readback boundaries, per-call grid shapes and stable compiled resources, then join device timings."""
    kinds = dict(db.execute("SELECT name, id FROM ENUM_CUDA_MEMCPY_OPER"))
    resources = []
    ordinary_layouts = set()
    conflicts = []
    previous = 0
    for case in series:
        markers = list(db.execute("""
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = ? AND bytes = ? ORDER BY start
        """, (kinds["CUDA_MEMCPY_KIND_DTOH"], case.marker_bytes)))
        if len(markers) != 2 or not previous <= markers[0][0] < markers[0][1] < markers[1][0] < markers[1][1]:
            raise ValueError(f"missing, repeated or reordered readbacks for {case.key}")
        previous = markers[1][1]
        lower, upper = markers[0][1], markers[1][0]
        copies = list(db.execute("""
            SELECT copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ?
        """, (lower, upper)))
        if any(kind != kinds["CUDA_MEMCPY_KIND_DTOD"] for kind, _ in copies):
            raise ValueError(f"unexpected host transfers for {case.key}")
        kernels = list(db.execute("""
            SELECT k.start, k.end, k.deviceId, s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory, k.localMemoryPerThread
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > ? AND k.start < ? ORDER BY k.start
        """, (lower, upper)))
        # The ordinary program may fuse differently for each shape. Infer its launch count from the complete
        # rounds, then check the signature of that sequence on every repetition.
        rounds = len(case.calls) // len(case.grids)
        per_round, remainder = divmod(len(kernels), rounds)
        ordinary = per_round - sum(map(len, case.grids.values()))
        if remainder or ordinary <= 0 or len({k[2] for k in kernels}) != 1:
            raise ValueError(f"unexpected kernel count or device for {case.key}")
        signatures = {}
        times = {}
        offset = 0
        for call in case.calls:
            name = call["variant"]
            grids = case.grids[name]
            count = len(grids) or ordinary
            group = kernels[offset:offset + count]
            offset += count
            signature = [k[3:] for k in group]
            if signatures.setdefault(name, signature) != signature:
                raise ValueError(f"kernel changed during {case.key} {name}")
            if grids:
                expected = [(KERNELS[case.key["backend"]], grid, 1, 1) for grid in grids]
                if [k[3:7] for k in group] != expected:
                    raise ValueError(f"unexpected custom kernel or grid for {case.key} {name}")
            elif any(k[3] is None or k[3] == KERNELS[case.key["backend"]] for k in group):
                raise ValueError(f"unexpected ordinary kernel for {case.key}")
            if any(not lower <= start < end <= upper for start, end, *_ in group):
                raise ValueError(f"kernel crossed a call boundary for {case.key} {name}")
            lower = max(k[1] for k in group)
            if call["round"] < 0:
                continue
            active = durations([k[:2] for k in group])
            span = lower - group[0][0]
            call.update(launches=count, kernel_ns=active, gap_ns=span - active, span_ns=span)
            for index, kernel in enumerate(group):
                times.setdefault((name, index), []).append(kernel[1] - kernel[0])
        # Nsight can report another adapter's entry point for an ordinary XLA launch. Keep the raw name.
        # An independent adapter must corroborate the complete ordered geometry and allocation sequence
        # for the same workload and device. Each adapter has at most one series per shape and pattern.
        layout = (
            case.key["shape"], case.key["pattern"], kernels[0][2],
            tuple(signature[1:] for signature in signatures["xla"]),
        )
        if any(signature[0] in KERNELS.values() for signature in signatures["xla"]):
            conflicts.append((case.key, layout))
        else:
            ordinary_layouts.add(layout)
        for (name, index), samples in times.items():
            resources.append(dict(
                **case.key, variant=name, launch=index, **dict(zip(RESOURCES, signatures[name][index])),
                kernel_p50_ns=median(samples), series_d2d_copies=len(copies),
                series_d2d_bytes=sum(size for _, size in copies),
            ))
    for key, layout in conflicts:
        if layout not in ordinary_layouts:
            raise ValueError(f"uncorroborated ordinary kernel sequence for {key}")
        workload = f"{key['backend']} {key['shape']} {key['pattern']}"
        warnings.warn(f"foreign kernel name in ordinary XLA for {workload}. Launch resources match", stacklevel=2)
    return resources


def summary(series: list[Series]) -> list[dict]:
    """Compute medians, nearest-rank p95s and paired median differences from ordinary XLA within each series."""
    result = []
    for case in series:
        measured = {name: [] for name in case.grids}
        for call in case.calls:
            if call["round"] >= 0:
                measured[call["variant"]].append(call)
        for name, calls in measured.items():
            row = dict(**case.key, variant=name, samples=len(calls))
            if "launches" in calls[0]:
                row["launches"] = calls[0]["launches"]
            for metric in ("host", "kernel", "gap", "span"):
                field = metric + "_ns"
                if field in calls[0]:
                    values = sorted(call[field] for call in calls)
                    row[metric + "_p50_ns"] = median(values)
                    row[metric + "_p95_ns"] = values[-1 - len(values) // 20]
            row["paired_host_minus_xla_p50_ns"] = median(
                call["host_ns"] - xla["host_ns"] for call, xla in zip(calls, measured["xla"])
            )
            result.append(row)
    return result


def write_csv(output, rows: list[dict]) -> None:
    """Write a nonempty report with columns in field order."""
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def main() -> None:
    """Emit the summary on stdout and optional per-call and resource CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path, help="matching Nsight Systems SQLite export with CUDA tracing")
    parser.add_argument("--samples", type=Path, help="write calls in execution order, excluding warmups")
    parser.add_argument("--resources", type=Path, help="write per-launch resources and series totals including warmups")
    args = parser.parse_args()
    if args.resources and not args.trace:
        parser.error("--resources requires --trace")
    series = cases(args.log.read_text())
    if args.trace:
        with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            resources = attach(db, series)
        if args.resources:
            with args.resources.open("w", newline="") as output:
                write_csv(output, resources)
    if args.samples:
        with args.samples.open("w", newline="") as output:
            write_csv(output, [call for case in series for call in case.calls if call["round"] >= 0])
    write_csv(sys.stdout, summary(series))


if __name__ == "__main__":
    main()
