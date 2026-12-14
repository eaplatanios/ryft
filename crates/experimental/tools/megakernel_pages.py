#!/usr/bin/env python3
"""Compare input batching and page replacement or asynchronous transfers on the same arrival trace.

Analyze one process per invocation. The first upload of each tick separates device calls. The two
weight uploads can overlap outstanding kernels. Each step's kernel gap excludes the union of its
kernel intervals. Uncovered time also excludes transfers and fills and spans the entire marker window,
including host work. Copy counts cover explicit CUDA operations. Physical traffic remains unmeasured.

The upload-to-kernel interval runs from completion of the first input copy to the first kernel's start. The
readback interval runs from the last kernel's completion to the start of the result copy. A negative
interval means a copy started earlier. Readback overlap counts only time shared with running kernels.
Cancelled ticks contribute no readback samples.
"""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from megakernel_replay import ENTRIES, activities, duration, extract, write_csv

UPLOADS = {
    "Direct": [4096, 4096, 16, 16, 16384, 32, 16],
    "Batched": [24656],
    "Paged": [24592],
}
PAGE_MODES = ("Paged", "Upload", "Readback")
TIMINGS = ("pack_ns", "upload_ns", "dispatch_ns", "wait_ns", "commit_ns", "step_ns")
INTERVALS = ("upload_to_kernel_ns", "kernel_to_readback_ns", "readback_overlap_ns")
OBSERVATIONS = ("validation_pending_uploads", "validation_pending_calls")
POOL_BYTES = 8 * 4 * 16 * 128 * 2


def trials(text: str) -> list[dict]:
    """Require a complete comparison in the logged direction with identical per-step active rows."""
    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected a completed pages test")
    records = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("pages {")]
    if not records or len(records) % len(UPLOADS) or any(not isinstance(r, dict) for r in records):
        raise ValueError("incomplete page policy comparison")
    reverse = records[0].get("reverse")
    order = tuple(r.get("mode") for r in records[:len(UPLOADS)])
    if (order[::-1] if reverse else order) not in (tuple(UPLOADS), PAGE_MODES):
        raise ValueError("unexpected page policy comparison")
    adapters = set()
    for start in range(0, len(records), len(UPLOADS)):
        group = records[start:start + len(UPLOADS)]
        backend = group[0].get("backend")
        if backend not in ("Triton", "CuTile", "Mosaic") or backend in adapters:
            raise ValueError("unexpected or duplicate adapter")
        adapters.add(backend)
        if tuple(r.get("mode") for r in group) != order:
            raise ValueError("inconsistent page policy order")
        for record in group:
            if record.get("backend") != backend or type(reverse) is not bool or record.get("reverse") is not reverse:
                raise ValueError("inconsistent adapter or direction")
            masks = record.get("masks")
            if (not isinstance(masks, list) or len(masks) != 39 or masks != records[0]["masks"]
                    or any(type(m) is not int or m not in (1, 2, 3) for m in masks)
                    or sum(m.bit_count() for m in masks) != 66):
                raise ValueError("unexpected active rows")
            for field in ("elapsed_ns", "startup_ns"):
                if type(record.get(field)) is not int or record[field] <= 0:
                    raise ValueError(f"invalid {field}")
            scratch = record.get("scratch_bytes")
            if not isinstance(scratch, list) or not scratch or any(type(n) is not int or n < 0 for n in scratch):
                raise ValueError("invalid scratch sizes")
            if "Upload" in order:
                if scratch != group[0]["scratch_bytes"] or record["startup_ns"] != group[0]["startup_ns"]:
                    raise ValueError("expected shared warmed programs")
                for field in OBSERVATIONS:
                    if type(record.get(field)) is not int or not 0 <= record[field] <= len(masks):
                        raise ValueError(f"invalid {field} observations")
                if record["mode"] == "Paged" and record["validation_pending_uploads"]:
                    raise ValueError("blocking upload still pending")
            for field in TIMINGS:
                values = record.get(field)
                if (not isinstance(values, list) or len(values) != len(masks)
                        or any(type(t) is not int or t < 0 for t in values)):
                    raise ValueError(f"incomplete or invalid {field} samples")
    return records


def metrics(kernels: list[dict], copies: list[dict]) -> dict:
    """Count explicit operations and transfer volumes, including the size distribution of device copies."""
    sizes = Counter(m["bytes"] for m in copies if m["kind"] == 8)
    choices = Counter(f"{k['name']}[{k['gridX']},{k['gridY']},{k['gridZ']}]" for k in kernels)
    row = dict(
        launches=len(kernels), kernel_ns=duration(kernels), transfer_fill_ns=duration(copies),
        kernel_choices=json.dumps(choices, sort_keys=True), dtod_sizes=json.dumps(sizes, sort_keys=True),
        full_pool_copies=sum(count for size, count in sizes.items() if size >= POOL_BYTES),
    )
    for name, kind in (("htod", 1), ("dtoh", 2), ("dtod", 8), ("memset", -1)):
        matching = [m for m in copies if m["kind"] == kind]
        row[name + "_count"] = len(matching)
        row[name + "_bytes"] = sum(m["bytes"] for m in matching)
    return row


def device_work(record, lower, upper, kernels, moves, steps):
    """Match every upload, readback and explicit launch to its tick before publishing aggregate costs."""
    if lower >= upper:
        raise ValueError("inverted page markers")
    for event in kernels + moves:
        if (event["start"] < upper and lower < event["end"]
                and not lower <= event["start"] <= event["end"] <= upper):
            raise ValueError("activity crosses page marker")
    work = [k for k in kernels if lower <= k["start"] < upper]
    copies = [m for m in moves if lower <= m["start"] < upper]
    if not work or any(k["graph_node_id"] or k["graph_id"] for k in work):
        raise ValueError("expected uncaptured kernels")
    if any(m["kind"] not in (1, 2, 8, -1) or m["bytes"] <= 0 for m in copies):
        raise ValueError("unexpected CUDA transfer")
    mode = record["mode"]
    paged = mode in PAGE_MODES
    inputs = UPLOADS["Paged" if paged else mode]
    cohort = inputs * 13
    uploads = [m for m in copies if m["kind"] == 1]
    if [m["bytes"] for m in uploads] != cohort + [64] + cohort + [64] + cohort:
        raise ValueError("unexpected token, metadata or weight transfers")
    starts = [m["start"] for m in uploads if m["bytes"] != 64][::len(inputs)]
    if any(e["start"] < starts[0] for e in work + copies):
        raise ValueError("activity before the first input upload")
    symbol = ENTRIES[record["backend"].lower()][0]
    explicit = {entry for entry, _ in ENTRIES.values()}
    for i, (step, lo, hi) in enumerate(zip(steps, starts, starts[1:] + [upper])):
        launches = [k for k in work if lo <= k["start"] < hi]
        transfers = [m for m in copies if lo <= m["start"] < hi]
        if any(e["end"] > hi for e in launches + transfers):
            raise ValueError(f"activity crosses step {i}")
        # Cancellation drains the submission without publishing or reading its result.
        reads = [m for m in transfers if m["kind"] == 2]
        if [m["bytes"] for m in reads] != ([] if i % 13 == 8 else [16384]):
            raise ValueError(f"unexpected delivery transfers at step {i}")
        grids = [8] * step["mask"].bit_count() if paged else [32, 16]
        actual = [(k["name"], k["gridX"], k["gridY"], k["gridZ"]) for k in launches if k["name"] in explicit]
        if actual != [(symbol, grid, 1, 1) for grid in grids]:
            raise ValueError(f"kernel choice mismatch at step {i}")
        writes = [m for m in transfers if m["kind"] == 1 and m["bytes"] != 64]
        start = launches[0]["start"]
        if start < max(m["end"] for m in writes):
            raise ValueError(f"incomplete input upload at step {i}")
        end = max(k["end"] for k in launches)
        if reads and reads[0]["start"] < (start if mode == "Readback" else end):
            raise ValueError(f"premature output readback at step {i}")
        step.update(metrics(launches, transfers))
        step["kernel_gap_ns"] = end - start - step["kernel_ns"]
        step["upload_to_kernel_ns"] = start - writes[0]["end"]
        step["kernel_to_readback_ns"] = reads[0]["start"] - end if reads else None
        # A queued copy can also start in an idle gap before an independent kernel runs.
        step["readback_overlap_ns"] = (
            step["kernel_ns"] + duration(reads) - duration(launches + reads) if reads else None
        )
        if paged and step["full_pool_copies"]:
            raise ValueError(f"full pool copy in paged mode at step {i}")

    window = upper - lower
    uncovered = window - duration(work + copies)
    return dict(**metrics(work, copies), kernel_gap_ns=sum(step["kernel_gap_ns"] for step in steps),
                window_ns=window, uncovered_ns=uncovered, uncovered_fraction=uncovered / window)


def analyze(records, db=None):
    """Return per-trial totals, nearest-rank host percentiles and per-step samples in execution order."""
    if db is not None:
        api, kernels, moves = activities(db)
        marks = [m for m in moves if m["kind"] == 2 and m["bytes"] == 1308]
        if len(marks) != 2 * len(records) or len({e["device"] for e in kernels + moves}) != 1:
            raise ValueError("expected one pair of markers per trial on one device")
    rows, samples = [], []
    transfers = any(record["mode"] == "Upload" for record in records)
    for index, record in enumerate(records):
        key = {k: record[k] for k in ("backend", "mode", "reverse")}
        steps = [dict(**key, tick=i, mask=mask, **{k: record[k][i] for k in TIMINGS})
                 for i, mask in enumerate(record["masks"])]
        row = dict(
            **key, elapsed_ns=record["elapsed_ns"], startup_ns=record["startup_ns"],
            scratch_bytes=json.dumps(record["scratch_bytes"]), maximum_scratch_bytes=max(record["scratch_bytes"]),
        )
        if transfers:
            row.update({field: record[field] for field in OBSERVATIONS})
        percentiles(row, steps, TIMINGS)
        if db is not None:
            lower, upper = marks[2 * index]["end"], marks[2 * index + 1]["start"]
            if any(a["kind"] == "launch" and lower <= a["start"] < upper for a in api):
                raise ValueError("unexpected CUDA graph launch")
            for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
                if db.execute(f"SELECT 1 FROM {table} WHERE graphNodeId != 0 AND start >= ? AND start < ? LIMIT 1",
                              (lower, upper)).fetchone():
                    raise ValueError("unexpected CUDA graph transfer")
            row.update(device_work(record, lower, upper, kernels, moves, steps))
            percentiles(row, steps, INTERVALS)
            row["readback_overlap_steps"] = sum(bool(step["readback_overlap_ns"]) for step in steps)
        rows.append(row)
        samples.extend(steps)
    return rows, samples


def percentiles(row, steps, fields):
    """Add signed totals and nearest-rank percentiles for all observed intervals."""
    for field in fields:
        times = sorted(step[field] for step in steps if step[field] is not None)
        row[field] = sum(times)
        for rank in (50, 95, 99):
            row[f"{field[:-3]}_p{rank}_ns"] = times[(rank * len(times) - 1) // 100]


def main():
    """Summarize a single log, optionally with a matching Nsight Systems trace and per-step CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="save a reduced SQLite trace")
    parser.add_argument("--samples", type=Path, help="write the individual steps in process order")
    args = parser.parse_args()
    records = trials(args.log.read_text())
    if not args.trace:
        if args.export:
            parser.error("--export requires --trace")
        rows, samples = analyze(records)
    else:
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            extract(db, args.trace)
            if args.export:
                with args.export.open("xb") as output:
                    output.write(db.serialize())
            rows, samples = analyze(records, db)
    if args.samples:
        with args.samples.open("w", newline="") as output:
            write_csv(output, samples)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
