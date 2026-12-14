#!/usr/bin/env python3
"""Compare pipeline depths or host dispatch policies from one successful overlap benchmark.

Queue time starts at arrival and service starts before packing. Latency includes both through commit.
Request counts include cancellations and rejected results. Their completion times include draining.
The profiler markers use the GPU clock. Measure overlap as the intersection of the union of input or
result copy intervals with the union of explicit Ryft kernels, then with all kernels. A copy counts once
even when it overlaps multiple launches. Combined time counts simultaneous transfers once. Exclude the
two policy updates from overlap while retaining them in total host uploads and device busy time.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from megakernel_pages import metrics, percentiles
from megakernel_replay import ENTRIES, activities, duration, extract, write_csv

# Four independent requests share each arrival in the changing-membership trace in traffic.rs.
MASKS = [mask for mask in [1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 3] * 3 for _ in range(4)]
STAMPS = ("arrival_ns", "submit_ns", "queued_ns", "finish_ns")
INTERVALS = ("queue_ns", "service_ns", "latency_ns", "dispatch_ns", "pending_ns")


def check_schedule(record):
    """Validate the submission frontier from timestamps without requiring in-order completion."""
    pages = record["workload"] == "Pages"
    count = len(MASKS) if pages else 24
    masks = record.get("masks")
    if masks != (MASKS if pages else []) or any(type(mask) is not int for mask in masks):
        raise ValueError("unexpected active rows")
    for field in ("depth", "peak", "elapsed_ns") + (() if pages else ("bytes", "grid")):
        if type(record.get(field)) is not int or record[field] <= 0:
            raise ValueError(f"invalid {field}")
    if type(record.get("retries")) is not int or record["retries"] < 0:
        raise ValueError("invalid retry count")
    for field in STAMPS:
        times = record.get(field)
        if not isinstance(times, list) or len(times) != count or any(type(t) is not int or t < 0 for t in times):
            raise ValueError(f"invalid {field} samples")

    peak = previous = arrival = 0
    pending = []
    for i, (arrived, submit, queued, finish) in enumerate(zip(*(record[field] for field in STAMPS))):
        if pages and i % 4 == 0:
            if pending and arrived < max(pending):
                raise ValueError("next tick arrived before drain")
            arrival = arrived
        if arrived != arrival:
            raise ValueError("inconsistent request arrivals")
        if not max(previous, arrived) <= submit <= queued <= finish <= record["elapsed_ns"] or submit == finish:
            raise ValueError("invalid submission or completion order")
        previous = queued
        pending = [end for end in pending if end > submit] + [finish]
        peak = max(peak, len(pending))
    if peak != record["peak"] or peak != record["depth"]:
        raise ValueError("unexpected number of outstanding requests")


def trials(text: str) -> list[dict]:
    """Require the full ordered set of depths or dispatch policies for each enabled adapter."""
    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected a completed overlap test")
    records = [json.loads(line[8:]) for line in text.splitlines() if line.startswith("overlap {")]
    if not records:
        raise ValueError("missing overlap measurements")
    reverse = records[0].get("reverse")
    if type(reverse) is not bool or any(r.get("reverse") is not reverse for r in records):
        raise ValueError("inconsistent execution direction")
    adapters = [a for a in ("Triton", "CuTile", "Mosaic") if any(r.get("backend") == a for r in records)]
    short = records[0].get("short", False)
    if type(short) is not bool or any(r.get("short", False) is not short for r in records):
        raise ValueError("inconsistent dispatch comparison")
    if short:
        policies = [("Pages", 4, workers, direct) for direct in (False, True) for workers in (0, 4)]
        if reverse:
            policies.reverse()
        for r in records:
            if (type(r.get("direct")) is not bool or type(r.get("workers")) is not int
                    or type(r.get("startup_ns")) is not int or r["startup_ns"] < 0
                    or type(r.get("raw_copies")) is not int or r["raw_copies"] != (144 if r["direct"] else 0)):
                raise ValueError("unverified readback or dispatch policy")
    else:
        depths = (4, 1) if reverse else (1, 4)
        workloads = [w for w in ("Pages", "Vector") if any(r.get("workload") == w for r in records)]
        policies = [(workload, depth, 0, False) for workload in workloads for depth in depths]
    expected = [(backend, *policy) for backend in adapters for policy in policies]
    actual = [(r.get("backend"), r.get("workload"), r.get("depth"), r.get("workers", 0),
               r.get("direct", False)) for r in records]
    if actual != expected:
        raise ValueError("incomplete or out-of-order overlap trials")
    for record in records:
        check_schedule(record)
    if len({(r["bytes"], r["grid"]) for r in records if r["workload"] == "Vector"}) > 1:
        raise ValueError("inconsistent vector configuration")
    return records


def overlap(row, name, copies, explicit, kernels):
    """Intersect device intervals, excluding gaps between kernels and counting each copy at most once."""
    total = duration(copies)
    row[name + "_count"] = len(copies)
    row[name + "_bytes"] = sum(m["bytes"] for m in copies)
    row[name + "_ns"] = total
    for label, work in (("explicit", explicit), ("all", kernels)):
        shared = total + duration(work) - duration(copies + work)
        count = sum(any(k["start"] < m["end"] and m["start"] < k["end"] for k in work) for m in copies)
        prefix = f"{name}_{label}_overlap_"
        row[prefix + "count"] = count
        row[prefix + "ns"] = shared
        row[prefix + "fraction"] = shared / total


def device_work(record, lower, upper, kernels, moves):
    """Check counts, sizes and grids before measuring copy overlap across independent requests."""
    if lower >= upper:
        raise ValueError("inverted overlap markers")
    for event in kernels + moves:
        if event["start"] < upper and lower < event["end"] and not lower <= event["start"] < event["end"] <= upper:
            raise ValueError("activity crosses overlap marker")
    work = [k for k in kernels if lower <= k["start"] < upper]
    copies = [m for m in moves if lower <= m["start"] < upper]
    if any(e["end"] <= e["start"] for e in work + copies):
        raise ValueError("invalid CUDA activity duration")
    if any(k["graph_node_id"] or k["graph_id"] for k in work):
        raise ValueError("unexpected CUDA graph kernel")
    if any(m["kind"] not in (1, 2, 8, -1) or m["bytes"] <= 0 for m in copies):
        raise ValueError("unexpected CUDA transfer")
    pages = record["workload"] == "Pages"
    writes = [m for m in copies if m["kind"] == 1]
    uploads = [m for m in writes if not (pages and m["bytes"] == 64)]
    reads = [m for m in copies if m["kind"] == 2]
    inputs = [24592] * len(MASKS) if pages else [record["bytes"]] * 24
    outputs = [16384] * 144 if pages else [record["bytes"]] * 24
    if len(writes) - len(uploads) != (2 if pages else 0) or [m["bytes"] for m in uploads] != inputs:
        raise ValueError("unexpected packet or weight transfers")
    if [m["bytes"] for m in reads] != outputs:
        raise ValueError("unexpected result transfers")
    symbol = ENTRIES[record["backend"].lower()][0]
    symbols = {entry for entry, _ in ENTRIES.values()}
    explicit = [k for k in work if k["name"] in symbols]
    grid, count = (8, 264) if pages else (record["grid"], 24)
    actual = [(k["name"], k["gridX"], k["gridY"], k["gridZ"]) for k in explicit]
    if actual != [(symbol, grid, 1, 1)] * count:
        raise ValueError("unexpected explicit kernel choices")

    # Check cumulative dependencies without assigning individual CUDA copies to requests. All four
    # lanes of a tick have the same mask. Cancelled ticks drain every lane without reading results.
    uploaded = sorted(m["end"] for m in uploads)
    finished = sorted(k["end"] for k in explicit)
    completions = [m["end"] for m in reads]
    launch = read = 0
    for i, mask in enumerate(MASKS if pages else [1] * len(uploads)):
        if explicit[launch]["start"] < uploaded[i]:
            raise ValueError("kernel before input upload")
        launch += mask.bit_count()
        if pages and i // 4 % 13 == 8:
            completions.append(finished[launch - 1])
        else:
            if reads[read]["start"] < finished[launch - 1]:
                raise ValueError("result before kernel completion")
            read += 1

    row = metrics(work, copies)
    if pages and row["full_pool_copies"]:
        raise ValueError("full pool copy in paged workload")
    if not pages:
        row["full_pool_copies"] = None
    window = upper - lower
    uncovered = window - duration(work + copies)
    row.update(window_ns=window, uncovered_ns=uncovered, uncovered_fraction=uncovered / window,
               explicit_launches=len(explicit), explicit_kernel_ns=duration(explicit))
    overlap(row, "upload", uploads, explicit, work)
    overlap(row, "readback", reads, explicit, work)
    overlap(row, "combined", uploads + reads, explicit, work)
    if record["depth"] == 1 and row["combined_explicit_overlap_ns"]:
        raise ValueError("unexpected copy overlap with serial requests")
    if any(m["start"] < end for m, end in zip(uploads[record["depth"]:], sorted(completions))):
        raise ValueError("input transfers exceed pipeline capacity")
    return row


def analyze(records, db=None):
    """Return trial totals and nearest-rank percentiles plus request samples in submission order."""
    if db is not None:
        api, kernels, moves = activities(db)
        marks = [m for m in moves if m["kind"] == 2 and m["bytes"] == 1324]
        if len(marks) != 2 * len(records) or len({e["device"] for e in kernels + moves}) != 1:
            raise ValueError("expected one pair of markers per trial on one device")
        if any(m["start"] >= m["end"] for m in marks) or any(a["end"] > b["start"] for a, b in zip(marks, marks[1:])):
            raise ValueError("invalid CUDA markers")
    rows, samples = [], []
    for index, record in enumerate(records):
        key = {k: record[k] for k in ("backend", "workload", "depth", "reverse")}
        if record.get("short"):
            key.update(workers=record["workers"], direct=record["direct"])
        requests = []
        for i, (arrival, submit, queued, finish) in enumerate(zip(*(record[field] for field in STAMPS))):
            requests.append(dict(
                **key, request=i, mask=record["masks"][i] if record["masks"] else None,
                arrival_ns=arrival, submit_ns=submit, queued_ns=queued, finish_ns=finish,
                queue_ns=submit - arrival, service_ns=finish - submit, latency_ns=finish - arrival,
                dispatch_ns=queued - submit, pending_ns=finish - queued,
            ))
        row = dict(**key, requests=len(requests), peak=record["peak"], retries=record["retries"],
                   elapsed_ns=record["elapsed_ns"], requests_per_second=len(requests) * 1e9 / record["elapsed_ns"],
                   bytes=record.get("bytes", 24592), grid=record.get("grid", 8))
        if record.get("short"):
            row.update(startup_ns=record["startup_ns"], raw_copies=record["raw_copies"])
        percentiles(row, requests, INTERVALS)
        if db is not None:
            lower, upper = marks[2 * index]["end"], marks[2 * index + 1]["start"]
            if any(a["kind"] == "launch" and lower <= a["start"] < upper for a in api):
                raise ValueError("unexpected CUDA graph launch")
            for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
                columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
                graph = "graphNodeId != 0 OR graphId != 0" if "graphId" in columns else "graphNodeId != 0"
                if db.execute(f"SELECT 1 FROM {table} WHERE ({graph}) AND start >= ? AND start < ? LIMIT 1",
                              (lower, upper)).fetchone():
                    raise ValueError("unexpected CUDA graph transfer")
            row.update(device_work(record, lower, upper, kernels, moves))
        rows.append(row)
        samples.extend(requests)
    return rows, samples


def main():
    """Summarize one process, optionally with a matching Nsight Systems trace and per-request CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="save a reduced SQLite trace")
    parser.add_argument("--samples", type=Path, help="write the individual requests in submission order")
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
