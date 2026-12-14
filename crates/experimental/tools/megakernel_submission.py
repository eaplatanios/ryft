#!/usr/bin/env python3
"""Compare individual submissions with one submission for four independent requests.

Each tick starts with four arrivals and drains before the next tick. Latency starts at arrival and
service starts at admission. Both include rejected and cancelled requests. The submission timer covers
one host invocation. Its amortized cost divides that interval by the number of requests sharing it.
Concurrent worker intervals can overlap. Use elapsed time for throughput.

Use a matching Nsight Systems trace for device counts and durations. Report unprofiled host timings
separately. The time outside the union of recorded kernels, transfers and fills includes scheduling gaps.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from megakernel_overlap import MASKS, STAMPS, check_launches, windows
from megakernel_pages import metrics, percentiles
from megakernel_replay import API_TABLES, duration, extract, write_csv

POLICIES = ("inline", "workers", "group")
COUNTS = ("submissions", "elapsed_ns", "program_ns", "startup_ns", "scratch_bytes", "host_bytes", "retries")
LANES = 4
PACKET = 24592
RESULT = 16384


def trials(text):
    """Require one complete set of policies in each enabled adapter's logged order."""
    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected a completed submission test")
    records = [json.loads(line.split(" ", 1)[1]) for line in text.splitlines() if line.startswith("submission {")]
    if not records:
        raise ValueError("missing submission measurements")
    reverse = records[0].get("reverse")
    if type(reverse) is not bool or any(r.get("reverse") is not reverse for r in records):
        raise ValueError("inconsistent execution direction")
    policies = POLICIES[::-1] if reverse else POLICIES
    adapters = [a for a in ("Triton", "CuTile", "Mosaic") if any(r.get("backend") == a for r in records)]
    actual = [(r.get("backend"), r.get("policy")) for r in records]
    if actual != [(a, p) for a in adapters for p in policies]:
        raise ValueError("incomplete or out-of-order submission trials")
    return records


def packet_bytes(width):
    """Align subsequent requests to 256 bytes for direct Mosaic input slices."""
    return width * PACKET + (width - 1) * (-PACKET % 256)


def host_work(record, width):
    """Validate the arrival barriers and queue intervals before measuring request and invocation costs."""
    if record.get("masks") != MASKS or any(type(m) is not int for m in record["masks"]):
        raise ValueError("unexpected active rows")
    for name in COUNTS:
        if type(record.get(name)) is not int or record[name] < 0:
            raise ValueError(f"invalid {name}")
    storage = LANES // width * packet_bytes(width) + LANES * RESULT
    if record["submissions"] * width != len(MASKS) or record["host_bytes"] != storage:
        raise ValueError("inconsistent invocation count or retained storage")
    for name in (*STAMPS, "submission_ns"):
        values = record.get(name)
        count = record["submissions"] if name == "submission_ns" else len(MASKS)
        if not isinstance(values, list) or len(values) != count or any(type(t) is not int or t < 0 for t in values):
            raise ValueError(f"invalid {name} samples")

    previous = drain = 0
    requests = []
    for i, (arrival, submit, queued, finish) in enumerate(zip(*(record[name] for name in STAMPS))):
        if i % LANES == 0 and arrival < drain:
            raise ValueError("next tick arrived before drain")
        if arrival != record["arrival_ns"][i - i % LANES]:
            raise ValueError("inconsistent request arrivals")
        if not arrival <= submit <= queued <= finish <= record["elapsed_ns"]:
            raise ValueError("invalid request timing")
        if i % width == 0:
            if submit < previous:
                raise ValueError("overlapping dispatch intervals")
        elif (submit, queued) != (record["submit_ns"][i - 1], previous):
            raise ValueError("inconsistent group admission")
        # Workers can begin after the caller returns. The submission must finish before this request drains.
        if not 0 < record["submission_ns"][i // width] <= finish - submit:
            raise ValueError("submission outside request")
        previous = queued
        drain = max(drain, finish)
        requests.append(dict(queue_ns=submit - arrival, service_ns=finish - submit, latency_ns=finish - arrival))

    row = {k: record[k] for k in ("backend", "policy", "reverse", *COUNTS)}
    row.update(requests=len(requests), requests_per_second=len(requests) * 1e9 / record["elapsed_ns"],
               drain_ns=record["elapsed_ns"] - drain)
    percentiles(row, requests, ["queue_ns", "service_ns", "latency_ns"])
    percentiles(row, [dict(submission_ns=t) for t in record["submission_ns"]], ["submission_ns"])
    row["submission_per_request_p50_ns"] = row["submission_p50_ns"] / width
    return row


def device_work(backend, width, lower, upper, kernels, moves):
    """Check the same live rows, two weight updates and a full drain between successive ticks."""
    work = [k for k in kernels if k["start"] < upper and lower < k["end"]]
    copies = [m for m in moves if m["start"] < upper and lower < m["end"]]
    if any(not lower <= e["start"] < e["end"] <= upper for e in work + copies):
        raise ValueError("invalid activity or marker crossing")
    if any(k["graph_id"] or k["graph_node_id"] for k in work):
        raise ValueError("unexpected graph kernel")
    if any(m["kind"] not in (1, 2, 8, -1) or m["bytes"] <= 0 for m in copies):
        raise ValueError("unexpected CUDA transfer")
    writes = [m for m in copies if m["kind"] == 1]
    inputs = [m for m in writes if m["bytes"] != 64]
    outputs = [m for m in copies if m["kind"] == 2]
    if len(writes) - len(inputs) != 2 or [m["bytes"] for m in inputs] != [packet_bytes(width)] * (len(MASKS) // width):
        raise ValueError("unexpected packet or weight uploads")
    if [m["bytes"] for m in outputs] != [width * RESULT] * (144 // width):
        raise ValueError("unexpected result transfers")

    # All lanes in a tick have the same mask. Count the dependencies that must have completed before
    # each new operation without guessing which simultaneous request owns a particular device event.
    explicit = check_launches(dict(backend=backend), work, MASKS)
    uploaded = sorted(m["end"] for m in inputs)
    finished = sorted(k["end"] for k in explicit)
    drain = lower
    launch = read = 0
    for i, mask in enumerate(MASKS[::width]):
        tick, lane = divmod(i * width, LANES)
        if lane == 0 and inputs[i]["start"] < drain:
            raise ValueError("upload before previous tick drained")
        if explicit[launch]["start"] < uploaded[i]:
            raise ValueError("kernel before packet upload")
        launch += width * mask.bit_count()
        drain = max(drain, finished[launch - 1])
        if tick % 13 != 8:
            if outputs[read]["start"] < finished[launch - 1]:
                raise ValueError("result before kernel completion")
            drain = max(drain, outputs[read]["end"])
            read += 1

    row = metrics(work, copies)
    if row["full_pool_copies"]:
        raise ValueError("unexpected full pool copy")
    window = upper - lower
    uncovered = window - duration(work + copies)
    row.update(window_ns=window, uncovered_ns=uncovered, uncovered_fraction=uncovered / window,
               explicit_launches=len(explicit), explicit_kernel_ns=duration(explicit))
    return row


def analyze(records, db=None):
    """Report one row per policy, optionally with uncaptured CUDA activity from the same run."""
    if db is not None:
        marks, kernels, moves = windows(db, records, 1324)
    rows = []
    for i, record in enumerate(records):
        width = LANES if record["policy"] == "group" else 1
        row = host_work(record, width)
        if db is not None:
            lo, hi = marks[2 * i]["end"], marks[2 * i + 1]["start"]
            for table in API_TABLES:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                    continue
                if db.execute(f"""
                    SELECT 1 FROM {table} a JOIN StringIds s ON a.nameId=s.id
                    WHERE s.value LIKE '%Stream%Capture%' AND a.start < ? AND a.end > ? LIMIT 1
                """, (hi, lo)).fetchone():
                    raise ValueError("unexpected graph capture")
            row.update(device_work(record["backend"], width, lo, hi, kernels, moves))
        rows.append(row)
    return rows


def main():
    """Summarize one successful test and optionally retain its reduced device trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="save a reduced SQLite trace")
    args = parser.parse_args()
    records = trials(args.log.read_text())
    if args.trace:
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            extract(db, args.trace)
            rows = analyze(records, db)
            if args.export:
                with args.export.open("xb") as output:
                    output.write(db.serialize())
    else:
        if args.export:
            parser.error("--export requires --trace")
        rows = analyze(records)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
