#!/usr/bin/env python3
"""Check one changing-membership trial in process order and optionally measure the GPU work in each window.

Every timed step uploads two token arrays, two append maps, the queries, page table and lengths.
Each replacement also uploads a weight vector. Use the first upload of each step to group launches.
Cancellation deliberately skips three of the 39 output downloads. The measured window includes the
host's work on policy changes, result delivery and group consumption. Idle time here is the part of
that window with no observed kernels, transfers or fills, irrespective of cause.
"""

import argparse
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from megakernel_replay import ENTRIES, activities, duration, extract, write_csv


def trials(text: str) -> list[dict]:
    """Require all policies for each enabled adapter in a single successful run."""
    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected a completed traffic test")
    records = [json.loads(line) for line in re.findall(r"^traffic (\{.*\})$", text, re.MULTILINE)]
    if not records or len(records) % 3:
        raise ValueError("incomplete policy comparison")
    order = ["Ordinary", "Direct", "Mixed"]
    if records[0]["reverse"]:
        order.reverse()
    adapters = set()
    for index in range(0, len(records), 3):
        group = records[index:index + 3]
        backend = group[0]["backend"]
        if backend in adapters or [r["mode"] for r in group] != order:
            raise ValueError("duplicate adapter or incorrect policy order")
        adapters.add(backend)
        for record in group:
            if record["backend"] != backend or record["reverse"] != records[0]["reverse"]:
                raise ValueError("inconsistent execution order")
            direct = record["direct"]
            count = {"Ordinary": 0, "Direct": 39, "Mixed": 9}[record["mode"]]
            if len(direct) != 39 or sum(direct) != count or record["direct_calls"] != count:
                raise ValueError("unexpected warmed selections")
            work = record["work"]
            counts = (work["active"], work["discarded"], work["consumed_groups"], work["consumed_actions"])
            if counts != (66, 21, 2, 12):
                raise ValueError("incorrect useful work")
    return records


def device_work(record, lower, upper, kernels, moves):
    """Validate the boundaries, uploads and per-step kernel choices against the host record."""
    if lower >= upper:
        raise ValueError("inverted traffic markers")
    for event in kernels + moves:
        if event["start"] < upper and lower < event["end"] and not lower <= event["start"] <= event["end"] <= upper:
            raise ValueError("activity crosses traffic marker")
    work = [event for event in kernels if lower <= event["start"] < upper]
    copies = [event for event in moves if lower <= event["start"] < upper]
    if not work or any(k["graph_node_id"] for k in work):
        raise ValueError("expected uncaptured kernels")
    uploads = [m for m in copies if m["kind"] == 1]
    downloads = [m for m in copies if m["kind"] == 2]
    sizes = [4096, 4096, 16, 16, 16384, 32, 16] * 13
    if [m["bytes"] for m in uploads] != sizes + [64] + sizes + [64] + sizes:
        raise ValueError("unexpected token, metadata or weight transfers")
    if [m["bytes"] for m in downloads] != [16384] * 36:
        raise ValueError("unexpected delivery transfers")
    starts = [m["start"] for m in uploads if m["bytes"] != 64][::7]
    name = ENTRIES[record["backend"].lower()][0]
    known = {entry for entry, _ in ENTRIES.values()}
    for index, direct in enumerate(record["direct"]):
        lo, hi = starts[index], starts[index + 1] if index + 1 < len(starts) else upper
        step = [k for k in work if lo <= k["start"] < hi]
        explicit = [(k["name"], k["gridX"]) for k in step if k["name"] in known]
        if not step or explicit != ([(name, 32), (name, 16)] if direct else []):
            raise ValueError(f"kernel choice mismatch at step {index}")
    window = upper - lower
    active = duration(work + copies)
    return dict(window_ns=window, launches=len(work), kernel_ns=duration(work), transfer_fill_ns=duration(copies),
                uncovered_ns=window - active, uncovered_fraction=(window - active) / window,
                htod_bytes=sum(m["bytes"] for m in uploads), dtoh_bytes=sum(m["bytes"] for m in downloads),
                dtod_bytes=sum(m["bytes"] for m in copies if m["kind"] == 8))


def analyze(records, db=None):
    """Keep profiled timings separate from unprofiled host results, including publication and delay tails."""
    if db is not None:
        _, kernels, moves = activities(db)
        marks = [m for m in moves if m["kind"] == 2 and m["bytes"] == 1204]
        if len(marks) != 2 * len(records) or len({e["device"] for e in kernels + moves}) != 1:
            raise ValueError("expected one pair of markers per trial on one device")
    for index, record in enumerate(records):
        sessions, work = record["sessions"], record["work"]
        row = {k: record[k] for k in ("backend", "mode", "reverse", "elapsed_ns", "direct_calls",
                                      "membership_changes", "resident_bytes", "client_peak_bytes")}
        row.update(pending_updates=sum(record["pending_at_update"]), sessions=sessions["met_deadlines"],
                   sessions_per_second=sessions["local_sessions_per_second"], fairness=sessions["jain_index"],
                   starved=sessions["starved_over_four_ticks"], groups=work["consumed_groups"],
                   actions_per_second=work["local_actions_per_second"], discarded=work["discarded"])
        for source in (record, sessions):
            for key, dist in source.items():
                if key.endswith("_ns") and isinstance(dist, dict):
                    for rank in ("p50", "p95", "p99"):
                        row[f"{key[:-3]}_{rank}_ns"] = dist[rank]
        if db is not None:
            row.update(device_work(record, marks[index * 2]["end"], marks[index * 2 + 1]["start"], kernels, moves))
        yield row


def main():
    """Summarize the log alone or with its matched Nsight Systems trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    records = trials(args.log.read_text())
    if not args.trace:
        if args.export:
            parser.error("--export requires --trace")
        write_csv(sys.stdout, list(analyze(records)))
        return
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        extract(db, args.trace)
        if args.export:
            with args.export.open("xb") as output:
                output.write(db.serialize())
        write_csv(sys.stdout, list(analyze(records, db)))


if __name__ == "__main__":
    main()
