#!/usr/bin/env python3
"""Compare pipeline depths or host dispatch policies from one successful overlap benchmark.

Queue time starts at arrival and service starts before packing. Latency includes both through commit.
Request counts include cancellations and rejected results. Their completion times include draining.
The profiler markers use the GPU clock. Measure overlap as the intersection of the union of input or
result copy intervals with the union of explicit Ryft kernels, then with all kernels. A copy counts once
even when it overlaps multiple launches. Combined time counts simultaneous transfers once. Exclude the
two policy updates from overlap while retaining them in total host uploads and device busy time.

Phase 2 timestamps are relative to the end of the first marker on the host. Per-stage totals use
interval unions across requests. A worker can start before dispatch returns. Never sum worker and
caller spans or add them to GPU time. Attribute GPU events only through matching CUDA correlation IDs,
submitting thread and timing bounds. Events without a unique match remain in the trial totals.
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
POLICIES = [
    ("dense", 0, False), ("dense", 4, False), ("dense", 0, True), ("dense", 4, True),
    ("prepared", 4, False), ("prepared", 4, True), ("rows", 4, False), ("grouped", 4, False),
]
STAGES = {
    "admission": ("submit", "pack"), "packing": ("pack", "handoff"), "handoff": ("handoff", "worker"),
    "worker_setup": ("worker", "upload"),
    "allocation_upload": ("upload", "uploaded"), "submission": ("uploaded", "launched"),
    "dependent_copy": ("launched", "copy"), "wait": ("wait", "wake"), "publication": ("wake", "publish"),
    "delivery": ("publish", "finish"),
}


def check_markers(record):
    """Verify the measured origin and elapsed interval against the two host marker calls."""
    markers = record.get("marker_ns")
    if (not isinstance(markers, list) or len(markers) != 4 or any(type(t) is not int or t < 0 for t in markers)
            or not markers[0] < markers[1] < markers[2] < markers[3]
            or markers[2] - markers[1] != record["elapsed_ns"]):
        raise ValueError("invalid host marker timestamps")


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
    fields = set(STAMPS)
    if record.get("phase2"):
        check_markers(record)
        if record.get("path") not in {path for path, _, _ in POLICIES}:
            raise ValueError("missing dispatch path")
        for field in ("slot_retries", "program_ns", "scratch_bytes", "host_bytes"):
            if type(record.get(field)) is not int or record[field] < 0:
                raise ValueError(f"invalid {field}")
        if (record["slot_retries"] > record["retries"]
                or record["host_bytes"] != 4 * (24592 + 16384) + 16384 * (record.get("path") == "rows")):
            raise ValueError("inconsistent packet slots or retained bytes")
        fields.update(("occupancy", "worker_tid"))
        fields.update(name + "_ns" for stage in STAGES.values() for name in stage)
    for field in fields:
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
        if record.get("phase2"):
            if record["occupancy"][i] != len(pending):
                raise ValueError("inconsistent queue occupancy")
            worker = record["worker_ns"][i]
            if not (submit <= record["pack_ns"][i] <= record["handoff_ns"][i] <= min(worker, queued)
                    and worker <= record["upload_ns"][i] <= record["uploaded_ns"][i] <= record["launched_ns"][i]
                    <= record["copy_ns"][i] <= record["wake_ns"][i] <= record["publish_ns"][i] <= finish
                    and queued <= record["wait_ns"][i] <= record["wake_ns"][i]):
                raise ValueError("invalid worker or completion interval")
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
    phase2 = records[0].get("phase2", False)
    if (type(phase2) is not bool or any(r.get("phase2", False) is not phase2 for r in records)
            or (phase2 and not short)):
        raise ValueError("inconsistent phase 2 measurements")
    if short:
        selected = POLICIES if phase2 else POLICIES[:4]
        policies = [("Pages", 4, workers, direct, path) for path, workers, direct in selected]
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
        policies = [(workload, depth, 0, False, "dense") for workload in workloads for depth in depths]
    expected = [(backend, *policy) for backend in adapters for policy in policies]
    actual = [(r.get("backend"), r.get("workload"), r.get("depth"), r.get("workers", 0),
               r.get("direct", False), r.get("path", "dense")) for r in records]
    if actual != expected:
        raise ValueError("incomplete or out-of-order overlap trials")
    for record in records:
        check_schedule(record)
    if len({(r["bytes"], r["grid"]) for r in records if r["workload"] == "Vector"}) > 1:
        raise ValueError("inconsistent vector configuration")
    return records


def host_work(record, requests, row):
    """Measure wall intervals across concurrent workers and separate blocked time from dispatch."""
    row.update({k: record[k] for k in ("program_ns", "scratch_bytes", "host_bytes", "slot_retries")})
    row["drain_ns"] = record["elapsed_ns"] - max(record["finish_ns"])
    row["mean_occupancy"] = sum(r["service_ns"] for r in requests) / record["elapsed_ns"]
    row["active_rows"] = sum(mask.bit_count() for mask in MASKS)
    row["grouped_pairs"] = MASKS.count(3) if record["path"] == "grouped" else 0
    row["upload_padding_bytes"] = 0
    row["readback_padding_bytes"] = 0
    for i, sample in enumerate(requests):
        tick, lane = divmod(i, 4)
        outcome = {4: "rejected", 8: "cancelled"}.get(tick % 13, "committed")
        sample.update(tick=tick, lane=lane, outcome=outcome)
        # Each dense packet holds two rows regardless of occupancy. A cancelled request has no
        # readback. Separate row results never transfer the inactive half of a dense output.
        if sample["mask"] != 3:
            row["upload_padding_bytes"] += 24592 // 2
            if outcome != "cancelled" and record["path"] != "rows":
                row["readback_padding_bytes"] += 8192
        sample["occupancy"] = record["occupancy"][i]
        for field in ("pack", "handoff", "worker", "upload", "uploaded", "launched", "copy", "wait", "wake", "publish"):
            sample[field + "_ns"] = record[field + "_ns"][i]
    active = [dict(start=r["handoff_ns"], end=r["queued_ns"]) for r in requests]
    for name, (start, end) in STAGES.items():
        field = "host_" + name + "_ns"
        events = [dict(start=r[start + "_ns"], end=r[end + "_ns"]) for r in requests]
        for sample, event in zip(requests, events):
            sample[field] = event["end"] - event["start"]
        percentiles(row, requests, [field])
        row[field] = duration(events)
        if name not in ("wait", "handoff"):
            active.extend(events)
    row["host_covered_ns"] = duration(active)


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


def check_launches(record, kernels, masks):
    """Verify the expected launch identity and count, accepting a flattened two-row grid."""
    symbol = ENTRIES[record["backend"].lower()][0]
    symbols = {entry for entry, _ in ENTRIES.values()}
    explicit = [k for k in kernels if k["name"] in symbols]
    grouped = record.get("path") == "grouped"
    grids = []
    for mask in masks:
        if grouped and mask == 3:
            grids.append(((8, 2, 1), (16, 1, 1)))
        else:
            grids.extend([((record.get("grid", 8), 1, 1),)] * mask.bit_count())
    if len(grids) != len(explicit) or any(
        k["name"] != symbol or (k["gridX"], k["gridY"], k["gridZ"]) not in allowed
        for k, allowed in zip(explicit, grids)
    ):
        raise ValueError("unexpected explicit kernel choices")
    return explicit


def owners(choices, capacity):
    """Keep every possible assignment for each copy in one four-lane tick, at most eight copies."""
    possible = [set() for _ in choices]
    path = []

    def visit():
        if len(path) == len(choices):
            for options, lane in zip(possible, path):
                options.add(lane)
            return
        for lane in choices[len(path)]:
            if path.count(lane) < capacity:
                path.append(lane)
                visit()
                path.pop()

    visit()
    if not all(possible):
        raise ValueError("no feasible assignment of copies to requests")
    return possible


def assign_copies(requests, assigned, symbols, unmatched, earliest, latest):
    """PJRT can submit a copy from another thread. The tick barrier still bounds its possible owners.

    Use the most permissive clock bounds for each edge and the known number of copies per request.
    Attribute an event only when every feasible ordering within a tick gives it the same owner.
    """
    direct = {id(event): i for i, group in enumerate(assigned) for event in group}
    inferred = set()
    for kind in (1, 2):
        copies = sorted((e for e in unmatched + [e for group in assigned for e in group] if e.get("kind") == kind),
                        key=lambda e: e["start"])
        cursor = 0
        for base in range(0, len(requests), 4):
            first = requests[base]
            if kind == 2 and first["outcome"] == "cancelled":
                continue
            rows = kind == 2 and first["path"] == "rows"
            count = first["mask"].bit_count() if rows else 1
            group = copies[cursor:cursor + 4 * count]
            cursor += 4 * count
            choices = []
            for event in group:
                candidates = []
                for i in range(base, base + 4):
                    if direct.get(id(event), i) != i:
                        continue
                    sample = requests[i]
                    begin = earliest + sample["upload_ns" if kind == 1 else "launched_ns"]
                    end = latest + sample["wake_ns"]
                    for launch in assigned[i]:
                        if launch.get("name") in symbols:
                            if kind == 1:
                                end = min(end, launch["start"])
                            elif not rows:
                                begin = max(begin, launch["end"])
                    if begin <= event["start"] and event["end"] <= end:
                        candidates.append(i)
                choices.append(candidates)
            for event, candidates in zip(group, owners(choices, count)):
                if len(candidates) == 1 and id(event) not in direct:
                    assigned[next(iter(candidates))].append(event)
                    inferred.add(id(event))
        if cursor != len(copies):
            raise ValueError("copy count differs from the admitted requests")
    unmatched[:] = [event for event in unmatched if id(event) not in inferred]
    return len(inferred)


def correlate(record, requests, row, events, explicit, links):
    """Bound the host clock origin between the two marker readbacks and match only unique submissions."""
    first, last, api = links
    start, origin, _, end = record["marker_ns"]
    earliest = max(first["end"], last["end"] - (end - origin))
    latest = min(last["start"] - record["elapsed_ns"], first["start"] + (origin - start))
    if latest < earliest:
        raise ValueError("inconsistent host and device marker bounds")
    row["clock_uncertainty_ns"] = latest - earliest
    assigned = [[] for _ in requests]
    unmatched = []
    for event in events:
        if event.get("kind") == 1 and event["bytes"] == 64:
            continue
        candidates = set()
        for begin, finish, tid in api.get(event["correlation"], []):
            if not tid or begin > finish or begin > event["start"]:
                continue
            for i, sample in enumerate(requests):
                if tid != record["worker_tid"][i]:
                    continue
                # One origin must put the entire submitting API in the worker callback and the
                # device completion before the caller retires this key.
                lo = max(earliest, finish - sample["copy_ns"], event["end"] - sample["finish_ns"])
                hi = min(latest, begin - sample["worker_ns"])
                if lo <= hi:
                    candidates.add(i)
        target = assigned[candidates.pop()] if len(candidates) == 1 else unmatched
        target.append(event)
    symbols = {k["name"] for k in explicit}
    row["inferred_copies"] = assign_copies(requests, assigned, symbols, unmatched, earliest, latest)
    for sample, group in zip(requests, assigned):
        sample["gpu_covered_ns"] = duration(group)
        for field, selected in (
            ("explicit", [e for e in group if e.get("name") in symbols]),
            ("kernel", [e for e in group if "name" in e]),
            ("upload", [e for e in group if e.get("kind") == 1]),
            ("readback", [e for e in group if e.get("kind") == 2]),
        ):
            sample[f"gpu_{field}_count"] = len(selected)
            sample[f"gpu_{field}_ns"] = duration(selected)
    row["attributed_explicit_launches"] = sum(r["gpu_explicit_count"] for r in requests)
    row["attributed_uploads"] = sum(r["gpu_upload_count"] for r in requests)
    row["attributed_readbacks"] = sum(r["gpu_readback_count"] for r in requests)
    row["unattributed_events"] = len(unmatched)
    row["unattributed_ns"] = duration(unmatched)


def device_work(record, lower, upper, kernels, moves, requests=None, links=None):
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
    rows = record.get("path") == "rows"
    writes = [m for m in copies if m["kind"] == 1]
    uploads = [m for m in writes if not (pages and m["bytes"] == 64)]
    reads = [m for m in copies if m["kind"] == 2]
    inputs = [24592] * len(MASKS) if pages else [record["bytes"]] * 24
    outputs = ([8192] * 252 if rows else [16384] * 144) if pages else [record["bytes"]] * 24
    if len(writes) - len(uploads) != (2 if pages else 0) or [m["bytes"] for m in uploads] != inputs:
        raise ValueError("unexpected packet or weight transfers")
    if [m["bytes"] for m in reads] != outputs:
        raise ValueError("unexpected result transfers")
    masks = MASKS if pages else [1] * len(uploads)
    explicit = check_launches(record, work, masks)

    # Check cumulative dependencies without assigning individual CUDA copies to requests. All four
    # lanes of a tick have the same mask. Cancelled ticks drain every lane without reading results.
    uploaded = sorted(m["end"] for m in uploads)
    finished = sorted(k["end"] for k in explicit)
    returned = sorted(m["end"] for m in reads)
    completions = []
    launch = read = 0
    for i, mask in enumerate(masks):
        if explicit[launch]["start"] < uploaded[i]:
            raise ValueError("kernel before input upload")
        launch += 1 if record.get("path") == "grouped" else mask.bit_count()
        if pages and i // 4 % 13 == 8:
            completions.append(finished[launch - 1])
        else:
            size = mask.bit_count() if rows else 1
            for end in finished[launch - size:launch]:
                if reads[read]["start"] < end:
                    raise ValueError("result before kernel completion")
                read += 1
            completions.append(returned[read - 1])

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
    if record.get("phase2"):
        correlate(record, requests, row, work + copies, explicit, links)
    return row


def windows(db, records, size):
    """Identify uncaptured device intervals by the two readbacks enclosing each trial."""
    api, kernels, moves = activities(db)
    marks = [m for m in moves if m["kind"] == 2 and m["bytes"] == size]
    if len(marks) != 2 * len(records) or len({e["device"] for e in kernels + moves}) != 1:
        raise ValueError("expected one pair of markers per trial on one device")
    if any(m["start"] >= m["end"] for m in marks) or any(a["end"] > b["start"] for a, b in zip(marks, marks[1:])):
        raise ValueError("invalid CUDA markers")
    for first, last in zip(marks[::2], marks[1::2]):
        lower, upper = first["end"], last["start"]
        if any(a["kind"] == "launch" and lower <= a["start"] < upper for a in api):
            raise ValueError("unexpected CUDA graph launch")
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            graph = "graphNodeId != 0 OR graphId != 0" if "graphId" in columns else "graphNodeId != 0"
            if db.execute(f"SELECT 1 FROM {table} WHERE ({graph}) AND start >= ? AND start < ? LIMIT 1",
                          (lower, upper)).fetchone():
                raise ValueError("unexpected CUDA graph transfer")
    return marks, kernels, moves


def controls(text, records, db=None):
    """Compare resident programs with the same live rows and no host transfers inside the markers."""
    data = [json.loads(line.split(" ", 1)[1]) for line in text.splitlines() if line.startswith("overlap_control {")]
    if not records[0].get("phase2"):
        if data:
            raise ValueError("unexpected resident controls")
        return []
    reverse = records[0]["reverse"]
    paths = ["dense", "unpacked", "rows", "grouped"]
    if reverse:
        paths.reverse()
    expected = [(r["backend"], path) for r in records[::len(POLICIES)] for path in paths]
    if [(r.get("backend"), r.get("path")) for r in data] != expected:
        raise ValueError("missing or reordered resident controls")
    if db is not None:
        marks, kernels, moves = windows(db, data, 1332)
    rows = []
    for i, record in enumerate(data):
        times = record.get("step_ns")
        if (record.get("reverse") is not reverse or record.get("mask") != 3 or not isinstance(times, list)
                or len(times) != 32 or any(type(t) is not int or t <= 0 for t in times)
                or any(type(record.get(k)) is not int or record[k] < 0
                       for k in ("elapsed_ns", "startup_ns", "scratch_bytes")) or sum(times) > record["elapsed_ns"]):
            raise ValueError("invalid resident control samples")
        check_markers(record)
        row = {key: record[key] for key in (
            "backend", "path", "reverse", "mask", "elapsed_ns", "startup_ns", "scratch_bytes"
        )}
        percentiles(row, [dict(step_ns=t) for t in times], ["step_ns"])
        if db is not None:
            lo, hi = marks[2 * i]["end"], marks[2 * i + 1]["start"]
            work = [k for k in kernels if k["start"] < hi and lo < k["end"]]
            copies = [m for m in moves if m["start"] < hi and lo < m["end"]]
            if (any(k["graph_id"] or k["graph_node_id"] for k in work)
                    or any(m["kind"] not in (8, -1) for m in copies)
                    or any(not lo <= e["start"] < e["end"] <= hi for e in work + copies)):
                raise ValueError("unexpected resident graph, transfer or marker crossing")
            explicit = check_launches(record, work, [3] * len(times))
            row.update(metrics(work, copies), explicit_launches=len(explicit), explicit_kernel_ns=duration(explicit),
                       window_ns=hi - lo, uncovered_ns=hi - lo - duration(work + copies))
        rows.append(row)
    return rows


def analyze(records, db=None):
    """Return trial totals and nearest-rank percentiles plus request samples in submission order."""
    if db is not None:
        marks, kernels, moves = windows(db, records, 1324)
        links = {}
        if records[0].get("phase2"):
            for start, end, correlation, tid in db.execute("SELECT start,end,correlation,tid FROM RequestAPI"):
                links.setdefault(correlation, []).append((start, end, tid))
    rows, samples = [], []
    for index, record in enumerate(records):
        key = {k: record[k] for k in ("backend", "workload", "depth", "reverse")}
        if record.get("short"):
            key.update(workers=record["workers"], direct=record["direct"])
        if record.get("phase2"):
            key.update(path=record["path"])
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
        if record.get("phase2"):
            host_work(record, requests, row)
            if record["path"] == "grouped":
                row["grid"] = None
        percentiles(row, requests, INTERVALS)
        if db is not None:
            lower, upper = marks[2 * index]["end"], marks[2 * index + 1]["start"]
            clocks = (marks[2 * index], marks[2 * index + 1], links)
            row.update(device_work(record, lower, upper, kernels, moves, requests, clocks))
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
    parser.add_argument("--controls", type=Path, help="write the paired resident control measurements")
    args = parser.parse_args()
    text = args.log.read_text()
    records = trials(text)
    if not args.trace:
        if args.export:
            parser.error("--export requires --trace")
        rows, samples = analyze(records)
        resident = controls(text, records)
    else:
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            extract(db, args.trace, requests=records[0].get("phase2", False))
            if args.export:
                with args.export.open("xb") as output:
                    output.write(db.serialize())
            rows, samples = analyze(records, db)
            resident = controls(text, records, db)
    for path, data in ((args.samples, samples), (args.controls, resident)):
        if path:
            with path.open("w", newline="") as output:
                write_csv(output, data)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
