"""Check the two-row page trace, including cancellations, before reporting host or device costs."""

import json

from collections import Counter

from cuda import ENTRIES, activities, duration, extract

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


def trials(text, case, reverse):
    """Verify the requested adapter, policy, trace and disjoint host timings for each invocation."""
    records = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("pages {")]
    modes = case["modes"][::-1] if reverse else case["modes"]
    expected = [(adapter, mode) for adapter in case["adapters"] for mode in modes]
    if [(r["backend"], r["mode"]) for r in records] != expected:
        raise ValueError("missing, repeated or unexpected adapter or page policy")

    for index, record in enumerate(records):
        if record["reverse"] is not reverse or record["masks"] != case["masks"]:
            raise ValueError("unexpected page order or active rows")
        for field in ("elapsed_ns", "startup_ns"):
            if type(record.get(field)) is not int or record[field] <= 0:
                raise ValueError(f"invalid {field}")

        scratch = record["scratch_bytes"]
        count = 3 if record["mode"] in PAGE_MODES else 1
        if not isinstance(scratch, list) or len(scratch) != count or any(type(n) is not int or n < 0 for n in scratch):
            raise ValueError("unexpected warmed page executables")
        if "Upload" in modes:
            first = records[index - index % len(modes)]
            if scratch != first["scratch_bytes"] or record["startup_ns"] != first["startup_ns"]:
                raise ValueError("expected shared warmed programs")
            for field in OBSERVATIONS:
                if type(record.get(field)) is not int or not 0 <= record[field] <= case["samples"]:
                    raise ValueError(f"invalid {field} observations")

            if record["mode"] == "Paged" and record["validation_pending_uploads"]:
                raise ValueError("blocking upload still pending")
        for field in TIMINGS:
            values = record[field]
            if (not isinstance(values, list) or len(values) != case["samples"]
                    or any(type(t) is not int or t < 0 for t in values)):
                raise ValueError(f"incomplete or invalid {field} samples")

        for *phases, step in zip(*(record[field] for field in TIMINGS), strict=True):
            if step <= 0 or sum(phases) > step:
                raise ValueError("page phases exceed the step time")
        if sum(record["step_ns"]) > record["elapsed_ns"]:
            raise ValueError("page steps exceed the elapsed time")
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

    symbol = ENTRIES[record["backend"]]
    explicit = set(ENTRIES.values())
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
            if any(lower <= a["start"] < upper for a in api):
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
