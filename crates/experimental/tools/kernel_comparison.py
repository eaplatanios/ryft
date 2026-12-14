#!/usr/bin/env python3
"""Run or validate matched kernel trials. Parsing results needs only the Python standard library."""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

CASES = ("product", "tail", "routed", "short", "skewed", "permuted", "empty")
VARIANTS = ("default", "alternate")
COUNT = 15
MARKER = 1324


def fixtures(path):
    """The digest binds each observation to every input, its shape, the numerical oracle and the workload."""
    records = json.loads(path.read_bytes())
    if [r["data"]["case"] for r in records] != list(CASES):
        raise ValueError("missing or reordered fixtures")
    for row in records:
        data = row["data"]
        payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
        if hashlib.sha256(payload).hexdigest() != row["id"]:
            raise ValueError("changed fixture bytes")
        for array in data["inputs"] + [data["expected"]]:
            size = {"BF16": 2, "F32": 4, "U32": 4}[array["dtype"]] * math.prod(array["shape"])
            if len(bytes.fromhex(array["hex"])) != size:
                raise ValueError("inconsistent array size")
    return records


def compare(expected, actual):
    """Require F32 bit equality and the same BF16 relative error as the Rust attention fixture."""
    reference = bytes.fromhex(expected["hex"])
    if len(actual) != len(reference):
        raise ValueError("output size mismatch")
    if expected["dtype"] == "F32":
        if actual != reference:
            raise ValueError("F32 result differs")
        return 0.0
    if expected["dtype"] != "BF16":
        raise ValueError("unknown output precision")

    def values(data):
        for (bits,) in struct.iter_unpack("<H", data):
            yield struct.unpack("<f", struct.pack("<I", bits << 16))[0]

    maximum = 0.0
    for value, target in zip(values(actual), values(reference), strict=True):
        error = abs(value - target)
        if not math.isfinite(error) or error > abs(target) / 128:
            raise ValueError(f"BF16 mismatch, expected {target}, got {value}")
        maximum = max(maximum, error)
    return maximum


def measure(backend, data, name, variant, profile):
    """Synchronize before reading the resident clock. Time uploads, execution and readback again end to end."""
    host = [backend.decode(a) for a in data["inputs"]]
    start = clock()
    inputs = backend.upload(host)
    call, report = backend.prepare(name, variant, inputs, data["expected"])
    first = backend.read(call(inputs))
    compare(data["expected"], first)
    report["first_ns"] = clock() - start

    def check(output):
        if output != first:
            raise ValueError("result changed during measurement")

    for _ in range(3):
        check(backend.read(call(inputs)))
    samples = []
    for i in range(COUNT):
        if profile:
            backend.marker(MARKER)
        start = clock()
        result = call(inputs)
        elapsed = clock() - start
        check(backend.read(result))
        start = clock()
        delivered = backend.read(call(backend.upload(host)))
        delivery = clock() - start
        check(delivered)
        samples.append([i, elapsed, delivery])
    for arg, expected in zip(inputs, data["inputs"], strict=True):
        if backend.read(arg) != bytes.fromhex(expected["hex"]):
            raise ValueError("input changed")
    return dict(report, output=first.hex(), samples=samples)


def trials(suite):
    for name in CASES:
        if suite == "ryft":
            yield name, "XLA", "ordinary"
        if suite == "triton" and name in ("product", "tail"):
            yield name, "torch.mm", "ordinary"
        implementations = {
            "pallas": ("Pallas",), "triton": ("Triton",), "ryft": ("Ryft-Mosaic", "Ryft-Triton", "Ryft-CuTile"),
        }
        for implementation in implementations[suite]:
            for variant in VARIANTS:
                yield name, implementation, variant


def run(suite, records, profile):
    if suite == "pallas":
        import kernel_pallas as backend
    else:
        import kernel_triton as backend
    print("comparison_environment", json.dumps(backend.environment()), flush=True)
    for name, implementation, variant in trials(suite):
        record = records[name]
        result = measure(backend, record["data"], name, variant, profile)
        row = dict(id=record["id"], case=name, implementation=implementation, variant=variant,
                   profile=profile, result=result)
        print("comparison", json.dumps(row), flush=True)
    print("comparison_end", suite, flush=True)


def parse(text, records, profile=False):
    """Never merge partial trials, mixed profiles, duplicated variants or measurements from other fixtures."""
    ends = [s for s in text.splitlines() if s.startswith("comparison_end ")]
    if len(ends) != 1:
        raise ValueError("missing or duplicate end record")
    suite = ends[0].split()[1]
    if suite == "ryft" and "test result: ok. 1 passed; 0 failed;" not in text:
        raise ValueError("unsuccessful Rust test")
    lines = [s for s in text.splitlines() if s.startswith(("comparison ", "comparison_end "))]
    if lines[-1] != ends[0]:
        raise ValueError("measurements after end record")
    rows = [json.loads(s.removeprefix("comparison ")) for s in lines[:-1]]
    expected = list(trials(suite))
    if suite == "ryft":
        order = {"XLA": 0, "Ryft-Mosaic": 0, "Ryft-Triton": 1, "Ryft-CuTile": 2}
        expected.sort(key=lambda trial: order[trial[1]])
    result = []
    seen = set()
    for row, (case, implementation, variant) in zip(rows, expected, strict=True):
        fixture = records[case]
        if (row["case"], row["implementation"], row["variant"]) != (case, implementation, variant):
            raise ValueError("unexpected trial order")
        if row["profile"] is not profile or row["id"] != fixture["id"]:
            raise ValueError("wrong measurement mode or inputs")
        metrics = row["result"]
        item = dict(case=case, implementation=implementation, variant=variant, id=row["id"])
        if "rejected" in metrics:
            if not metrics["rejected"] or len(metrics) != 1:
                raise ValueError("invalid rejection")
            result.append(dict(item, rejected=metrics["rejected"]))
            continue
        # The same signature serves different masks and page permutations. Do not count a subsequent
        # preparation as a cold compilation even when the frontend retraces it.
        signature = (implementation, variant, tuple(
            (a["dtype"], tuple(a["shape"])) for a in fixture["data"]["inputs"]))
        if signature in seen:
            metrics["reuse_ns"] = metrics["compile_ns"]
            metrics["compile_ns"] = None
        seen.add(signature)
        error = compare(fixture["data"]["expected"], bytes.fromhex(metrics["output"]))
        samples = metrics["samples"]
        if len(samples) != COUNT or any(i != j or min(h, d) <= 0 for j, (i, h, d) in enumerate(samples)):
            raise ValueError("missing, non-positive or reordered timing samples")
        for field in ("first_ns", "compile_ns", "artifact", "reload_ns", "workspace"):
            item[field] = metrics[field]
            if item[field] is not None and item[field] < 0:
                raise ValueError("negative measurement")
        reused = metrics.get("cache_hit") or "reuse_ns" in metrics
        if not item["first_ns"] or (reused and item["compile_ns"] is not None):
            raise ValueError("cache hit counted as cold compilation or invalid first result")
        result.append(dict(item, max_error=error, search_ns=median(s[1] for s in samples[:5]),
                           host_ns=median(s[1] for s in samples[5:]),
                           delivery_ns=median(s[2] for s in samples[5:]), cache_hit=metrics.get("cache_hit"),
                           reuse_ns=metrics.get("reuse_ns"), p95_ns=max(s[1] for s in samples[5:]),
                           output_bytes=len(bytes.fromhex(metrics["output"]))))
    return result


def attach(rows, profiled, db):
    """Measure kernel spans between trace-only markers and result copies. Multiple XLA kernels form one span."""
    dtoh = dict(db.execute("SELECT name,id FROM ENUM_CUDA_MEMCPY_OPER"))["CUDA_MEMCPY_KIND_DTOH"]
    copies = list(db.execute(
        "SELECT start,end,bytes,deviceId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=? ORDER BY start", (dtoh,)))
    kernels = list(db.execute("SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"))
    if len({event[-1] for event in kernels + copies}) != 1:
        raise ValueError("expected one device")
    markers = iter(i for i, copy in enumerate(copies) if copy[2] == MARKER)
    memory = allocations(db)
    event = next(memory, None)
    live = 0
    for row, trace in zip(rows, profiled, strict=True):
        for key in ("id", "implementation", "variant", "rejected", "max_error"):
            if row.get(key) != trace.get(key):
                raise ValueError("trace trial mismatch")
        if "rejected" in row:
            continue
        spans = []
        peak = 0
        for _ in range(COUNT):
            index = next(markers, None)
            if index is None or index + 1 == len(copies):
                raise ValueError("incomplete trace")
            begin, end = copies[index][1], copies[index + 1][0]
            events = [(a, b) for a, b, _ in kernels if begin <= a < b <= end]
            if not events or copies[index + 1][2] != row["output_bytes"]:
                raise ValueError("missing resident execution")
            while event and event[0] <= end:
                if event[0] >= begin:
                    peak = max(peak, live)
                live += event[1]
                if live < 0:
                    raise ValueError("device memory release without allocation")
                if event[0] >= begin:
                    peak = max(peak, live)
                event = next(memory, None)
            peak = max(peak, live)
            spans.append(max(b for _, b in events) - min(a for a, _ in events))
        row["device_ns"] = median(spans[5:])
        row["process_device_bytes"] = peak or None
    if next(markers, None) is not None:
        raise ValueError("extra trace markers")


def allocations(db):
    """Track process-wide live device allocations, including pooled memory retained from earlier trials."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='CUDA_GPU_MEMORY_USAGE_EVENTS'").fetchone():
        return
    for timestamp, size, action in db.execute("""
            SELECT u.start,u.bytes,o.name FROM CUDA_GPU_MEMORY_USAGE_EVENTS u
            JOIN ENUM_CUDA_MEM_KIND k ON k.id=u.memKind
            JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER o ON o.id=u.memoryOperationType
            WHERE k.name='CUDA_MEMOPR_MEMORY_KIND_DEVICE' ORDER BY u.start
    """):
        sign = {"CUDA_DEV_MEM_EVENT_OPR_ALLOCATION": 1, "CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION": -1}[action]
        yield timestamp, sign * size


def summarize(rows):
    """Choose on the first five resident samples and report both configurations on the held-out ten."""
    winners = {}
    for row in rows:
        if "rejected" in row:
            continue
        key = (row["implementation"], row["case"])
        if key not in winners or row["search_ns"] < winners[key]["search_ns"]:
            winners[key] = row
    for row in rows:
        row["selected"] = winners.get((row["implementation"], row["case"])) is row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--run", choices=("pallas", "triton", "autotune"))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--trace", type=Path, nargs=2, metavar=("PROFILE_LOG", "NSYS_SQLITE"))
    args = parser.parse_args()
    records = {r["data"]["case"]: r for r in fixtures(args.fixtures)}
    if args.run == "autotune":
        import kernel_triton
        kernel_triton.autotune(records)
        return
    if args.run:
        run(args.run, records, args.profile)
        return
    if not args.log:
        parser.error("--log or --run is required")
    rows = parse(args.log.read_text(), records)
    if args.trace:
        log, path = args.trace
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            attach(rows, parse(log.read_text(), records, True), db)
    summarize(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
