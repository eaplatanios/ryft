#!/usr/bin/env python3
"""Analyze one completed paged attention and projection comparison.

Four sentinel readbacks bracket validation, resident calls and repeated validation. Each validation call
reads its output back, so the trace itself gives the launch sequence for each decomposition, including
ordinary XLA operations after the explicit attention kernels. Check both validation passes and all warmups
before assigning kernel times. Use a separate invocation for each process and keep profiled times separate.

The kernel span runs from the first launch's start to the last completion. Gaps exclude the union of
kernel intervals and may include device copies. Copy totals are per invocation, repeated on each resource
row for that invocation. Logical buffer sizes include the F32 projection partials only for the projected
variant. The attention pass count records how many output tiles repeat one group's attention calculation.
"""

import argparse
import json
import re
import sqlite3
import sys
import warnings
from contextlib import closing
from itertools import groupby, product
from pathlib import Path
from statistics import median

from megakernel_sweep import RESOURCES, Series, summary, write_csv
from megakernel_trace import KERNELS, durations

SHAPES = (
    "r1g1s2n3p16h17", "r3g2s4n1p64h127", "r1g6s2n2p16h2304", "r1g8s2n2p16h2304", "r4g8s4n4p32h2304",
)
PATTERNS = ("empty", "full", "skewed", "permuted", "rescale")
RECORD = re.compile(r"projection_(lengths|begin|order|marker|validate|end|ns) (\w+) (\w+) (\w+)(?: (.+))?")


def orders(size: int, reverse: bool) -> list[list[int]]:
    """Reconstruct the exact balanced order used by the Rust driver, including the odd-count reflection."""
    offsets = [-(i // 2) if i % 2 == 0 else (i + 1) // 2 for i in range(size)]
    cycle = []
    for first in range(size * (1 + size % 2)):
        row = [(first + offset) % size for offset in offsets]
        cycle.append(row[::-1] if (first >= size) != reverse else row)
    return cycle


def cases(text: str) -> list[Series]:
    """Validate the shape, candidate set, readback protocol and all measured paired rounds."""
    if text.count("test result:") != 1 or not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;", text):
        raise ValueError("expected one successful projection test")
    records = []
    for line in text.splitlines():
        if line.startswith("projection_") and not line.startswith(("projection_config ", "projection_series ")):
            match = RECORD.fullmatch(line)
            if not match:
                raise ValueError(f"invalid observation {line}")
            records.append(match.groups())

    result = []
    keys = []
    reverse = None
    for key, group in groupby(records, lambda record: record[1:4]):
        backend, shape, pattern = key
        if key in keys or backend not in KERNELS or shape not in SHAPES or pattern not in PATTERNS:
            raise ValueError(f"unexpected series {key}")
        keys.append(key)
        rows, groups, splits, slots, page, hidden = map(int, re.findall(r"\d+", shape))
        workers = rows * groups
        tiles = (hidden + 15) // 16
        grids = dict(xla=[], guarded=[workers * splits, workers * 4], bounded=[workers * splits, workers * 4],
                     fused=[workers], projected=[workers * tiles, rows * tiles])
        size = len(grids)
        items = list(group)
        expected = ["lengths", "begin", "order", "marker"] + ["validate"] * (2 * size) + ["end"] + ["ns"] * size
        if [item[0] for item in items] != expected or items[-size - 1][-1] is not None:
            raise ValueError(f"incomplete measurement boundaries for {key}")
        lengths = json.loads(items[0][-1])
        if len(lengths) != rows * splits or any(type(n) is not int or not 0 <= n <= slots * page for n in lengths):
            raise ValueError(f"invalid split lengths for {key}")
        rounds, warmups, labels = items[1][-1].split(" ", 2)
        rounds, warmups = int(rounds), int(warmups)
        names = list(grids)
        if json.loads(labels) != names:
            raise ValueError(f"incomplete candidate set for {key}")
        cycle = json.loads(items[2][-1])
        if reverse is None:
            reverse = cycle == orders(size, True)
        if (cycle != orders(size, reverse) or any(type(i) is not int for order in cycle for i in order)
                or warmups != 2 * len(cycle) or rounds != 40):
            raise ValueError(f"invalid balanced rounds for {key}")
        marker, counts = items[3][-1].split(" ", 1)
        if int(marker) != 4 * (257 + len(result)) or json.loads(counts) != list(map(len, grids.values())):
            raise ValueError(f"unexpected marker or launch counts for {key}")
        output = 2 * rows * hidden
        validation = [f"{phase} {name} {output}" for phase in ("before", "after") for name in grids]
        if [item[-1] for item in items[4:4 + 2 * size]] != validation:
            raise ValueError(f"unexpected output checks for {key}")
        samples = {}
        for name, item in zip(grids, items[-size:]):
            label, values = item[-1].split(" ", 1)
            times = json.loads(values)
            if label != name or len(times) != rounds or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError(f"incomplete samples for {key} {name}")
            samples[name] = times

        fields = dict(
            backend=backend, shape=shape, pattern=pattern, live_splits=sum(n > 0 for n in lengths),
            live_pages=sum((n + page - 1) // page for n in lengths), tokens=sum(lengths),
            weight_bytes=2 * hidden * groups * 512, table_bytes=4 * rows * splits * slots,
            lengths_bytes=4 * rows * splits, output_bytes=output,
        )
        calls = []
        for index in range(-warmups, rounds):
            for position, candidate in enumerate(cycle[index % len(cycle)]):
                name = names[candidate]
                elapsed = samples[name][index] if index >= 0 else None
                calls.append(dict(**fields, variant=name, round=index, position=position, host_ns=elapsed))
        result.append(Series(fields, int(marker), grids, calls))

    # A filter can select one shape or one pattern. Each enabled adapter must run every selected combination.
    axes = [[value for value in axis if any(k[i] == value for k in keys)]
            for i, axis in enumerate((KERNELS, SHAPES, PATTERNS))]
    if reverse:
        axes = [axis[::-1] for axis in axes]
    if (not keys or keys != list(product(*axes)) or len(axes[1]) not in (1, len(SHAPES))
            or len(axes[2]) not in (1, len(PATTERNS))
            or re.findall(r"^projection_series (\d+)$", text, re.MULTILINE) != [str(len(result))]):
        raise ValueError("incomplete projection comparison")
    return result


def attach(db: sqlite3.Connection, series: list[Series]) -> list[dict]:
    """Check validation launches against the expected explicit grids and join matched resident CUDA activities."""
    kinds = dict(db.execute("SELECT name, id FROM ENUM_CUDA_MEMCPY_OPER"))
    readback, device_copy = kinds["CUDA_MEMCPY_KIND_DTOH"], kinds["CUDA_MEMCPY_KIND_DTOD"]
    resources = []
    ordinary = set()
    conflicts = []
    previous = 0
    for case in series:
        key = case.key
        entry = KERNELS[key["backend"]]
        markers = list(db.execute("""
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = ? AND bytes = ? ORDER BY start
        """, (readback, case.marker_bytes)))
        if len(markers) != 4 or any(a < previous or b <= a for a, b in markers) or any(
            right[0] <= left[1] for left, right in zip(markers, markers[1:])
        ):
            raise ValueError(f"missing, repeated or reordered markers for {key}")
        previous = markers[-1][1]
        lower, upper = markers[0][1], markers[-1][0]
        kernels = list(db.execute("""
            SELECT k.start, k.end, k.deviceId, s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory, k.localMemoryPerThread
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > ? AND k.start < ? ORDER BY k.start
        """, (lower, upper)))
        if len({k[2] for k in kernels}) != 1 or any(
            not k[3] or any(type(n) is not int for n in k[4:]) or min(k[4:10]) <= 0 or min(k[10:]) < 0
            for k in kernels
        ):
            raise ValueError(f"missing kernel resources or inconsistent devices for {key}")
        transfers = list(db.execute("""
            SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE end > ? AND start < ? ORDER BY start
        """, (lower, upper)))
        copies = [(a, b, size) for a, b, kind, size in transfers if kind == device_copy]
        outputs = [(a, b) for a, b, kind, size in transfers if kind == readback and size == key["output_bytes"]]
        count = len(case.grids)
        if (len(outputs) != 2 * count or len(transfers) != len(outputs) + len(copies) + 2
                or any(size <= 0 for _, _, size in copies)):
            raise ValueError(f"unexpected transfers for {key}")

        # Each validation launch sequence ends at a synchronized output readback. Infer even the ordinary
        # projection's kernel and copy counts from those boundaries, independent of compiler fusion choices.
        signatures = {}
        times = {}
        position = copied = 0
        for phase in range(3):
            lower, upper = markers[phase][1], markers[phase + 1][0]
            calls = case.calls if phase == 1 else [dict(variant=name, round=-1) for name in case.grids]
            for index, call in enumerate(calls):
                name = call["variant"]
                first_kernel, first_copy = position, copied
                if phase == 0:
                    while position < len(kernels) and kernels[position][0] < outputs[index][0]:
                        position += 1
                    while copied < len(copies) and copies[copied][0] < outputs[index][0]:
                        copied += 1
                else:
                    launches, sizes = signatures[name]
                    position += len(launches)
                    copied += len(sizes)
                group, moves = kernels[first_kernel:position], copies[first_copy:copied]
                signature = [k[3:] for k in group], [size for _, _, size in moves]
                if signatures.setdefault(name, signature) != signature:
                    raise ValueError(f"launch sequence or copies changed for {key} {name}")
                if phase == 0:
                    grids = case.grids[name]
                    expected = [(entry, grid, 1, 1) for grid in grids]
                    if [k[3:7] for k in group if k[3] == entry] != expected:
                        raise ValueError(f"unexpected explicit kernel or grid for {key} {name}")
                    if name == "projected" and len(group) != len(grids):
                        raise ValueError(f"unexpected launch count for {key} {name}")
                    if name != "projected" and (not group or group[-1][3] == entry):
                        raise ValueError(f"missing ordinary projection for {key} {name}")
                    # Nsight can record a different adapter's symbol for an ordinary launch. Preserve the
                    # label and require a second adapter to corroborate every ordinary launch in order.
                    tail = [k for k in group if k[3] != entry]
                    layout = (key["shape"], key["pattern"], name, group[0][2], tuple(k[4:] for k in tail))
                    if any(k[3] in KERNELS.values() for k in tail):
                        conflicts.append((key, name, layout))
                    else:
                        ordinary.add(layout)

                intervals = [k[:2] for k in group]
                copy_intervals = [move[:2] for move in moves]
                if any(not lower <= a < b <= upper for a, b in intervals + copy_intervals):
                    raise ValueError(f"activity crossed a call boundary for {key} {name}")
                lower = max(b for _, b in intervals + copy_intervals)
                if phase != 1:
                    a, b = outputs[index + (count if phase == 2 else 0)]
                    if not lower <= a < b <= upper:
                        raise ValueError(f"misplaced output readback for {key} {name}")
                    lower = b
                if call["round"] >= 0:
                    active = durations(intervals)
                    span = max(b for _, b in intervals) - intervals[0][0]
                    call.update(launches=len(group), kernel_ns=active, gap_ns=span - active, span_ns=span,
                                d2d_copies=len(moves), d2d_bytes=sum(signature[1]), d2d_ns=durations(copy_intervals))
                    for launch, (a, b) in enumerate(intervals):
                        times.setdefault((name, launch), []).append(b - a)
        if position != len(kernels) or copied != len(copies):
            raise ValueError(f"unassigned device activity for {key}")
        for name, (launches, sizes) in signatures.items():
            for launch, signature in enumerate(launches):
                resources.append(dict(
                    **key, variant=name, launch=launch, **dict(zip(RESOURCES, signature)),
                    kernel_p50_ns=median(times[name, launch]), d2d_copies=len(sizes), d2d_bytes=sum(sizes),
                ))
    for key, name, layout in conflicts:
        if layout not in ordinary:
            raise ValueError(f"uncorroborated ordinary kernel sequence for {key} {name}")
        warnings.warn(f"foreign kernel name in {key} {name}. Launch resources match", stacklevel=2)
    return resources


def nanoseconds(value: str) -> int:
    """Convert Rust's exact decimal duration rendering without rounding through a floating point value."""
    match = re.fullmatch(r"(\d+)(?:\.(\d+))?(s|ms|µs|ns)", value)
    if not match:
        raise ValueError(f"invalid duration {value}")
    whole, fraction, unit = match.groups()
    digits = {"s": 9, "ms": 6, "µs": 3, "ns": 0}[unit]
    if len(fraction or "") > digits:
        raise ValueError(f"invalid duration {value}")
    return int(whole + (fraction or "").ljust(digits, "0"))


def report(text: str, series: list[Series]) -> list[dict]:
    """Add startup costs and logical buffer sizes to each paired summary."""
    startup = {}
    expected = {(case.key["backend"], case.key["shape"], name) for case in series for name in case.grids}
    current = None
    for line in text.splitlines():
        if line.startswith("projection_config "):
            _, backend, shape, name = line.split()
            current = (backend, shape, name)
            if current not in expected or current in startup:
                raise ValueError(f"unexpected compilation for {current}")
            startup[current] = dict(temporary_bytes=None)
        elif current and line.startswith(f"{name} compiled memory "):
            match = re.search(r"device_temporary_size_in_bytes: (\d+)", line)
            if match:
                startup[current]["temporary_bytes"] = int(match[1])
        elif current and line.startswith(f"{backend} {name} staged "):
            match = re.fullmatch(
                rf"{backend} {name} staged (\S+), lowered (\S+), compiled (\S+), "
                r"serialized and reloaded (\d+) bytes in (\S+)", line,
            )
            if not match:
                raise ValueError(f"invalid compilation timings for {current}")
            stage, lower, compile_time, size, reload = match.groups()
            startup[current].update(stage_ns=nanoseconds(stage), lower_ns=nanoseconds(lower),
                                    compile_ns=nanoseconds(compile_time), serialized_bytes=int(size),
                                    reload_ns=nanoseconds(reload))
            current = None

    results = summary(series)
    index = 0
    for case in series:
        rows, groups, _, _, _, hidden = map(int, re.findall(r"\d+", case.key["shape"]))
        for name in case.grids:
            row = results[index]
            index += 1
            key = (row["backend"], row["shape"], name)
            if "compile_ns" not in startup.get(key, {}):
                raise ValueError(f"missing compilation timings for {key}")
            row.update(partial_bytes=4 * rows * groups * hidden if name == "projected" else 0,
                       attention_passes=(hidden + 15) // 16 if name == "projected" else 1, **startup[key])
            if "launches" in row:
                measured = [c for c in case.calls if c["variant"] == name and c["round"] >= 0]
                row.update(d2d_copies=measured[0]["d2d_copies"], d2d_bytes=measured[0]["d2d_bytes"],
                           d2d_p50_ns=median(c["d2d_ns"] for c in measured))
    return results


def main() -> None:
    """Write one summary row per candidate, with optional per-call samples and per-launch resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path, help="matching Nsight Systems SQLite export with CUDA tracing")
    parser.add_argument("--resources", type=Path, help="write resources per launch and copy totals per invocation")
    parser.add_argument("--samples", type=Path, help="write calls in execution order, excluding warmups")
    args = parser.parse_args()
    if args.resources and not args.trace:
        parser.error("--resources requires --trace")
    text = args.log.read_text()
    series = cases(text)
    if args.trace:
        with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            resources = attach(db, series)
    results = report(text, series)
    if args.resources:
        with args.resources.open("w", newline="") as output:
            write_csv(output, resources)
    if args.samples:
        with args.samples.open("w", newline="") as output:
            write_csv(output, [call for case in series for call in case.calls if call["round"] >= 0])
    write_csv(sys.stdout, results)


if __name__ == "__main__":
    main()
