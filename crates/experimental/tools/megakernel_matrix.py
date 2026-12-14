#!/usr/bin/env python3
"""Summarize one successful matrix scaling test and its optional Nsight Systems trace.

Report the median and nearest-rank p95 over the same 32 synchronized calls per variant. Use the
unprofiled log for host latency. Only the profiled log can be paired with its device trace.
An explicit shared-memory rejection accounts for a finite schedule without contributing a timing row.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import median

from megakernel_replay import ENTRIES, write_csv

WARMUP = 4
SAMPLES = 32
FINITE = ("direct", "single", "drained", "partial")
LOOPS = ("loop_direct", "loop_unit", "loop_single", "loop_drained", "loop", "loop_pair_drained",
         "loop_pair", "loop_three")
COUNTS = ("tiles", "batches", "window", "stages", "depth", "instructions", "module_bytes", "shared_bytes",
          "artifact_bytes", "compile_ns", "reload_ns", "temporary_bytes")


def trials(text):
    """Read complete groups in invocation order, either the original controls or the full loop comparison."""
    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected a completed matrix test")
    records = [(line.startswith("matrix_limit "), json.loads(line.split(" ", 1)[1])) for line in text.splitlines()
               if line.startswith(("matrix_scale ", "matrix_limit "))]
    if not records:
        raise ValueError("missing matrix measurements")
    reverse = records[0][1].get("reverse")
    first = next((row for rejected, row in records if not rejected), {})
    compact = any(row.get("variant") in LOOPS for _, row in records)
    for rejected, row in records:
        if type(reverse) is not bool or row.get("reverse") is not reverse:
            raise ValueError("inconsistent execution direction")
        if not isinstance(row.get("variant"), str) or not row["variant"]:
            raise ValueError("missing matrix variant")
        for field in ("tiles", "batches", "required", "maximum") if rejected else COUNTS:
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"invalid {field}")
        if rejected:
            if (row["tiles"] < 32 or row["variant"] not in FINITE or "host_ns" in row
                    or not row["required"] > row["maximum"] > 0):
                raise ValueError("invalid matrix shared-memory rejection")
            continue
        duration = row.get("poll_ns")
        if duration is not None and (type(duration) is not int or duration < 0):
            raise ValueError("invalid polling budget")
        if ("poll_ns" in row) != ("poll_ns" in first) or duration != first.get("poll_ns"):
            raise ValueError("inconsistent polling budget")
        times = row.get("host_ns")
        if not isinstance(times, list) or len(times) != SAMPLES or any(type(t) is not int or t <= 0 for t in times):
            raise ValueError("invalid host samples")

    seen = set()
    groups = []
    for key, group in groupby(records, lambda r: (r[1]["tiles"], r[1]["batches"])):
        if key in seen or min(key) == 0:
            raise ValueError("invalid or repeated matrix shape")
        seen.add(key)
        rows = []
        limits = []
        for rejected, row in group:
            if rejected:
                if rows:
                    raise ValueError("matrix rejection after measurements")
                limits.append(row["variant"])
            else:
                rows.append(row)
        names = [row["variant"] for row in rows]
        required = list(FINITE)
        if key[0] > 4:
            required.append("window")
        if compact:
            if key[0] > 2:
                required.append("window_pair")
            required.extend(LOOPS)
        if reverse:
            required.reverse()
        if (len(set(limits + names)) != len(limits + names)
                or limits != [n for n in required if n in limits]
                or names != [n for n in required if n not in limits]):
            raise ValueError(f"incomplete or out-of-order variants for {key}")
        for row in rows:
            host = sorted(row.pop("host_ns"))
            row.update(host_median_ns=median(host), host_p95_ns=host[(95 * SAMPLES - 1) // 100])
        groups.append(rows)
    return groups


def attach(db, groups):
    """Validate all launches and undo the rotating start position of each timed round."""
    kernels = list(db.execute("""
        SELECT k.start, k.end, k.deviceId, k.gridX, k.gridY, k.gridZ, s.value, k.graphNodeId,
               k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName ORDER BY k.start
    """))
    # One initial validation, then warmup and sampling, then two validations with different inputs.
    rounds = WARMUP + SAMPLES
    if len(kernels) != (rounds + 3) * sum(map(len, groups)):
        raise ValueError("unexpected matrix launch count")
    if len({k[2] for k in kernels}) != 1 or any(k[0] >= k[1] for k in kernels) or any(
        a[1] > b[0] for a, b in zip(kernels, kernels[1:])
    ):
        raise ValueError("expected serialized calls on one device")
    offset = 0
    for rows in groups:
        n = len(rows)
        for i, row in enumerate(rows):
            issued = [kernels[offset + n * j + (i - first) % n]
                      for j, first in enumerate([0, *range(rounds), 0, 0])]
            expected = (row["batches"], 1, 1, ENTRIES["mosaic"][0])
            if any(k[3:7] != expected or k[7] for k in issued):
                raise ValueError("unexpected matrix kernel, grid or graph")
            if len({k[8:] for k in issued}) != 1 or issued[0][9] != row["shared_bytes"]:
                raise ValueError("inconsistent matrix launch resources")
            times = sorted(k[1] - k[0] for k in issued[1 + WARMUP:-2])
            row.update(device_median_ns=median(times), device_p95_ns=times[(95 * SAMPLES - 1) // 100],
                       registers=issued[0][8], device_shared_bytes=issued[0][9])
        offset += n * (rounds + 3)


def main():
    """Optionally save only the launch data needed to reproduce the device statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="save a reduced SQLite trace")
    args = parser.parse_args()
    groups = trials(args.log.read_text())
    if [(group[0]["tiles"], group[0]["batches"]) for group in groups] != [
        (tiles, 1024) for tiles in (2, 4, 8, 16, 24, 32)
    ]:
        parser.error("expected all six matrix sizes with 1024 products per launch")
    if args.trace:
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            db.execute("ATTACH DATABASE ? AS raw", (args.trace.resolve().as_uri() + "?mode=ro",))
            db.execute("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL AS
                SELECT start, end, deviceId, gridX, gridY, gridZ, shortName, graphNodeId,
                       registersPerThread, staticSharedMemory, dynamicSharedMemory FROM raw.CUPTI_ACTIVITY_KIND_KERNEL
            """)
            db.execute("""
                CREATE TABLE StringIds AS SELECT id, value FROM raw.StringIds
                WHERE id IN (SELECT shortName FROM CUPTI_ACTIVITY_KIND_KERNEL)
            """)
            attach(db, groups)
            if args.export:
                with args.export.open("xb") as output:
                    output.write(db.serialize())
    elif args.export:
        parser.error("--export requires --trace")
    write_csv(sys.stdout, [row for group in groups for row in group])


if __name__ == "__main__":
    main()
