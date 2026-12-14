#!/usr/bin/env python3
"""Pairs the resident timeline test with the CUDA activities in its Nsight Systems SQLite export.

Use one process per log. The test validates five outputs before and after each group. The two sets of device
readbacks delimit the measured series independently of either clock's origin. Check the lowered launch order before
assigning activities. A compiler or schedule change that affects it requires revisiting this analysis.
"""

import argparse
import csv
import re
import sqlite3
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path

COUNTS = {"xla": 7, "parallel": 2, "sequential": 2, "fused": 1, "double": 1}
GRIDS = {"parallel": [16, 32], "sequential": [8, 32], "fused": [8]}
KERNELS = {"Triton": "ryft_kernel", "CuTile": "ryft_cutile_kernel", "Mosaic": "ryft_kernel_mosaic_gpu_kernel"}
RECORD = re.compile(r"timeline_ns (\w+) (\d+) \[(\d+), (\d+)\] (\d+) (\w+) \[([\d, ]+)\] (true|false)")


def cases(text: str) -> list[list[dict]]:
    """Validate all paired rounds, including warmups. Callback and wakeup can occur in either order."""
    if text.count("test result:") != 1 or not re.search(r"test result: ok\. [12] passed; 0 failed; 0 ignored;", text):
        raise ValueError("expected a single successful timeline test")
    records = []
    for line in text.splitlines():
        if not line.startswith("timeline_ns "):
            continue
        match = RECORD.fullmatch(line)
        if not match:
            raise ValueError(f"invalid observation {line}")
        backend, size, left, right, index, program, times, inline = match.groups()
        start, prepared, submitted, registered, callback, woke, ready, released = map(int, times.split(", "))
        if not start <= prepared <= submitted <= registered <= woke <= ready <= released or callback < submitted:
            raise ValueError("inconsistent host timestamps")
        records.append(dict(
            backend=backend, size=int(size), left=int(left), right=int(right), round=int(index), program=program,
            clone_ns=prepared - start, submit_ns=submitted - prepared, register_ns=registered - submitted,
            callback_ns=callback - submitted, wake_minus_callback_ns=woke - callback, wait_ns=woke - registered,
            ready_ns=ready - woke, release_ns=released - ready, total_ns=ready - start, inline=inline == "true",
        ))
    result = []
    seen = set()
    for key, group in groupby(records, lambda r: (r["backend"], r["size"], r["left"], r["right"])):
        rows = list(group)
        shapes = {(16, 19, 0), (16, 32, 21), (64, 67, 0), (64, 128, 69)}
        if key in seen or key[0] not in KERNELS or key[1:] not in shapes:
            raise ValueError(f"unexpected series {key}")
        seen.add(key)
        if len(rows) != 70 * len(COUNTS):
            raise ValueError(f"incomplete series for {key}")
        for start in range(0, len(rows), len(COUNTS)):
            group = rows[start:start + len(COUNTS)]
            if any(r["round"] != start // len(COUNTS) for r in group) or {r["program"] for r in group} != COUNTS.keys():
                raise ValueError(f"missing, duplicated or reordered invocation for {key}")
        result.append(rows)
    if not result or len(seen) != 4 * len({k[0] for k in seen}):
        raise ValueError("expected all four cases per enabled adapter")
    return result


def durations(intervals: list[tuple[int, int]]) -> int:
    """Sum the union of intervals in start order, counting nested waits once."""
    last = total = 0
    for start, end in intervals:
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def attach(db: sqlite3.Connection, series: list[list[dict]]) -> None:
    """Check CUDA launches for each series and append per-call trace measurements to the host records."""
    copies = list(db.execute("""
        SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 2 AND bytes = 8192 ORDER BY start
    """))
    if len(copies) != 10 * len(series):
        raise ValueError("unexpected number of validation readbacks")
    for case, rows in enumerate(series):
        lower, upper = copies[case * 10 + 4][1], copies[case * 10 + 5][0]
        kernels = list(db.execute("""
            SELECT k.start, k.end, k.gridX, s.value, r.start, r.end, r.globalTid
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING (correlationId)
            WHERE k.start BETWEEN ? AND ? ORDER BY k.start
        """, (lower, upper)))
        if len(kernels) != 70 * sum(COUNTS.values()) + COUNTS["xla"] or len({k[6] for k in kernels}) != 1:
            raise ValueError("unexpected CUDA launch count or caller threads")
        tid = kernels[0][6]
        allocations = list(db.execute("""
            SELECT r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
            WHERE r.start BETWEEN ? AND ? AND r.globalTid = ? AND s.value = 'cuMemAllocFromPoolAsync' ORDER BY r.start
        """, (lower, upper, tid)))
        waits = list(db.execute("""
            SELECT r.start, r.end FROM OSRT_API r JOIN StringIds s ON r.nameId = s.id
            WHERE r.start BETWEEN ? AND ? AND r.globalTid = ? AND s.value IN ('futex', 'pthread_cond_wait')
            ORDER BY r.start
        """, (lower, upper, tid)))
        offset = 0
        for row in rows:
            name = row["program"]
            group = kernels[offset:offset + COUNTS[name]]
            offset += len(group)
            if name in GRIDS:
                if [k[2] for k in group] != GRIDS[name] or any(k[3] != KERNELS[row["backend"]] for k in group):
                    raise ValueError(f"grid or kernel mismatch in {name}")
            elif name == "double" and group[0][3] != "loop_convert_fusion":
                raise ValueError("unexpected control kernel")
            elif name == "xla" and any(k[3] in KERNELS.values() for k in group):
                raise ValueError("unexpected custom kernel in ordinary program")
            first, last = group[0], group[-1]
            preceding = [(a, b) for a, b in allocations if lower <= a < first[4]]
            if not preceding:
                raise ValueError("missing output allocation")
            following = next(a for a, _ in allocations if a > last[4])
            active = durations([(k[0], k[1]) for k in group])
            row.update(
                launches=len(group), allocations=len(preceding), allocation_ns=durations(preceding),
                driver_ns=sum(k[5] - k[4] for k in group), launch_to_gpu_ns=first[0] - first[4],
                gpu_ns=active, gap_ns=last[1] - first[0] - active,
                blocked_ns=durations([(a, b) for a, b in waits if last[5] <= a <= b <= following]),
            )
            lower = last[5]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path, help="matching Nsight Systems SQLite export, with CUDA and OS runtime")
    args = parser.parse_args()
    series = cases(args.log.read_text())
    if args.trace:
        with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            attach(db, series)
    writer = csv.DictWriter(sys.stdout, fieldnames=series[0][0].keys())
    writer.writeheader()
    for rows in series:
        writer.writerows(rows[50:])


if __name__ == "__main__":
    main()
