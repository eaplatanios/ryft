"""Decode complete matrix scaling records and match the rotating schedule to CUDA launches."""

import json

from itertools import groupby
from statistics import median

from cuda import ENTRIES

WARMUP = 4
SAMPLES = 32
TILES = (2, 4, 8, 16, 24, 32)
FINITE = ("direct", "single", "drained", "partial")
COUNTS = ("tiles", "batches", "window", "stages", "requested_depth", "depth", "instructions", "module_bytes",
          "shared_bytes", "artifact_bytes", "compile_ns", "reload_ns", "temporary_bytes")


def schedules(tiles):
    """Map each variant to its window, stage count and requested depth in forward compilation order."""
    result = dict(direct=[tiles, 0, 0], single=[tiles, 1, 0], drained=[tiles, 2, 0], partial=[tiles, 2, 2])
    if tiles > 4:
        result["window"] = [4, 2, 2]
    if tiles > 2:
        result["window_pair"] = [2, 2, 2]
    result.update(loop_direct=[1, 0, 0], loop_unit=[1, 1, 0], loop_single=[2, 1, 0], loop_drained=[4, 2, 0],
                  loop=[4, 2, 2], loop_pair_drained=[2, 2, 0], loop_pair=[2, 2, 2], loop_three=[4, 3, 3])
    return result


def trials(text, reverse):
    """Require each shape and schedule exactly once. Rejections precede measurements for their shape."""
    records = [(line.startswith("matrix_limit "), json.loads(line.split(" ", 1)[1])) for line in text.splitlines()
               if line.startswith(("matrix_scale ", "matrix_limit "))]
    groups, limits = [], []
    for tiles, group in groupby(records, lambda r: r[1]["tiles"]):
        if len(groups) >= len(TILES) or tiles != TILES[len(groups)]:
            raise ValueError("unexpected matrix contraction length")
        expected = schedules(tiles)
        rejected, rows = [], []
        for limited, row in group:
            fields = ("tiles", "batches", "window", "stages", "requested_depth", "required", "maximum")
            for field in fields if limited else COUNTS:
                if type(row.get(field)) is not int or row[field] < 0:
                    raise ValueError(f"invalid {field}")
            name = row["variant"]
            schedule = [row["window"], row["stages"], row["requested_depth"]]
            if row["reverse"] is not reverse or row["batches"] != 1024 or expected.get(name) != schedule:
                raise ValueError("unexpected matrix order, batch size or schedule")
            if limited:
                if (rows or tiles != 32 or name not in FINITE or not row["required"] > row["maximum"] > 0
                        or set(row) != {*fields, "variant", "reverse"}):
                    raise ValueError("invalid matrix shared-memory rejection")
                rejected.append(name)
                limits.append(row)
            else:
                if row["poll_ns"] is not None or min(row["compile_ns"], row["reload_ns"]) <= 0:
                    raise ValueError("unexpected matrix polling or compilation time")
                times = row.pop("host_ns")
                if (not isinstance(times, list) or len(times) != SAMPLES
                        or any(type(t) is not int or t <= 0 for t in times)):
                    raise ValueError("invalid host samples")
                row.update(host_median_ns=median(times), host_p95_ns=sorted(times)[(95 * SAMPLES - 1) // 100])
                rows.append(row)
        names = list(reversed(expected)) if reverse else list(expected)
        if (rejected != [n for n in names if n in rejected]
                or [row["variant"] for row in rows] != [n for n in names if n not in rejected]):
            raise ValueError("incomplete or reordered matrix schedules")
        groups.append(rows)
    if len(groups) != len(TILES):
        raise ValueError("incomplete matrix shapes")
    return groups, limits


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
            expected = (row["batches"], 1, 1, ENTRIES["Mosaic"])
            if any(k[3:7] != expected or k[7] for k in issued):
                raise ValueError("unexpected matrix kernel, grid or graph")
            if len({k[8:] for k in issued}) != 1 or issued[0][9] != row["shared_bytes"]:
                raise ValueError("inconsistent matrix launch resources")
            times = sorted(k[1] - k[0] for k in issued[1 + WARMUP:-2])
            row.update(device_median_ns=median(times), device_p95_ns=times[(95 * SAMPLES - 1) // 100],
                       registers=issued[0][8], device_shared_bytes=issued[0][9])
        offset += n * (rounds + 3)


def extract(db, source):
    """Copy the launch fields used by attach into a replayable SQLite database."""
    db.execute("ATTACH DATABASE ? AS raw", (source.resolve().as_uri() + "?mode=ro",))
    db.execute("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL AS
        SELECT start, end, deviceId, gridX, gridY, gridZ, shortName, graphNodeId,
               registersPerThread, staticSharedMemory, dynamicSharedMemory FROM raw.CUPTI_ACTIVITY_KIND_KERNEL
    """)
    db.execute("""
        CREATE TABLE StringIds AS SELECT id, value FROM raw.StringIds
        WHERE id IN (SELECT shortName FROM CUPTI_ACTIVITY_KIND_KERNEL)
    """)
