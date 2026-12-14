#!/usr/bin/env python3
"""Match Nsight Compute counters to one uncaptured measured call in megakernel_replay.py --kernels.

Use --options for a separate profiling process on the same executable and device. Pass its raw
--page raw --csv --print-units base report to --raw. The report must contain one result per kernel
including ordinary launches. Cache flushing applies before each kernel replay pass. Read and write
counts measure DRAM traffic during that launch. Keep latency measurements in an unprofiled process.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

from megakernel_replay import write_csv

# The raw metric names, units and descriptions form the exported measurement contract.
METRICS = {
    "profiler__replayer_passes": ("passes", "passes required for profiling this launch"),
    "dram__bytes_read.sum": ("bytes", "bytes read from device DRAM"),
    "dram__bytes_write.sum": ("bytes", "bytes written to device DRAM"),
    "l1tex__t_sector_hit_rate.pct": ("%", "L1/TEX sector hit rate"),
    "lts__t_sector_hit_rate.pct": ("%", "L2 sector hit rate"),
    "sm__warps_active.avg.pct_of_peak_sustained_active": ("%", "active warps relative to SM capacity"),
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": ("%", "active warp cycles waiting for L1/TEX"),
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct": ("%", "active warp cycles waiting for MIO"),
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct": ("%", "active warp cycles waiting at a barrier"),
}
DIMENSIONS = {f"launch__{kind}_dim_{axis}": kind + axis.upper() for kind in ("grid", "block") for axis in "xyz"}


def invocation(text):
    """Select the first measured invocation after validation and warmup in one uncaptured CUDA trace."""
    rows = list(csv.DictReader(text.splitlines()))
    selected = [i for i, row in enumerate(rows) if row["phase"] == "measured" and row["call"] == "0"]
    if not selected or selected != list(range(selected[0], selected[-1] + 1)):
        raise ValueError("missing or split measured call")
    if not any(r["phase"] == "warmup" for r in rows[:selected[0]]):
        raise ValueError("missing warmup")
    launches = rows[selected[0]:selected[-1] + 1]
    for row in launches:
        if any(row[name] not in ("", "0") for name in ("graph_node_id", "graph_id")):
            raise ValueError("expected uncaptured kernels")
        if not row["name"] or any(int(row[key]) <= 0 for key in DIMENSIONS.values()):
            raise ValueError("missing launch identity")
    return selected[0], launches


def options(skip, launches):
    """Request base units and one raw result per replayed launch, without changing application clocks."""
    metrics = ",".join([*DIMENSIONS, *METRICS])
    return (f"--launch-skip {skip} --launch-count {len(launches)} --kernel-name-base function "
            f"--replay-mode kernel --cache-control all --clock-control none --metrics {metrics} "
            "--page raw --csv --print-units base")


def value(metric, cell, unit):
    """Reject unsupported, missing or scaled metrics instead of counting them as zero."""
    try:
        result = float(cell.replace(",", ""))
    except (AttributeError, ValueError):
        raise ValueError(f"missing counter {metric}") from None
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid counter {metric}")
    category = METRICS[metric][0] if metric in METRICS else "dimension"
    if category == "%":
        if unit != "%" or result > 100:
            raise ValueError(f"expected percentage for {metric}")
        return result
    if category == "bytes" and unit not in ("byte", "bytes", "B"):
        raise ValueError(f"expected unscaled bytes for {metric}")
    if not result.is_integer() or (category != "bytes" and result == 0):
        raise ValueError(f"invalid count for {metric}")
    return int(result)


def counters(text, skip, launches):
    """Check launch identity, replay passes and units before publishing any counters."""
    if "ERR_NVGPUCTRPERM" in text:
        raise PermissionError("ERR_NVGPUCTRPERM, physical counters unavailable on this runner")
    if "==ERROR==" in text:
        raise ValueError("Nsight Compute reported an error")
    lines = [line for line in text.splitlines() if line and not line.startswith("==")]
    reader = csv.DictReader(lines)
    header = reader.fieldnames or []
    required = {"ID", "Kernel Name", *DIMENSIONS, *METRICS}
    if any(header.count(key) != 1 for key in required):
        raise ValueError("missing or duplicate counter columns")
    units = next(reader, {})
    rows = list(reader)
    if len(rows) != len(launches) or units.get("ID") or units.get("Kernel Name"):
        raise ValueError("unexpected number of profiled launches")
    result = []
    previous = -1
    for i, (row, expected) in enumerate(zip(rows, launches)):
        identifier = int(row["ID"])
        if identifier <= previous or row["Kernel Name"] != expected["name"]:
            raise ValueError("reordered, duplicate or mismatched launch")
        previous = identifier
        output = dict(launch=skip + i, id=identifier, name=expected["name"])
        for metric, field in DIMENSIONS.items():
            dimension = value(metric, row[metric], units[metric])
            if dimension != int(expected[field]):
                raise ValueError(f"mismatched launch {field}")
            output[field] = dimension
        output.update({metric: value(metric, row[metric], units[metric]) for metric in METRICS})
        result.append(output)
    return result


def main():
    """Print the profiler options, metric definitions or verified per-launch measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path, nargs="?", help="kernel CSV from megakernel_replay.py")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--options", action="store_true")
    action.add_argument("--definitions", action="store_true")
    action.add_argument("--raw", type=Path, help="Nsight Compute raw CSV in base units")
    args = parser.parse_args()
    if args.definitions:
        write_csv(sys.stdout, [dict(metric=k, unit=u, definition=d) for k, (u, d) in METRICS.items()])
        return
    if not args.kernels:
        parser.error("a kernel CSV is required for profiling")
    skip, launches = invocation(args.kernels.read_text())
    if args.options:
        print(options(skip, launches))
    else:
        try:
            write_csv(sys.stdout, counters(args.raw.read_text(), skip, launches))
        except PermissionError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
