#!/usr/bin/env python3
"""Compare independent tickets with the fastest static assignment in each complete run."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

STATIC = ("direct", "cyclic", "chunked", "bucketed")
CASES = [
    (count, workers, profile, fresh)
    for count, workers in ((257, 192), (1536, 192), (1536, 768))
    for profile in ("full", "skewed", "clustered")
    for fresh in (False, True)
]


def measurements(log, reverse):
    """Require both timing modes, every assignment, and the successful completion marker."""
    lines = log.splitlines()
    if len(lines) != len(CASES) + 2 or lines[-1] != "verified":
        raise ValueError("incomplete worker experiment")
    header = json.loads(lines[0])
    if not all(header.get(name) for name in ("device", "torch", "triton")):
        raise ValueError("missing device or version")
    results = {}
    for line in lines[1:-1]:
        row = json.loads(line)
        key = row["count"], row["workers"], row["profile"], row["fresh"]
        if key not in CASES or key in results or row["reverse"] is not reverse or type(row["fresh"]) is not bool:
            raise ValueError(f"unexpected case or order {key}")
        times = row["times_ns"]
        if set(times) != {*STATIC, "queue"}:
            raise ValueError(f"incomplete policy comparison {key}")
        for samples in times.values():
            if len(samples) != 40 or any(type(ns) is not int or ns <= 0 for ns in samples):
                raise ValueError(f"invalid timings {key}")
        results[key] = times
    return header, results


def compare(forward, reverse):
    """Select by median separately in each order. Report nearest-rank p95 for those same policies."""
    device, first = measurements(forward, False)
    other, second = measurements(reverse, True)
    if device != other:
        raise ValueError("device or software changed across orders")
    for key in CASES:
        pairs = []
        for times in (first[key], second[key]):
            best = min(STATIC, key=lambda policy: median(times[policy]))
            baseline, queue = times[best], times["queue"]
            gain = 1 - median(queue) / median(baseline)
            pairs.append((best, median(baseline), median(queue), sorted(baseline)[37], sorted(queue)[37], 100 * gain))
        yield (*key, *pairs[0], *pairs[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward", type=Path)
    parser.add_argument("reverse", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.forward.read_text(), args.reverse.read_text()))
    writer = csv.writer(sys.stdout)
    fields = ("best", "static_ns", "queue_ns", "static_p95_ns", "queue_p95_ns", "queue_gain_percent")
    columns = [f"{k}_{f}" for k in ("forward", "reverse") for f in fields]
    writer.writerow(["count", "workers", "profile", "fresh", *columns])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
