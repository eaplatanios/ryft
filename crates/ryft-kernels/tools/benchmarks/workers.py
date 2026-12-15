#!/usr/bin/env python3
"""Verify both pairs of worker controls and compare the same policies independently in each process."""

import argparse
import csv
import json
import math

from pathlib import Path
from statistics import median

POLICIES = ["direct", "cyclic", "chunked", "bucketed", "tickets", "pair", "eight", "continuous"]
ORDERS = ["forward", "reverse", "reverse2", "forward2"]
SAMPLES = 40


def read_trials(path, reverse):
    """Validate exact segment counts, input replacement and rotations before aggregating the timings."""
    with path.open(newline="") as source:
        header, *rows = csv.reader(source)
    if (header != ["tasks", "workers", "mode", "round", "generation", "policy", "elapsed_ns"]
            or len(rows) != 4 * SAMPLES * len(POLICIES) or any(len(row) != len(header) for row in rows)):
        raise ValueError(f"incomplete worker control in {path}")
    workers = int(rows[0][1])
    if workers <= 0 or workers % 4:
        raise ValueError("invalid worker count")
    order = POLICIES[::-1] if reverse else POLICIES
    samples = iter(rows)
    trials = {}
    for tasks in (workers + 13, 16 * workers + 13):
        for mode in ("resident", "fresh"):
            values = {policy: [] for policy in order}
            for iteration in range(SAMPLES):
                start = iteration % len(order)
                for policy in order[start:] + order[:start]:
                    *case, elapsed = next(samples)
                    expected = [str(tasks), str(workers), mode, str(iteration), str(iteration % 2), policy]
                    if case != expected or int(elapsed) <= 0:
                        raise ValueError(f"invalid worker sample for {expected} in {path}")
                    values[policy].append(int(elapsed))
            trials[f"{tasks}/{mode}"] = {
                policy: dict(median_ns=median(times), p95_ns=sorted(times)[math.ceil(.95 * SAMPLES) - 1])
                for policy, times in values.items()
            }
    return trials


def compare(directory):
    """Compare tickets with the fastest static assignment and long windows with both drained and direct loads."""
    trials = {order: read_trials(directory / f"workers-{order}.csv", order.startswith("reverse")) for order in ORDERS}
    if any(trial.keys() != trials["forward"].keys() for trial in trials.values()):
        raise ValueError("worker counts changed across processes")
    results = {}
    for key in trials["forward"]:
        cases = {}
        for order, trial in trials.items():
            times = trial[key]
            durations = {policy: sample["median_ns"] for policy, sample in times.items()}
            best = min(POLICIES[:4], key=durations.get)
            cases[order] = dict(best_static=best, timings=times,
                                tickets_improved=durations["tickets"] <= .99 * durations[best],
                                continuous_improved=durations["continuous"] <= .99 * min(
                                    durations["direct"], durations["pair"], durations["eight"]))
        results[key] = dict(processes=cases,
                            tickets_improved=all(case["tickets_improved"] for case in cases.values()),
                            continuous_improved=all(case["continuous_improved"] for case in cases.values()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), indent=2, sort_keys=True))
