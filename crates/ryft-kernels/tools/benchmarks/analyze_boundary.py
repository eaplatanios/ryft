#!/usr/bin/env python3
"""Compare six matched pairs of resident paged attention runs without importing JAX or opening a GPU."""

import argparse
import json
import math

from pathlib import Path
from statistics import median


def timing(candidate):
    """Use the same upper median and nearest-rank p95 as KernelCandidateReport."""
    samples = sorted(candidate["samples_ns"])
    if len(samples) != 96 or any(type(t) is not int or t <= 0 for t in samples):
        raise ValueError("expected 96 positive durations in nanoseconds")
    values = samples[48], samples[91]
    if "median_ns" in candidate and values != (candidate["median_ns"], candidate["p95_ns"]):
        raise ValueError("reported quantiles disagree with samples")
    return values


def read(directory, index):
    """Match the Rust and provider processes by input and oracle digest, including the held-out row."""
    suffix = f"{index}{'fr'[index % 2]}"
    log = (directory / f"bs-{suffix}").read_text().replace("\0", "")
    if "test result: ok. 1 passed; 0 failed" not in log:
        raise ValueError("incomplete Rust qualification")
    rows = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("boundary {")]
    providers = [json.loads(line) for line in (directory / f"jax-{suffix}").read_text().splitlines()
                 if line.startswith("{")]
    expected = [(adapter, name) for adapter in ("Triton", "CuTile") for name in ("scores", "fused", "unrolled")]
    order = -1 if index % 2 else 1
    if [(r["backend"], r["workload"]) for r in rows] != expected[::order]:
        raise ValueError("missing, duplicated or reordered Rust cases")
    if [p["provider"] for p in providers] != ["xla", "cudnn"][::order]:
        raise ValueError("missing, duplicated or reordered provider cases")
    digests = {(r["seeds"], r["held_out"]) for r in rows + providers}
    settings = {(p["visible"], p["device"], p["jax"], p["jaxlib"]) for p in providers}
    if len(digests) != 1 or len(settings) != 1:
        raise ValueError("inconsistent inputs or device")
    results = {}
    preparations = {}
    references = []
    for row in rows:
        ordinary, explicit = row["candidates"]
        if (ordinary["name"] != "ordinary" or explicit["name"] != row["workload"]
                or row["winner"] not in ("ordinary", explicit["name"]) or row["prepare_ns"] <= 0
                or not row["cache_hit"] or row["held_out_hits"] != 2
                or row["persistent_hits"] != (1 if row["winner"] == "ordinary" else 2)
                or len(explicit["compiler_reports"]) != 1):
            raise ValueError("invalid qualification or cache report")
        name = f'{row["backend"]}/{row["workload"]}'
        references.append(timing(ordinary))
        results[name] = timing(explicit)
        preparations[name] = row["prepare_ns"]
    # The tuner measures ordinary XLA once per search. Give each process the same weight.
    results["ordinary"] = tuple(map(median, zip(*references)))
    for p in providers:
        results[p["provider"]] = None if "rejection" in p or p["errors"] != [0] * 4 else timing(p)
    identities = tuple(sorted((row["backend"], row["workload"], row["identity"]) for row in rows))
    return (digests.pop(), settings.pop(), identities), results, preparations


def compare(candidate, control):
    """Report paired improvements, including the worst observed process."""
    gains = [1 - x[0] / y[0] for x, y in zip(candidate, control, strict=True)]
    tail = [x[1] / y[1] - 1 for x, y in zip(candidate, control, strict=True)]
    saving = median(y[0] - x[0] for x, y in zip(candidate, control, strict=True))
    return dict(gains=gains, median_gain=median(gains), interval=[min(gains), max(gains)],
                p95_change=median(tail), saving_ns=saving)


def analyze(directory):
    """Compare each explicit caller with the fastest control that qualified in every process."""
    pairs = [read(directory, i) for i in range(6)]
    if len({pair[0] for pair in pairs}) != 1:
        raise ValueError("inputs or environment changed across process pairs")

    metrics = {name: [values[name] for _, values, _ in pairs] for name in pairs[0][1]}
    eligible = {name: dict(median_ns=median(x[0] for x in rows), p95_ns=median(x[1] for x in rows))
                for name, rows in metrics.items() if None not in rows}
    control = min((name for name in ("ordinary", "xla", "cudnn") if name in eligible),
                  key=lambda name: eligible[name]["median_ns"])

    for name in pairs[0][2]:
        cold = median(times[name] for _, _, times in pairs)
        result = eligible[name]
        result.update(compare(metrics[name], metrics[control]))

        # Charge the complete two-way search even when the control would also require compilation.
        saving = result["saving_ns"]
        result.update(prepare_ns=cold, break_even_calls=math.ceil(cold / saving) if saving > 0 else None)
        adapter, variant = name.split("/")
        if variant == "unrolled":
            result["against_bounded_loop"] = compare(metrics[name], metrics[f"{adapter}/fused"])

    return dict(control=control, rejected=sorted(set(metrics) - set(eligible)), results=eligible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
