"""Validate one CUDA benchmark run and regenerate its reports without a GPU."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median, stdev


# Preserve the report order. Values give the case order in unshuffled Rust schedules.
CASES = {"disjoint": 0, "exact": 1, "quarter": 4, "shifted": 2, "reverse": 3}
PHASES = {
    "sync": ("first", "sync"),
    "fixed": ("first", "replay", "mixed", "held"),
    "rotating": ("mixed",),
    "crossover": ("mixed", "replay"),
}
METRICS = ("host", "event", "total")
BURSTS = (1, 4, 16, 64)


def write(path, records):
    """Preserve the full precision of individual measurements for follow-up comparisons."""
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def expected(workload):
    """Return the number of rounds per slot for every required measurement in a generation."""
    groups = {}
    if workload in ("sync", "fixed"):
        groups["first", "shifted", "direct", 1] = 1

    for case in CASES:
        shifted = case in ("shifted", "reverse")
        if workload == "sync":
            for burst in BURSTS if shifted else (1, 64):
                groups["sync", case, "direct", burst] = 16
        else:
            for mode in ("direct", "replay"):
                groups["mixed", case, mode, 64] = 16 if workload == "crossover" else 12
            if shifted and workload == "fixed":
                for burst in BURSTS:
                    groups["replay", case, "replay", burst] = 16
                    groups["held", case, "direct", burst] = 16

    if workload == "crossover":
        for case in ("shifted", "reverse"):
            groups["replay", case, "replay", 64] = 20
    return groups


def validate_generation(rows, workload, run, generation, pair, offset):
    """Check order, bindings and coverage before reducing warm batches to one median per cell."""
    crossover = workload == "crossover"
    groups = defaultdict(dict)
    order = defaultdict(list)
    previous = ()

    for row in rows:
        assert row["workload"] == workload and int(row["run"]) == run
        assert row["pair"] == pair and int(row["offset"]) == offset
        key = row["phase"], row["case"], row["mode"], int(row["burst"])
        phase, case, mode, burst = key
        slot, host, batch = (int(row[name]) for name in ("slot", "host_slot", "round"))

        # Shuffled rounds can permute their cells. All other phases exhaust each slot's rounds in order.
        shuffled = phase == "mixed" or crossover
        index = PHASES[workload].index(phase)
        position = (index, batch) if shuffled else (index, CASES[case], burst, slot, batch)
        assert position >= previous
        previous = position

        swap = (batch // 2 + batch // 4 + generation + run) % 2 if crossover and mode == "replay" else 0
        assert slot in (0, 1) and host == slot ^ swap
        versions = "AB" if generation >= 8 and mode == "direct" else pair
        assert row["version"] == versions[host]

        times = [float(row[metric + "_us"]) for metric in METRICS]
        assert all(math.isfinite(value) and value > 0 for value in times)
        assert (slot, batch) not in groups[key]
        groups[key][slot, batch] = host, times
        if shuffled:
            order[phase, batch].append((key, slot ^ (batch % 2)))

    # Undo the slot reversal. Each quartet in the crossover must also repeat the same pair of shuffles.
    period = 4 if crossover else 2
    for (phase, batch), sequence in order.items():
        assert sequence == order.get((phase, batch - batch % period))

    required = expected(workload)
    assert groups.keys() == required.keys()
    for key, rounds in required.items():
        phase, case, mode, burst = key
        group = groups[key]
        assert group.keys() == {(slot, batch) for slot in (0, 1) for batch in range(rounds)}

        # Direct calls keep the mixed workload representative in the control and crossover generations.
        if mode == "direct" and (crossover or generation >= 8):
            continue
        keep = range(0 if phase == "first" else 4, rounds)

        if crossover:
            layout = "grouped" if run % 4 < 2 else "interleaved"
            result = dict(run=run, layout=layout, generation=generation, pair=pair, offset=offset,
                          phase=phase, case=case)

            # In same-build controls the two letters identify slots instead of builds.
            labels = pair if generation < 8 else "AB"
            for index, metric in enumerate(METRICS):
                for owner in "AB":
                    slot = labels.index(owner)
                    for host in "AB":
                        values = [group[slot, i][1][index] for i in keep if labels[group[slot, i][0]] == host]
                        assert len(values) == len(keep) // 2
                        result[metric + owner + host] = median(values)
        else:
            result = dict(workload=workload, phase=phase, case=case, mode=mode, burst=burst, run=run,
                          generation=generation, pair=pair, offset=offset, batches=len(keep))
            for index, metric in enumerate(METRICS):
                for slot in (0, 1):
                    result[metric + str(slot)] = median(group[slot, i][1][index] for i in keep)
        yield result


def validate_run(directory, workload, run, cubins):
    """Verify a fresh process's image, numerical checks, capture identities and timing matrix."""
    name = directory / f"{workload}-{run}"
    log = iter(name.with_suffix(".log").read_text().splitlines())
    image = re.fullmatch(r"compiled complement blocks=1024 bytes=\d+ sha256=([0-9a-f]{64}) "
                         r"compile_ms=[0-9.]+ manifest_roundtrip=ok", next(log))
    assert image
    cubins.add(image[1])
    assert re.fullmatch(f"workload={workload} run={run} " + r"pool_threshold=\d+ pointer=[1-9]\d*", next(log))

    buffers = 8 if workload in ("rotating", "crossover") else 1
    checks = {"sync": 10, "fixed": 22, "rotating": 20, "crossover": 30}[workload]
    pairs = ("AB", "BA", "BA", "AB", "BA", "AB", "AB", "BA", "AA", "BB")

    with name.with_suffix(".csv").open() as file:
        generations = groupby(csv.DictReader(file), key=lambda row: int(row["generation"]))
        for generation in range(8 if workload == "sync" else 10):
            number, rows = next(generations)
            assert number == generation
            pair = pairs[generation ^ (run % 2)]
            offset = ((generation // 4 + run // 2) % 2) * 262144

            if workload == "crossover":
                handles, addresses = set(), set()
                for slot in (0, 1):
                    for index in range(16, 32):
                        prefix = f"SCRATCH {generation} {slot} {index} "
                        match = re.fullmatch(prefix + r"(0x[0-9a-f]+) (\d+)", next(log))
                        assert match
                        handles.add(int(match[1], 16))
                        addresses.add(int(match[2]))
                assert len(handles) == len(addresses) == 32 and 0 not in (handles | addresses)

            assert next(log) == (f"PASS generation={generation} pair={pair} offset={offset} "
                                 f"buffers={buffers} checks={checks} guards pool cleanup")
            yield from validate_generation(rows, workload, run, generation, pair, offset)
        assert next(generations, None) is None and next(log, None) is None


def compare(rows):
    """Compute a ratio of equally weighted means of batch medians, accounting for capture order."""
    result = {"pairs": len(rows)}
    for metric in METRICS:
        before, after = [mean(r[metric + str(r["pair"].index(version))] for r in rows) for version in "AB"]
        result[f"{metric}_before_us"] = round(before, 6)
        result[f"{metric}_after_us"] = round(after, 6)
        result[f"{metric}_delta_pct"] = 100 * (after / before - 1)
    return result


def ordinary_reports(directory, rows, runs):
    """Separate first use, paired steady-state measurements and same-build controls."""
    write(directory / "pairs.csv", rows)
    groups = defaultdict(list)
    columns = ("workload", "phase", "case", "mode", "burst")
    for row in rows:
        groups[tuple(row[c] for c in columns)].append(row)

    results, controls, breakdown, setup = [], [], [], []
    for key, group in groups.items():
        label = dict(zip(columns, key))
        pairs = [r for r in group if r["pair"] in ("AB", "BA")]
        assert len(pairs) == 8 * runs
        if label["phase"] == "first":
            # The very first invocation in a process and the next arm can see different CUDA startup costs.
            for generation, position in (("initial", 0), ("initial", 1), ("later", 0), ("later", 1)):
                for version in "AB":
                    samples = [r for r in pairs if (r["generation"] == 0) == (generation == "initial")
                               and r["pair"][position] == version]
                    values = {m: round(median(r[m + str(position)] for r in samples), 4) for m in METRICS}
                    setup.append(dict(workload=key[0], generation=generation, position=position, version=version,
                                      n=len(samples), **values))
            continue

        # Each process balances capture order and offset. Summarize its relative change before rounding so a slow
        # process has no extra weight in the median. Keep every pair in the pooled comparison.
        per_run = [compare([r for r in pairs if r["run"] == run]) for run in range(runs)]
        stats = compare(pairs)
        for metric in METRICS:
            changes = [sample[f"{metric}_delta_pct"] for sample in per_run]
            stats[f"{metric}_run_median_pct"] = median(changes)
            stats[f"{metric}_run_min_pct"] = min(changes)
            stats[f"{metric}_run_max_pct"] = max(changes)
        results.append({**label, **stats})

        for run, sample in enumerate(per_run):
            breakdown.append({**label, "axis": "run", "value": run, **sample})
        for axis in ("pair", "offset"):
            for value in sorted({r[axis] for r in pairs}):
                subset = [r for r in pairs if r[axis] == value]
                breakdown.append({**label, "axis": axis, "value": value, **compare(subset)})

        if label["mode"] == "replay":
            for family in ("same", "different"):
                sample = [r for r in group if (r["pair"][0] == r["pair"][1]) == (family == "same")]
                assert len(sample) == runs * (2 if family == "same" else 8)
                gaps = [100 * abs(r["event1"] - r["event0"]) / mean([r["event0"], r["event1"]]) for r in sample]
                controls.append(dict(**label, family=family, pairs=len(gaps), median_abs_pct=round(median(gaps), 4),
                                     max_abs_pct=round(max(gaps), 4), at_least_5_pct=sum(g >= 5 for g in gaps)))

    for row in results + breakdown:
        for name, value in row.items():
            if name.endswith("_pct"):
                row[name] = round(value, 4)

    write(directory / "summary.csv", results)
    write(directory / "breakdown.csv", breakdown)
    write(directory / "controls.csv", controls)
    write(directory / "first_use.csv", setup)
    return results


def contrasts(rows, metric):
    """Read each cell as (executable owner, submitting host) and average each generation equally."""
    aa, ab, ba, bb = [mean(r[metric + cell] for r in rows) for cell in ("AA", "AB", "BA", "BB")]
    before, after = (aa + ba) / 2, (ab + bb) / 2
    return dict(before_us=before, after_us=after, host_pct=100 * (after / before - 1),
                capture_pct=100 * ((ba + bb) / (aa + ab) - 1),
                original_pct=100 * (bb / aa - 1), exchanged_pct=100 * (ab / ba - 1))


def crossover_summary(rows, runs):
    """Use fresh processes as replicates. Keep same-build controls out of the A/B estimate."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"], row["case"]].append(row)

    for (phase, case), group in groups.items():
        pairs = [r for r in group if r["pair"] in ("AB", "BA")]
        controls = [r for r in group if r["pair"] in ("AA", "BB")]
        assert len(pairs) == 8 * runs and len(controls) == 2 * runs
        for metric in METRICS:
            overall = contrasts(pairs, metric)
            changes = [contrasts([r for r in pairs if r["run"] == run], metric)["host_pct"] for run in range(runs)]

            # The standard four- and eight-process runs use two-sided 95% Student t intervals.
            error = stdev(changes) / math.sqrt(runs)
            margin = {4: 3.18245, 8: 2.36462}[runs] * error
            result = dict(phase=phase, case=case, metric=metric, processes=runs, **overall,
                          mean_host_pct=mean(changes), standard_error_pct=error,
                          low_pct=mean(changes) - margin,
                          high_pct=mean(changes) + margin)

            for name, sample in (("paired", pairs), ("control", controls)):
                gaps = [contrasts([r], metric) for r in sample]
                result[name + "_median_abs_host_pct"] = median(abs(x["host_pct"]) for x in gaps)
                result[name + "_median_abs_capture_pct"] = median(abs(x["capture_pct"]) for x in gaps)
                result[name + "_same_winner"] = sum(x["original_pct"] * x["exchanged_pct"] < 0 for x in gaps)
            result["median_host_pct"] = median(changes)
            yield result


def report(directory):
    """Check every declared workload before writing any summary files."""
    if not __debug__:
        raise ValueError("validation requires Python assertions")
    metadata = json.loads((directory / "run.json").read_text())
    runs, workloads = metadata["runs"], set(metadata["workloads"])
    ordinary = {"fixed", "sync", "rotating"}
    if runs not in (4, 8) or workloads not in (ordinary, ordinary | {"crossover"}):
        raise ValueError("expected four or eight runs of each workload")

    required = {f"{name}-{index}" for name in workloads for index in range(runs)}
    for suffix in ("csv", "log"):
        found = {path.stem for path in directory.glob(f"*-*.{suffix}")}
        if found != required:
            raise ValueError(f"unexpected or missing {suffix} files for {sorted(found ^ required)}")

    pairs, crossed, cubins = [], [], set()
    for workload in ("sync", "fixed", "rotating", "crossover"):
        if workload not in workloads:
            continue
        for run in range(runs):
            try:
                rows = crossed if workload == "crossover" else pairs
                rows.extend(validate_run(directory, workload, run, cubins))
            except (AssertionError, KeyError, RuntimeError, ValueError, TypeError) as error:
                raise ValueError(f"incomplete or inconsistent samples in `{workload}-{run}`") from error

    if len(cubins) != 1:
        raise ValueError("compiled images differ across processes")
    print(f"Validated {runs * len(workloads)} processes with cubin {cubins.pop()}")

    results = ordinary_reports(directory, pairs, runs)
    print("Mixed batches of 64 launches, in microseconds per invocation")
    for row in results:
        if row["phase"] == "mixed" and row["case"] in ("shifted", "reverse"):
            print(f"{row['workload']:8} {row['case']:8} {row['mode']:6}  "
                  f"CPU {row['host_before_us']:.3f} -> {row['host_after_us']:.3f}  "
                  f"GPU {row['event_before_us']:.3f} -> {row['event_after_us']:.3f} "
                  f"({row['event_delta_pct']:+.3f}% pooled)  run median {row['event_run_median_pct']:+.3f}%  "
                  f"range {row['event_run_min_pct']:+.3f}% to {row['event_run_max_pct']:+.3f}%")

    if crossed:
        summary = list(crossover_summary(crossed, runs))
        write(directory / "crossed.csv", crossed)
        write(directory / "crossover.csv", summary)
        print("Same-graph event time by submitting host, with 95% intervals across processes")
        for row in summary:
            if row["metric"] == "event":
                print(f"{row['phase']:6} {row['case']:8} mean {row['mean_host_pct']:+.4f}% "
                      f"[{row['low_pct']:+.4f}%, {row['high_pct']:+.4f}%]  "
                      f"run median {row['median_host_pct']:+.4f}%  "
                      f"same faster capture {row['paired_same_winner']}/{runs * 8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        report(parser.parse_args().directory)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
