#!/usr/bin/env python3
"""Validate a complete kernel benchmark directory offline and report paired timings or profiled device costs."""

import argparse
import hashlib
import json
import re
import sqlite3

from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

import workloads


def digest(path):
    """Hash binaries and raw traces without loading them into memory."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tree_digest(root):
    """Hash paths as well as content, in stable order across source exports."""
    files = {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def tool_digests():
    """Identify the runner, protocol and trusted offline decoders."""
    here = Path(__file__).resolve().parent
    names = ("run.py", "workloads.py", "analyze.py", "matrix.py", "pages.py", "cuda.py")
    return {name: digest(here / name) for name in names}


def write(path, value):
    """Write deterministic JSON for direct comparisons between the original and offline reports."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_trial(output, manifest, job):
    """Check the original process output, including the separate trace for a profiling trial."""
    def verified(suffix):
        path = output / (job["id"] + suffix)
        if digest(path) != manifest["files"][path.name]:
            raise ValueError(f"changed {path.name}")
        return path

    case = manifest["plan"]["cases"][job["workload"]]
    args = (job, case, manifest["device"]["capability"], verified(".log").read_text())
    if not manifest["selection"]["profile"]:
        return workloads.validate(*args)
    uri = verified(".sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        return workloads.validate(*args, db, manifest["device"]["uuid"])


def provenance(manifest):
    """Check collection settings before deriving any filenames from the manifest."""
    info = manifest["device"]
    if info["features"] != workloads.features(manifest["selection"]["workloads"]):
        raise ValueError("unexpected Cargo features for selected workloads")
    if (manifest["schema"] != 2 or not re.fullmatch(r"\d+\.\d+", info["capability"])
            or not all(info[k] for k in ("uuid", "name", "driver", "compiler", "cargo"))):
        raise ValueError("unknown schema or incomplete machine details")

    inputs = manifest["inputs"]
    hashes = [inputs[key] for key in ("shared", "fixtures", "attention", "lock", "resolved_lock")]
    for group in (inputs["sources"], manifest["binaries"]):
        if set(group) != {"A", "B"}:
            raise ValueError("missing build provenance")
        hashes.extend(group.values())
    hashes.extend(manifest["tools"].values())
    if not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes) or not inputs["baseline"]:
        raise ValueError("invalid build digest or baseline")
    if manifest["tools"].keys() != tool_digests().keys():
        raise ValueError("missing or unexpected benchmark tools")

    plan = workloads.protocol(**manifest["selection"])
    if plan != manifest["plan"]:
        raise ValueError("unexpected case manifest or trial order")
    return plan


def compare(key, trials):
    """Compare process pairs, preserving individual ratios and both directions of the baseline control."""
    workload, adapter, tiles, variant = key
    identity = dict(workload=workload, adapter=adapter, tiles=tiles, variant=variant)
    if any(row["status"] == "unsupported" for row in trials):
        return dict(**identity, status="unsupported")

    metric = "host_median_ns" if workload in workloads.MOSAIC_ONLY else "elapsed_ns"
    values = [row["metrics"][metric] for row in trials]
    ratios, controls = [], []
    for (pair, _), left, right in zip(workloads.PAIRS, values[::2], values[1::2], strict=True):
        if pair == "AA":
            controls.append(left / right)
        else:
            ratios.append(left / right if pair == "AB" else right / left)

    return dict(**identity, status="passed", metric=metric, baseline_over_working=ratios, median_ratio=median(ratios),
                baseline_over_baseline=controls, control_spread=max(max(c, 1 / c) for c in controls))


def evaluate(output, manifest):
    """Validate every measurement and reference across policies, directions and builds before comparing."""
    plan = provenance(manifest)
    profile = manifest["selection"]["profile"]
    suffixes = (".log", ".sqlite") if profile else (".log",)
    expected = {job["id"] + suffix for job in plan["jobs"] for suffix in suffixes}
    actual = {p.name for p in output.iterdir()
              if p.suffix in (".log", ".sqlite", ".partial") or p.name == "failed.json"}
    if set(manifest["files"]) != expected or actual != expected:
        raise ValueError("incomplete or unexpected result files")

    trials = {}
    groups = defaultdict(list)
    samples, schedules, eligibility = {}, {}, {}

    for job in plan["jobs"]:
        name = job["workload"]
        rows = read_trial(output, manifest, job)
        trials[job["id"]] = rows
        for row in rows:
            key = (name, row["adapter"], row["tiles"], row["variant"])
            groups[key].append(row)
            if eligibility.setdefault((job["build"], key), row["status"]) != row["status"]:
                raise ValueError(f"inconsistent shared-memory rejection for {key}")
            if row["status"] == "unsupported":
                continue

            # Page and transfer policies share one trace. Matrix shapes and product counts have separate inputs.
            sample = (name, row["metrics"]["products"]) if name == "tensor_memory" else row["tiles"]
            fingerprint = row["samples_sha256"]
            if samples.setdefault(sample, fingerprint) != fingerprint:
                raise ValueError(f"changed inputs or reference outputs for {key}")
            if name == "matrix":
                schedule = tuple(row["metrics"][k] for k in ("window", "stages"))
                if schedules.setdefault(key, schedule) != schedule:
                    raise ValueError(f"changed schedule for {key}")
    comparisons = [] if profile else [compare(key, rows) for key, rows in groups.items()]
    return dict(profile=profile, trials=trials, comparisons=comparisons)


def replay(output):
    """Load only the saved measurements. Never run code from the result directory."""
    path = output / "run.json"
    if digest(path) != (output / "run.sha256").read_text().strip():
        raise ValueError("changed run manifest")
    manifest = json.loads(path.read_text())
    report = evaluate(output, manifest)

    # A newer checkout can replay an older run only if it still reconstructs the same results.
    if manifest["tools"] != tool_digests() and report != json.loads((output / "report.json").read_text()):
        raise ValueError("benchmark tools changed and the reconstructed report differs")
    return report


def show(report):
    """Display unprofiled ratios separately from the device measurements."""
    if report["profile"]:
        print(f"Validated {len(report['trials'])} profiles. See the report for device timings.")
        return
    print("workload      adapter   tiles variant                A/B  A/A spread")
    for row in report["comparisons"]:
        label = f"{row['workload']:<13} {row['adapter']:<9} {row['tiles'] or '-':>4}  {row['variant']:<19}"
        if row["status"] == "passed":
            print(f"{label} {row['median_ratio']:6.3f}x {row['control_spread']:8.3f}x")
        else:
            print(f"{label} unsupported")


def main():
    """Reconstruct the report from the original logs and optionally save it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="write a new report to this path")
    args = parser.parse_args()
    report = replay(args.directory)
    if args.output:
        with args.output.open("x") as destination:
            json.dump(report, destination, indent=2, sort_keys=True, allow_nan=False)
            destination.write("\n")
    show(report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as error:
        raise SystemExit(str(error)) from error
