#!/usr/bin/env python3
"""Compare two complete process orders and optionally verify the separate Nsight traces offline."""

import argparse
import json
import math
import re
import sqlite3

from pathlib import Path
from statistics import median

from inspect_trace import profile

CASES = {"xla": ["xla", "xla_split"], "native": ["whole", "serial", "overlap"]}


def validate(trial, backend, reverse, profiled):
    """Require complete reference checks, a balanced ordering and both physical participants."""
    if (trial["backend"] != backend or trial["reverse"] is not reverse or trial["profile"] is not profiled
            or trial["validated"] is not True):
        raise ValueError("unexpected process or failed validation")
    if len(trial["devices"]) != 2 or len(set(trial["devices"])) != 2:
        raise ValueError("expected two distinct GPUs")
    if trial["size"] != 4096 or trial["warmup"] != 6 or trial["samples"] != (6 if profiled else 36):
        raise ValueError("unexpected shape, warmup or sample count")

    operands, references = trial["input_sha256"], trial["oracle_sha256"]
    if (len(operands) != 4 or len(set(operands)) != 4 or [len(row) for row in references] != [2, 2]
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in operands + references[0] + references[1])):
        raise ValueError("missing or invalid operands or references")

    order = CASES[backend][::-1] if reverse else CASES[backend]
    rotations = [order[i:] + order[:i] for i in range(len(order))]
    if trial["order"] != rotations * (trial["samples"] // len(order)):
        raise ValueError("incorrect trial order")
    if set(trial["elapsed_ns"]) != set(order):
        raise ValueError("missing or unexpected variant")

    for times in trial["elapsed_ns"].values():
        if len(times) != trial["samples"] or any(type(t) is not int or t <= 0 for t in times):
            raise ValueError("missing or invalid host samples")
    if backend == "native" and trial["details"]["resident_bytes_per_rank"] != trial["size"] ** 2 * 18:
        raise ValueError("unexpected native resident storage")
    return {k: trial[k] for k in ("size", "input_sha256", "oracle_sha256", "numpy", "devices", "xla_flags")}


def add_provider(directory, summary):
    """Compare two validated Rust process orders with the controls, keeping initialization separate."""
    result = json.loads((directory / "provider.json").read_text())
    if result["settings"] != summary["settings"] or not re.fullmatch("[0-9a-f]{64}", result["binary_sha256"]):
        raise ValueError("mismatched provider inputs, devices or missing executable identity")
    elements = summary["settings"]["size"] ** 2
    if result["resident_bytes_per_rank"] != 16 * elements:
        raise ValueError("unexpected provider resident storage")
    summary["provider"] = {k: result[k] for k in ("binary_sha256", "resident_bytes_per_rank")}
    if "tuned" in result:
        if type(result["tuned"]) is not bool or "peer" not in result or (result["tuned"] and "local" not in result):
            raise ValueError("invalid cuTile tuning request")
        summary["provider"]["tuned"] = result["tuned"]
    elif "local" in result:
        raise ValueError("missing cuTile tuning request")
    add_trials(summary, result["trials"], "provider", ["ryft_serial", "ryft_overlap"])
    if "peer" in result:
        peer = result["peer"]
        if peer["resident_bytes_per_rank"] != result["resident_bytes_per_rank"] + 4:
            raise ValueError("unexpected peer resident storage")
        summary["peer"] = dict(resident_bytes_per_rank=peer["resident_bytes_per_rank"])
        add_trials(summary, peer["trials"], "peer", ["ryft_peer"])
    if "staged" in result:
        if "peer" not in result:
            raise ValueError("staged reads require a direct comparison")
        staged = result["staged"]
        # The copy retains one BF16 per element and one 32-bit publication flag per chunk.
        chunk_elements = 16384
        staging_bytes = 2 * elements + 4 * (elements // chunk_elements)
        if staged["resident_bytes_per_rank"] != summary["peer"]["resident_bytes_per_rank"] + staging_bytes:
            raise ValueError("unexpected staged resident storage")
        for trial in staged["trials"]:
            if trial.get("chunk_elements") != chunk_elements or trial.get("staging_bytes") != staging_bytes:
                raise ValueError("unexpected peer staging layout")
        summary["staged"] = dict(resident_bytes_per_rank=staged["resident_bytes_per_rank"],
                                 chunk_elements=chunk_elements, staging_bytes=staging_bytes)
        add_trials(summary, staged["trials"], "staged", ["ryft_staged"])
        if summary["staged"]["cubin_sha256"] == summary["peer"]["cubin_sha256"]:
            raise ValueError("staged and direct reads require distinct cubins")
    if "local" in result:
        if "staged" not in result:
            raise ValueError("the local product requires direct and staged comparisons")
        local = result["local"]
        # Full BF16 left, one BF16 right shard and one full-height F32 product per rank.
        if local["resident_bytes_per_rank"] != (4 + 2 + 8) * elements:
            raise ValueError("unexpected local resident storage")
        summary["local"] = dict(resident_bytes_per_rank=local["resident_bytes_per_rank"])
        add_trials(summary, local["trials"], "local", ["ryft_local"])
        if summary["local"]["cubin_sha256"] in (summary["peer"]["cubin_sha256"], summary["staged"]["cubin_sha256"]):
            raise ValueError("the local product requires a distinct cubin")


def add_trials(summary, trials, label, names):
    """Keep compilation separate and require the requested cuTile schedule in both processes."""
    tuned = summary["provider"].get("tuned")
    local = label == "local"
    schedule = dict(unroll=2 if tuned and local else 1, occupancy=2 if tuned else 0, tma_stores=not tuned or local)
    for reverse, trial in zip((False, True), trials, strict=True):
        process = label + ("-reverse" if reverse else "")
        costs = {key: trial[key] for key in ("setup_ns", "first_call_ns", "close_ns")}
        if label != "provider":
            if tuned is None:
                # Reports predating the local product recorded neither a tuning request nor schedule fields.
                if schedule.keys() & trial.keys():
                    raise ValueError("missing cuTile tuning request")
            else:
                for key, value in schedule.items():
                    if type(trial.get(key)) is not type(value) or trial[key] != value:
                        raise ValueError(f"unexpected {label} schedule field {key}")
                summary[label].update(schedule)
            costs["compile_ns"] = trial["compile_ns"]
            digest = trial["cubin_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or summary[label].setdefault("cubin_sha256", digest) != digest:
                raise ValueError("invalid or inconsistent peer cubin")
        if trial["reverse"] is not reverse or any(type(t) is not int or t <= 0 for t in costs.values()):
            raise ValueError("invalid provider order or setup measurements")
        summary["processes"][process] = dict(costs, first=names[-1 if reverse else 0])
        for name in names:
            times = trial[name]
            if len(times) != 36 or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError("missing or invalid provider host samples")
            row = dict(reverse=reverse, median_ns=median(times), p95_ns=sorted(times)[34])
            summary["calls"].setdefault(name, []).append(row)


def summarize(directory, include_profiles, include_provider=False):
    """Compare only unprofiled, fully synchronized calls with matching inputs and device assignments."""
    summary = dict(processes={}, calls={})
    versions = {}
    for backend in CASES:
        for reverse, profiled in [(False, False), (True, False)] + ([(False, True)] if include_profiles else []):
            name = ("trace-" if profiled else "") + backend + ("-reverse" if reverse else "")
            trial = json.loads((directory / f"{name}.json").read_text())
            settings = validate(trial, backend, reverse, profiled)
            if summary.setdefault("settings", settings) != settings:
                raise ValueError("incompatible devices, inputs or independent references")

            info = trial["details"]
            version = ((info["versions"], info["library_sha256"]) if backend == "native"
                       else (info["jax"], info["jaxlib"], info["devices"]))
            if versions.setdefault(backend, version) != version:
                raise ValueError("inconsistent libraries")
            if profiled:
                summary.setdefault("profiles", {})[backend] = profile(directory / f"{name}.sqlite", trial)
                continue
            summary["processes"][name] = dict(setup_ns=trial["setup_ns"], first_call_ns=trial["first_call_ns"],
                                               first=trial["order"][0][0], close_ns=trial.get("close_ns"), details=info)

            for case, samples in trial["elapsed_ns"].items():
                p95 = sorted(samples)[math.ceil(.95 * len(samples)) - 1]
                row = dict(reverse=reverse, median_ns=median(samples), p95_ns=p95)
                summary["calls"].setdefault(case, []).append(row)
    if include_provider:
        add_provider(directory, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--provider", action="store_true")
    args = parser.parse_args()
    try:
        report = summarize(args.directory, args.profile, args.provider)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
