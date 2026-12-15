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
    if result["resident_bytes_per_rank"] != 16 * summary["settings"]["size"] ** 2:
        raise ValueError("unexpected provider resident storage")
    summary["provider"] = {k: result[k] for k in ("binary_sha256", "resident_bytes_per_rank")}
    add_trials(summary, result["trials"], "provider", ["ryft_serial", "ryft_overlap"])
    if "peer" in result:
        peer = result["peer"]
        if peer["resident_bytes_per_rank"] != result["resident_bytes_per_rank"] + 4:
            raise ValueError("unexpected peer resident storage")
        summary["peer"] = dict(resident_bytes_per_rank=peer["resident_bytes_per_rank"])
        add_trials(summary, peer["trials"], "peer", ["ryft_peer"])


def add_trials(summary, trials, label, names):
    """Keep compilation separate and require the same peer kernel in both processes."""
    for reverse, trial in zip((False, True), trials, strict=True):
        process = label + ("-reverse" if reverse else "")
        costs = {key: trial[key] for key in ("setup_ns", "first_call_ns", "close_ns")}
        if label == "peer":
            costs["compile_ns"] = trial["compile_ns"]
            digest = trial["cubin_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or summary["peer"].setdefault("cubin_sha256", digest) != digest:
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
