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

CASES = {"xla": ["xla", "xla_split"], "native": ["whole", "serial", "overlap"], "pallas": ["pallas", "pallas_split"]}
PANEL_GATHERS = ("panel_serial", "panel_gather")
PERSISTENT_GATHERS = ("persistent_serial", "persistent_gather")
SHARD_GATHERS = PANEL_GATHERS + PERSISTENT_GATHERS
PIPELINE_GATHERS = ("pipeline_serial", "pipeline_gather")
NATIVE_GATHERS = SHARD_GATHERS + PIPELINE_GATHERS
GROUPED_MODES = ("group8", "packed8")
TILE_MODES = ("ordinary", "static", "tuned", "mixed", "cluster2", "cluster4", "flat2", "flat4") + GROUPED_MODES


def tile_cases(modes):
    """Enumerate both copy orders for every selected implementation and worker count."""
    cases = {}
    for mode in modes:
        if mode not in TILE_MODES:
            raise ValueError("unknown Tile IR schedule")
        if mode in GROUPED_MODES:
            factors, grids = (2,), (0,)
        elif mode.startswith("flat"):
            factors, grids = (1,), (0,)
        else:
            factors, grids = (1, 2), (0, 148)
        for unroll in factors:
            for workers in grids:
                for copy in ("serial", "overlap"):
                    label = f"tile_{mode}_{unroll}_{workers}_{copy}"
                    cases[label] = (mode, unroll, workers, copy)
    return cases


TILE_CASES = tile_cases(TILE_MODES)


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
    if "reuse" in result:
        if type(result["reuse"]) is not bool or "tuned" not in result or (result["reuse"] and not result["tuned"]):
            raise ValueError("invalid cuTile reuse request")
        summary["provider"]["reuse"] = result["reuse"]
    add_trials(summary, result["trials"], "provider", ["ryft_serial", "ryft_overlap"])
    if "peer" in result:
        peer = result["peer"]
        if peer["resident_bytes_per_rank"] != result["resident_bytes_per_rank"] + 4:
            raise ValueError("unexpected peer resident storage")
        summary["peer"] = dict(resident_bytes_per_rank=peer["resident_bytes_per_rank"])
        add_trials(summary, peer["trials"], "peer", ["ryft_peer"])
    chunk_elements = 16384
    staging_bytes = 2 * elements + 4 * (elements // chunk_elements)
    if "staged" in result:
        if "peer" not in result:
            raise ValueError("staged reads require a direct comparison")
        staged = result["staged"]
        # The copy retains one `BF16` per element and one 32-bit publication flag per chunk.
        if staged["resident_bytes_per_rank"] != summary["peer"]["resident_bytes_per_rank"] + staging_bytes:
            raise ValueError("unexpected staged resident storage")
        summary["staged"] = dict(resident_bytes_per_rank=staged["resident_bytes_per_rank"],
                                 chunk_elements=chunk_elements, staging_bytes=staging_bytes)
        add_trials(summary, staged["trials"], "staged", ["ryft_staged"])
        if summary["staged"]["cubin_sha256"] == summary["peer"]["cubin_sha256"]:
            raise ValueError("staged and direct reads require distinct cubins")
    if "local" in result:
        if "staged" not in result:
            raise ValueError("the local product requires direct and staged comparisons")
        local = result["local"]
        # Full `BF16` left, one `BF16` right shard and one full-height `F32` product per rank.
        if local["resident_bytes_per_rank"] != (4 + 2 + 8) * elements:
            raise ValueError("unexpected local resident storage")
        summary["local"] = dict(resident_bytes_per_rank=local["resident_bytes_per_rank"])
        add_trials(summary, local["trials"], "local", ["ryft_local"])
        if summary["local"]["cubin_sha256"] in (summary["peer"]["cubin_sha256"], summary["staged"]["cubin_sha256"]):
            raise ValueError("the local product requires a distinct cubin")
    if "gather" in result or "chunked" in result:
        if not result.get("reuse") or "gather" not in result or "chunked" not in result:
            raise ValueError("gathered inputs require both schedules and the tuned reuse controls")
        # Each rank receives A in place. Only the chunked variant allocates two sets of flags.
        for label in ("chunked", "gather"):
            record = result[label]
            storage = 10 * elements + 2 * staging_bytes if label == "chunked" else 14 * elements
            if record["resident_bytes_per_rank"] != storage:
                raise ValueError(f"unexpected {label} resident storage")
            summary[label] = dict(resident_bytes_per_rank=storage)
            if label == "chunked":
                summary[label].update(chunk_elements=chunk_elements, staging_bytes=2 * staging_bytes)
            add_trials(summary, record["trials"], label, [f"ryft_{label}"])
        if len({summary[label]["cubin_sha256"] for label in ("peer", "staged", "local", "chunked", "gather")}) != 5:
            raise ValueError("the gathered inputs require distinct cubins")
    comparisons = ("packed_local", "packed_gather")
    if "panel_local" in result:
        comparisons += ("panel_local",)
    if any(label in result for label in PANEL_GATHERS):
        if "panel_local" not in result or not all(label in result for label in PANEL_GATHERS):
            raise ValueError("overlap requires both panel gathers and the resident panel product")
        comparisons += PANEL_GATHERS
    if any(label in result for label in PERSISTENT_GATHERS):
        if not all(label in result for label in SHARD_GATHERS):
            raise ValueError("persistent workers require both copy schedules with and without persistence")
        comparisons += PERSISTENT_GATHERS
    if any(label in result for label in PIPELINE_GATHERS):
        if not all(label in result for label in NATIVE_GATHERS) or result.get("tensor_maps_per_rank") != 2:
            raise ValueError("generated pipelines require both native controls and two tensor maps")
        comparisons += PIPELINE_GATHERS
    if any(label in result for label in comparisons):
        if "gather" not in result or not all(label in result for label in comparisons):
            raise ValueError("packing requires the packed controls and the original gather comparison")
        for label in comparisons:
            record = result[label]
            # Older records used one tensor map per shard of A. A single full-matrix map now covers both.
            maps = result.get("tensor_maps_per_rank", 3)
            if "tensor_maps_per_rank" in result and (type(maps) is not int or maps != 2):
                raise ValueError("unexpected tensor map count")
            storage = 14 * elements + (maps * 128 if label in NATIVE_GATHERS else 0)
            if record["resident_bytes_per_rank"] != storage:
                raise ValueError(f"unexpected {label} resident storage")
            summary[label] = dict(resident_bytes_per_rank=storage)
            add_trials(summary, record["trials"], label, [f"ryft_{label}"])
        cases = ("peer", "staged", "local", "chunked", "gather", *comparisons)
        # Within each pair only the timing of the copy changes. The two grid schedules need distinct cubins.
        for serial, overlap in (PANEL_GATHERS, PERSISTENT_GATHERS, PIPELINE_GATHERS):
            if serial in result:
                if summary[serial]["cubin_sha256"] != summary[overlap]["cubin_sha256"]:
                    raise ValueError(f"{serial} and {overlap} must run the same cubin")
                cases = tuple(label for label in cases if label != serial)
        # The assembler can produce identical machine code for handwritten and generated implementations.
        if ("pipeline_gather" in cases and
                summary["pipeline_gather"]["cubin_sha256"] == summary["persistent_gather"]["cubin_sha256"]):
            cases = tuple(label for label in cases if label != "pipeline_gather")
        if len({summary[label]["cubin_sha256"] for label in cases}) != len(cases):
            raise ValueError("different products require distinct cubins")

    modes = result.get("tile_modes", [])
    if not isinstance(modes, list) or any(mode not in TILE_MODES for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError("invalid Tile IR schedule selection")
    cases = tile_cases(modes)
    if {key for key in result if key.startswith("tile_") and key != "tile_modes"} != cases.keys():
        raise ValueError("missing or unexpected Tile IR comparisons")
    for label, (_, _, _, copy) in cases.items():
        record = result[label]
        if "persistent_gather" not in summary or record["resident_bytes_per_rank"] != 14 * elements:
            raise ValueError("Tile IR comparisons require native controls and the same resident byte count")
        summary[label] = dict(resident_bytes_per_rank=14 * elements)
        add_trials(summary, record["trials"], label, ["ryft_" + label])
        if copy == "overlap":
            serial = label.removesuffix("overlap") + "serial"
            if summary[serial]["cubin_sha256"] != summary[label]["cubin_sha256"]:
                raise ValueError("both copy schedules must use the same Tile IR cubin")


def schedule(provider, label):
    """Return the exact fields recorded by each generation of the cuTile runner."""
    if label in TILE_CASES:
        mode, unroll, workers, copy = TILE_CASES[label]
        tiles = 1024 // {"flat2": 2, "flat4": 4}.get(mode, 1)
        expected = dict(unroll=unroll, occupancy=2 if mode == "tuned" else 0, tma_stores=True, row_group=2,
                        pointer_loads=[1] if mode in ("mixed", "tuned") else [], block_threads=1,
                        cluster_size={"cluster2": 2, "cluster4": 4}.get(mode, 0),
                        static_shapes=mode not in ("ordinary", "tuned"),
                        blocks_per_shard=workers or tiles, gather_overlap=copy == "overlap")
        if mode in GROUPED_MODES:
            expected.update(occupancy=2, row_group=8, pointer_loads=[2])
        if workers:
            expected["persistent_workers"] = workers
        return expected
    if label == "panel_local" or label in NATIVE_GATHERS:
        expected = dict(unroll=1, occupancy=0, tma_stores=True, row_group=2, pointer_loads=[],
                        pipeline_stages=3, block_threads=192)
        if label in PANEL_GATHERS:
            expected.update(blocks_per_shard=(4096 // 128) ** 2, gather_overlap=label == "panel_gather")
        if label in PERSISTENT_GATHERS + PIPELINE_GATHERS:
            expected.update(persistent_workers=148, blocks_per_shard=148, gather_overlap=label.endswith("_gather"))
        return expected
    expected = {}
    local = label in ("local", "chunked", "gather", "packed_local", "packed_gather")
    if "tuned" in provider:
        tuned = provider["tuned"]
        expected.update(unroll=2 if tuned and local else 1, occupancy=2 if tuned else 0, tma_stores=not tuned or local)
    if "reuse" in provider:
        reuse = provider["reuse"] and local
        expected.update(row_group=2 if reuse else 1, pointer_loads=[1] if reuse else [])
    return expected


def add_trials(summary, trials, label, names):
    """Keep compilation separate and require the requested cuTile schedule in both processes."""
    expected = schedule(summary["provider"], label)
    for reverse, trial in zip((False, True), trials, strict=True):
        process = label + ("-reverse" if reverse else "")
        costs = {key: trial[key] for key in ("setup_ns", "first_call_ns", "close_ns")}
        if label in ("packed_local", "packed_gather", "panel_local") or label.startswith("tile_packed8_"):
            if "pack_ns" not in trial:
                raise ValueError("missing matrix packing time")
            costs["pack_ns"] = trial["pack_ns"]
        elif "pack_ns" in trial:
            raise ValueError("unexpected matrix packing time")
        if label == "panel_local" or label in NATIVE_GATHERS:
            costs["restore_ns"] = trial["restore_ns"]
        elif "restore_ns" in trial:
            raise ValueError("unexpected manifest restoration time")
        if label != "provider":
            for key in ("chunk_elements", "staging_bytes"):
                if key in trial or key in summary[label]:
                    if type(trial.get(key)) is not int or trial[key] != summary[label].get(key):
                        raise ValueError(f"unexpected {label} staging layout")
            keys = trial.keys() & {"unroll", "occupancy", "tma_stores", "row_group", "pointer_loads",
                                   "pipeline_stages", "block_threads", "blocks_per_shard", "gather_overlap",
                                   "persistent_workers", "static_shapes", "cluster_size"}
            if keys != expected.keys():
                raise ValueError(f"incomplete or unexpected {label} schedule")
            for key, value in expected.items():
                if type(trial[key]) is not type(value) or trial[key] != value:
                    raise ValueError(f"unexpected {label} schedule field {key}")
            # JSON true and 1.0 compare equal to the integer index 1 in Python.
            if any(type(index) is not int for index in trial.get("pointer_loads", [])):
                raise ValueError(f"invalid {label} pointer load index")
            summary[label].update(expected)
            costs["compile_ns"] = trial["compile_ns"]
            digest = trial["cubin_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or summary[label].setdefault("cubin_sha256", digest) != digest:
                raise ValueError("invalid or inconsistent peer cubin")
        if trial["reverse"] is not reverse or any(type(t) is not int or t <= 0 for t in costs.values()):
            raise ValueError("invalid provider order or setup measurements")
        summary["processes"][process] = dict(costs, first=names[-1 if reverse else 0])
        if {key for key in trial if key.startswith("ryft_")} != set(names):
            raise ValueError(f"unexpected {label} timing series")
        for name in names:
            times = trial[name]
            if len(times) != 36 or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError("missing or invalid provider host samples")
            row = dict(reverse=reverse, median_ns=median(times), p95_ns=sorted(times)[34])
            summary["calls"].setdefault(name, []).append(row)


def summarize(directory, include_profiles, include_provider=False, include_pallas=False):
    """Compare only unprofiled, fully synchronized calls with matching inputs and device assignments."""
    summary = dict(processes={}, calls={})
    versions = {}
    for backend in CASES:
        if backend == "pallas" and not include_pallas:
            continue
        orders = [(False, False), (True, False)]
        if include_profiles and backend != "pallas":
            orders.append((False, True))
        for reverse, profiled in orders:
            name = ("trace-" if profiled else "") + backend + ("-reverse" if reverse else "")
            trial = json.loads((directory / f"{name}.json").read_text())
            settings = validate(trial, backend, reverse, profiled)
            if summary.setdefault("settings", settings) != settings:
                raise ValueError("incompatible devices, inputs or independent references")

            info = trial["details"]
            version = ((info["versions"], info["library_sha256"]) if backend == "native"
                       else (info["jax"], info["jaxlib"], info["devices"]))
            if versions.setdefault("xla" if backend == "pallas" else backend, version) != version:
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
    parser.add_argument("--pallas", action="store_true", help="include both Pallas gather process orders")
    args = parser.parse_args()
    try:
        report = summarize(args.directory, args.profile, args.provider, args.pallas)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
