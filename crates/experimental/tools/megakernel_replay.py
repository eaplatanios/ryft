#!/usr/bin/env python3
"""Analyze one CUDA replay trial, optionally with an Nsight Systems trace collected with --cuda-graph-trace=node.

A graph launch needs both a successful CUDA call and linked kernel nodes. Readbacks bracket each phase
without relying on synchronized host and profiler clocks. The process row includes initialization and
teardown. Idle time is the complement of traced kernels, copies and fills within each measurement window.
Other GPU work can occur during those gaps. API durations measure host work and can overlap GPU activity.
The launch order uses x for ordinary XLA kernels and r for explicit Ryft kernels. Uppercase X and R mark
graph nodes. The device free-memory difference includes concurrent activity on the GPU and retained modules.
The native trial reports timings for calls 1 through 16. Phase totals also include warmup and queued calls.
Without a trace the requested policy is reported separately from the unobserved CUDA execution.
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
import warnings
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import median

ENTRIES = {
    "xla": (None, []),
    "triton": ("ryft_kernel", [16]),
    "cutile": ("ryft_cutile_kernel", [16]),
    "mosaic": ("ryft_kernel_mosaic_gpu_kernel", [32, 16]),
    "native": ("ryft_cutile_kernel", [4, 2]),
}
NATIVE = ("uncaptured", "segmented", "whole", "replacement")
XLA = ("validation", "warmup", "measured")
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
FIELDS = "start,end,deviceId,streamId,correlationId,graphNodeId"


@dataclass
class Phase:
    """Synchronized invocation counts and timings between two equally sized device readbacks."""

    name: str
    marker: int
    calls: int
    samples: list[int]


def phases(text: str) -> tuple[str, str, list[Phase]]:
    """Verify the entire protocol before using any measurements from a successful process."""
    modes = re.findall(r"replay_mode (\w+) (control|replay)$", text, re.MULTILINE)
    if len(modes) != 1 or modes[0][0] not in ENTRIES:
        raise ValueError("expected a single replay mode")
    mode, request = modes[0]
    if text.count("test result:") != 1 or not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;", text):
        warnings.warn("incomplete or unsuccessful test, reporting process evidence only", stacklevel=2)
        return mode, request, []
    lines = [line for line in text.splitlines() if line.startswith(("replay_begin ", "replay_end ", "replay_ns "))]
    names = NATIVE if mode == "native" else XLA
    if len(lines) != 3 * len(names):
        raise ValueError("missing or duplicate replay measurements")
    result = []
    for i, name in enumerate(names):
        marker = 4 * (257 + i)
        count = 20 if mode == "native" else 32 if name == "measured" else 4
        key = f"{mode} {name}"
        begin, end, times = lines[3 * i:3 * i + 3]
        if (begin != f"replay_begin {key} {marker} {count}" or end != f"replay_end {key}"
                or not times.startswith(f"replay_ns {key} ")):
            raise ValueError(f"inconsistent boundaries for {key}")
        samples = json.loads(times.split(" ", 3)[3])
        # The native run times the sixteen resident steps between warmup and three queued submissions.
        if len(samples) != (16 if mode == "native" else count) or any(type(t) is not int or t <= 0 for t in samples):
            raise ValueError(f"invalid timing samples for {key}")
        result.append(Phase(name, marker, count, samples))
    return mode, request, result


def category(name: str) -> str:
    """Group versioned runtime and driver API names by graph lifecycle and device allocation operations."""
    match = re.fullmatch(r"cu(?:da)?(\w+)", name)
    if not match:
        return ""
    operation = match.group(1).split("_")[0]
    if operation.startswith("GraphExec") and "NodeSetParams" in operation:
        return "update"
    for prefix, kind in (
        ("StreamBeginCapture", "capture_begin"), ("StreamEndCapture", "capture_end"),
        ("GraphCreate", "create"), ("GraphInstantiate", "instantiate"), ("GraphUpload", "upload"),
        ("GraphLaunch", "launch"), ("GraphExecDestroy", "exec_destroy"),
        ("GraphDestroyNode", "graph_other"), ("GraphDestroy", "destroy"),
        ("GraphExecUpdate", "update"), ("Graph", "graph_other"),
        ("MemAllocHost", ""), ("MallocHost", ""), ("MemFreeHost", ""), ("FreeHost", ""),
        ("MemAlloc", "allocate"), ("Malloc", "allocate"), ("MemCreate", "allocate"),
        ("MemFree", "free"), ("Free", "free"), ("MemRelease", "free"),
        ("CtxSynchronize", "synchronize"), ("DeviceSynchronize", "synchronize"),
    ):
        if operation.startswith(prefix):
            return kind
    return ""


def extract(db: sqlite3.Connection, source: Path, *, requests=False) -> None:
    """Build a minimal re-readable trace. Exclude process information, addresses and unrelated strings."""
    db.execute("ATTACH DATABASE ? AS raw", (source.resolve().as_uri() + "?mode=ro",))
    tables = {r[0] for r in db.execute("SELECT name FROM raw.sqlite_master WHERE type='table'")}
    if not tables.intersection(API_TABLES):
        raise ValueError("missing CUDA API trace")
    db.create_function("category", 1, category)
    symbols = []
    for table in API_TABLES:
        if table in tables:
            db.execute(f"""
                CREATE TABLE {table} AS
                SELECT a.start, a.end, a.correlationId, a.nameId, a.returnValue FROM raw.{table} a
                JOIN raw.StringIds s ON a.nameId = s.id WHERE category(s.value) != ''
            """)
            symbols.append(f"SELECT nameId FROM {table}")
    for kind, fields in (("KERNEL", "shortName,gridX,gridY,gridZ,blockX,blockY,blockZ"),
                         ("MEMCPY", "copyKind,bytes"), ("MEMSET", "bytes")):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        available = {r[1] for r in db.execute(f"PRAGMA raw.table_info({table})")}
        columns = FIELDS + "," + fields
        if "graphId" in available:
            columns += ",graphId"
        if table in tables:
            if "graphNodeId" not in available:
                raise ValueError(f"missing CUDA graph node IDs in {table}")
            db.execute(f"CREATE TABLE {table} AS SELECT {columns} FROM raw.{table}")
        else:
            db.execute(f"CREATE TABLE {table}({columns})")
    symbols.append("SELECT shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")
    db.execute(f"CREATE TABLE StringIds AS SELECT id,value FROM raw.StringIds WHERE id IN ({' UNION '.join(symbols)})")
    db.execute("CREATE UNIQUE INDEX symbols ON StringIds(id)")
    if "ENUM_CUDA_MEMCPY_OPER" in tables:
        db.execute("CREATE TABLE ENUM_CUDA_MEMCPY_OPER AS SELECT id,name FROM raw.ENUM_CUDA_MEMCPY_OPER")
    if requests:
        # Match the submitting thread in an instrumented request log. Keep only the local TID and
        # API intervals linked to device activities, discarding the other fields packed into globalTid.
        if "RequestAPI" in tables:
            links = ["SELECT start,end,correlation,tid FROM raw.RequestAPI"]
        else:
            links = [f"""
                SELECT start,end,correlationId AS correlation,globalTid & 0xffffff AS tid FROM raw.{table}
                WHERE returnValue=0 AND correlationId IN (
                    SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
                    UNION SELECT correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    UNION SELECT correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET
                )
            """ for table in API_TABLES if table in tables]
        db.execute("CREATE TABLE RequestAPI AS " + " UNION ".join(links))
    db.execute("DETACH DATABASE raw")


def duration(events: list[dict]) -> int:
    """Sum the union of possibly overlapping kernel, transfer and fill intervals."""
    last = total = 0
    for event in sorted(events, key=lambda e: e["start"]):
        start, end = event["start"], event["end"]
        if end < start:
            raise ValueError("invalid CUDA activity interval")
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def activities(db: sqlite3.Connection) -> tuple[list[dict], list[dict], list[dict]]:
    """Collect CUDA API, kernel and copy or fill rows, retaining raw correlation and graph node IDs."""
    db.row_factory = sqlite3.Row
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    api = []
    for table in API_TABLES:
        if table in tables:
            for row in db.execute(f"""
                SELECT a.start, a.end, a.correlationId AS correlation, s.value AS name, a.returnValue AS result
                FROM {table} a JOIN StringIds s ON s.id = a.nameId
            """):
                api.append(dict(**row, kind=category(row["name"])))
    api.sort(key=lambda a: a["start"])
    columns = {r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    graph = "graphId" if "graphId" in columns else "NULL"
    kernels = [dict(row) for row in db.execute(f"""
        SELECT k.start, k.end, k.deviceId AS device, k.streamId AS stream, k.correlationId AS correlation,
               {graph} AS graph_id, k.graphNodeId AS graph_node_id, s.value AS name,
               k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id ORDER BY k.start
    """)]
    moves = [dict(row) for row in db.execute("""
        SELECT start, end, deviceId AS device, copyKind AS kind, bytes, correlationId AS correlation
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        UNION ALL SELECT start, end, deviceId, -1, bytes, correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start
    """)]
    return api, kernels, moves


def topology(mode: str, phase: Phase, kernels: list[dict]) -> tuple[str, str]:
    """Check every ordered explicit grid, then distinguish direct, segmented and single-graph invocations."""
    symbol, grids = ENTRIES[mode]
    explicit = [(k["name"], k["gridX"], k["gridY"], k["gridZ"]) for k in kernels if k["explicit"]]
    if explicit != [(symbol, x, 1, 1) for x in grids] * phase.calls:
        raise ValueError(f"unexpected explicit kernels for {mode} {phase.name}")
    count, extra = divmod(len(kernels), phase.calls)
    if extra or not count:
        raise ValueError(f"incomplete kernel groups for {mode} {phase.name}")
    shape = None
    layouts = set()
    orders = set()
    used = set()
    for i in range(phase.calls):
        group = kernels[i * count:(i + 1) * count]
        sequence = [(k["name"], k["gridX"], k["gridY"], k["gridZ"]) for k in group]
        if shape is not None and shape != sequence:
            raise ValueError(f"kernel order changed for {mode} {phase.name}")
        shape = sequence
        nodes = [k for k in group if k["graph_node_id"]]
        launches = {k["correlation"] for k in nodes}
        if used.intersection(launches):
            raise ValueError(f"graph launch crosses invocation boundary for {mode} {phase.name}")
        used.update(launches)
        for kernel in group:
            kernel["call"] = i
        # Uppercase letters denote graph nodes. Lowercase letters denote ordinary submissions.
        orders.add("".join(("rR" if k["explicit"] else "xX")[bool(k["graph_node_id"])] for k in group))
        if not nodes:
            layouts.add("uncaptured")
        elif len(nodes) < count:
            layouts.add("segmented")
        elif len(launches) == 1:
            layouts.add("whole")
        else:
            layouts.add("multiple_graphs")
    return layouts.pop() if len(layouts) == 1 else "mixed", "|".join(sorted(orders))


def summarize(mode, request, phase, api, kernels, moves, kinds, elapsed) -> dict:
    """Report observations separately from intent. Failed calls or unlinked kernels cannot prove replay."""
    launches = {a["correlation"] for a in api if a["kind"] == "launch" and a["result"] == 0}
    failures = sum(a["kind"] == "launch" and a["result"] != 0 for a in api)
    nodes = [k for k in kernels if k["graph_node_id"]]
    matched = {k["correlation"] for k in nodes}.intersection(launches)
    observed, order = topology(mode, phase, kernels) if phase else ("process", "")
    if failures:
        observed = "failed_replay"
    elif launches - matched or any(bool(k["graph_node_id"]) != (k["correlation"] in launches) for k in kernels):
        observed = "unverified_replay"
    elif phase and not nodes and request == "replay" and phase.name != "uncaptured":
        observed = "zero_replay"
    times = sorted(phase.samples) if phase else []
    measured = []
    if phase:
        for index, launches_in_call in groupby(kernels, key=lambda k: k["call"]):
            if mode != "native" or 1 <= index <= 16:
                group = list(launches_in_call)
                measured.append((duration(group), max(k["end"] for k in group) - group[0]["start"]))
    active = duration(kernels + moves)
    row = dict(
        mode=mode, request=request, phase=phase.name if phase else "process", observed=observed,
        calls=phase.calls if phase else None, samples=len(times), order=order,
        host_p50_ns=median(times) if times else None, host_p95_ns=times[-1 - len(times) // 20] if times else None,
        kernels=len(kernels), kernel_nodes=len(nodes), explicit_nodes=sum(k["explicit"] for k in nodes),
        graph_launches=len(launches), verified_launches=len(matched), failed_launches=failures,
        kernel_p50_ns=median(x[0] for x in measured) if measured else None,
        span_p50_ns=median(x[1] for x in measured) if measured else None,
        window_ns=elapsed, kernel_ns=duration(kernels), copy_fill_ns=duration(moves), active_ns=active,
        idle_ns=elapsed - active,
    )
    for name, identifier in kinds.items():
        row[name + "_bytes"] = sum(m["bytes"] for m in moves if m["kind"] == identifier)
    for kind in ("capture_begin", "capture_end", "create", "graph_other", "instantiate", "update", "upload", "launch",
                 "destroy", "exec_destroy", "allocate", "free", "synchronize"):
        events = [a for a in api if a["kind"] == kind]
        row[kind + "_calls"] = len(events)
        row[kind + "_ns"] = duration(events)
    # A capture interval may include other host work. Only report it for complete, nonoverlapping pairs.
    capture = [a for a in api if a["kind"] in ("capture_begin", "capture_end") and a["result"] == 0]
    row.update(capture_span_ns=None, capture_allocations=None, capture_context_syncs=None)
    if capture and [a["kind"] for a in capture] == ["capture_begin", "capture_end"] * (len(capture) // 2):
        pairs = list(zip(capture[::2], capture[1::2]))
        inside = [a for a in api if any(begin["end"] <= a["start"] < end["start"] for begin, end in pairs)]
        row.update(capture_span_ns=sum(end["end"] - begin["start"] for begin, end in pairs),
                   capture_allocations=sum(a["kind"] == "allocate" for a in inside),
                   capture_context_syncs=sum(a["kind"] == "synchronize" for a in inside))
    row["failed_api_calls"] = sum(a["result"] != 0 for a in api)
    return row


def host_costs(text: str, row: dict) -> None:
    """Separate native capture and device-wide free memory from PJRT scratch and retained result storage."""
    mode, phase = row["mode"], row["phase"]
    native = re.search(
        rf"native_graph phase={phase} generation=(\d+) capture_ns=(\d+) free_before=(\d+) free_after=(\d+) "
        r"binding_bytes=(\d+) artifact_bytes=(\d+)", text,
    )
    retained = re.search(rf"replay_retained {mode} {phase} (\d+) bytes (\d+) addresses", text)
    scratch = re.search(rf"replay_scratch {mode} (\d+)", text)
    drain = re.search(rf"replay_drain_ns {mode} (\d+)", text)
    row.update(
        generation=int(native[1]) if native else None, capture_ns=int(native[2]) if native else None,
        device_free_decrease_bytes=int(native[3]) - int(native[4]) if native else None,
        binding_bytes=int(native[5]) if native else None, artifact_bytes=int(native[6]) if native else None,
        retained_bytes=int(retained[1]) if retained else None,
        retained_addresses=int(retained[2]) if retained else None,
        scratch_bytes=int(scratch[1]) if scratch else None, drain_ns=int(drain[1]) if drain else None,
    )


def preparation(text, rows, ranges):
    """Charge argument binding separately, then combine it with the corresponding invocation duration."""
    records = re.findall(r"^replay_cost (\w+) (.*)$", text, re.MULTILINE)
    if not records:
        return
    mode = rows[0]["mode"]
    if len(records) != 1 or records[0][0] != mode or mode == "native":
        raise ValueError("unexpected replay costs")
    costs = json.loads(records[0][1])
    policy = "uncaptured" if rows[0]["request"] == "control" else (
        "segmented" if mode in ("triton", "cutile") else "eligible"
    )
    flags = "--xla_gpu_enable_command_buffer="
    if policy != "uncaptured":
        flags += ("FUSION,CUSTOM_CALL" if mode == "mosaic" else "FUSION") + " --xla_gpu_graph_min_graph_size=1"
    if not isinstance(costs, dict) or costs.get("policy") != policy or costs.get("flags") != flags:
        raise ValueError("inconsistent replay policy")
    for field in ("compile_ns", "placement_ns", "drain_ns", "retained_bytes"):
        if type(costs.get(field)) is not int or costs[field] < 0:
            raise ValueError(f"invalid replay {field}")
    if costs["drain_ns"] != rows[-1]["drain_ns"] or costs["retained_bytes"] != rows[-1]["retained_bytes"]:
        raise ValueError("inconsistent replay retention or drain")
    arguments = costs.get("argument_ns")
    if (not isinstance(arguments, list) or len(arguments) != sum(p.calls for p in ranges)
            or any(type(t) is not int or t < 0 for t in arguments)):
        raise ValueError("invalid replay argument timings")
    for row in rows:
        row.update(policy=policy, flags=flags, compile_ns=costs["compile_ns"], placement_ns=costs["placement_ns"],
                   argument_ns=None,
                   invocation_ns=None, bound_p50_ns=None, bound_p95_ns=None, bound_p99_ns=None)
    for row, phase, key in zip(rows[1:], ranges, ("first_ns", "warmup_ns", "steady_ns"), strict=True):
        if costs.get(key) != phase.samples:
            raise ValueError(f"inconsistent replay {key}")
        bind, arguments = arguments[:phase.calls], arguments[phase.calls:]
        bound = sorted(a + t for a, t in zip(bind, phase.samples))
        row.update(argument_ns=sum(bind), invocation_ns=sum(phase.samples))
        for rank in (50, 95, 99):
            row[f"bound_p{rank}_ns"] = bound[(rank * len(bound) - 1) // 100]


def analyze(db: sqlite3.Connection | None, text: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Associate activities with readback windows, preserving setup and destruction outside the windows."""
    mode, request, ranges = phases(text)
    if db is None:
        if not ranges:
            raise ValueError("expected a completed unprofiled replay trial")
        rows = []
        for phase in [None, *ranges]:
            times = sorted(phase.samples) if phase else []
            row = dict(mode=mode, request=request, phase=phase.name if phase else "process", observed="unprofiled",
                       calls=phase.calls if phase else None, samples=len(times),
                       host_p50_ns=median(times) if times else None,
                       host_p95_ns=times[-1 - len(times) // 20] if times else None)
            host_costs(text, row)
            rows.append(row)
        preparation(text, rows, ranges)
        return rows, [], []
    api, kernels, moves = activities(db)
    kinds = dict(htod=1, dtoh=2, dtod=8, memset=-1)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='ENUM_CUDA_MEMCPY_OPER'").fetchone():
        values = dict(db.execute("SELECT name,id FROM ENUM_CUDA_MEMCPY_OPER"))
        for name in ("htod", "dtoh", "dtod"):
            kinds[name] = values["CUDA_MEMCPY_KIND_" + name.upper()]
    if len({event["device"] for event in kernels + moves}) > 1:
        raise ValueError("expected a single CUDA device")
    if ranges and not kernels:
        raise ValueError("missing CUDA kernel activities")
    for kernel in kernels:
        kernel.update(explicit=kernel["name"] in {entry for entry, _ in ENTRIES.values()}, call=None)
    events = api + kernels + moves
    for event in events:
        event["phase"] = "outside"
    span = max((e["end"] for e in events), default=0) - min((e["start"] for e in events), default=0)
    process = summarize(mode, request, None, api, kernels, moves, kinds, span)
    host_costs(text, process)
    if not ranges:
        process["observed"] = "failed_test"
    rows = [process]
    previous = 0
    for phase in ranges:
        marks = [m for m in moves if m["kind"] == kinds["dtoh"] and m["bytes"] == phase.marker]
        if (len(marks) != 2 or not previous <= marks[0]["start"] < marks[0]["end"]
                < marks[1]["start"] < marks[1]["end"]):
            raise ValueError(f"missing, duplicated or reordered markers for {phase.name}")
        lower, upper = marks[0]["end"], marks[1]["start"]
        previous = marks[1]["end"]
        for event in events:
            if lower <= event["start"] < upper:
                event["phase"] = phase.name
        calls, launches, copies = [[e for e in group if e["phase"] == phase.name] for group in (api, kernels, moves)]
        if any(e["start"] < upper and e["end"] > lower and not lower <= e["start"] <= e["end"] <= upper
               for e in kernels + moves):
            raise ValueError(f"CUDA activity crosses {phase.name} marker")
        reads = [m["bytes"] for m in copies if m["kind"] == kinds["dtoh"]]
        writes = [m["bytes"] for m in copies if m["kind"] == kinds["htod"]]
        if mode == "native":
            if reads != [2048] * 18 or writes != [16] * 17:
                raise ValueError(f"unexpected native metadata or validation transfers for {phase.name}")
        elif phase.name == "validation":
            if reads != [131072, 131072, 16384] * phase.calls:
                raise ValueError("unexpected validation outputs")
        elif reads or writes:
            raise ValueError(f"unexpected host transfers in {phase.name}")
        row = summarize(mode, request, phase, calls, launches, copies, kinds, upper - lower)
        host_costs(text, row)
        rows.append(row)
    preparation(text, rows, ranges)
    return rows, api, kernels


def write_csv(output, rows: list[dict]) -> None:
    """Write one report while preserving the column order of its records."""
    if rows:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Summarize one process and optionally retain its reduced trace and activity records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path, help="matching Nsight Systems SQLite export")
    parser.add_argument("--export", type=Path, help="save only the tables and columns used for analysis")
    parser.add_argument("--kernels", type=Path, help="write per-kernel graph node IDs and launch order")
    parser.add_argument("--api", type=Path, help="write graph and allocation calls including failure codes")
    args = parser.parse_args()
    if not args.trace:
        if args.api or args.kernels or args.export:
            parser.error("--api, --kernels and --export require --trace")
        write_csv(sys.stdout, analyze(None, args.log.read_text())[0])
        return
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        extract(db, args.trace)
        if args.export:
            with args.export.open("xb") as output:
                output.write(db.serialize())
        rows, api, kernels = analyze(db, args.log.read_text())
    for path, records in [(args.api, api), (args.kernels, kernels)]:
        if path:
            with path.open("w", newline="") as output:
                write_csv(output, records)
    write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()
