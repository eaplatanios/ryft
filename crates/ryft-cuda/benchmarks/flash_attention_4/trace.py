"""Summarize one Nsight Systems SQLite export of the 48-replay causal benchmark."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


def read_graph(database):
    # Nsight Systems 2025.3 exposes the graph identifier only in the high bits of the node identifier.
    kernels = database.execute("""
        SELECT graphNodeId, start, end, value, registersPerThread, localMemoryPerThread
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName = id
        WHERE graphNodeId > 0 ORDER BY start
    """).fetchall()
    if not kernels:
        raise ValueError("No CUDA graph nodes. Profile with --cuda-graph-trace=node.")
    graph = kernels[-1][0] >> 32
    nodes = defaultdict(list)
    for row in kernels:
        if row[0] >> 32 == graph:
            nodes[row[0]].append(row[1:])
    if database.execute("SELECT 1 FROM sqlite_master WHERE name = 'CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        for node, start, end in database.execute("""
            SELECT graphNodeId, start, end FROM CUPTI_ACTIVITY_KIND_MEMSET
            WHERE graphNodeId > 0 ORDER BY start
        """):
            if node >> 32 == graph:
                nodes[node].append((start, end, "memset", 0, 0))
    return sorted(nodes.values(), key=lambda rows: rows[0][0])


def summarize(nodes):
    count = len(nodes[0])
    if count <= 48 or any(len(rows) != count for rows in nodes):
        raise ValueError("Expected a warm-up and 48 complete replays.")
    names = [rows[0][2].lower() for rows in nodes]
    if not ("forward" in names[0] or "flash_fwd" in names[0]):
        raise ValueError("Expected a single forward kernel first.")
    if (len(names), names.count("memset")) not in {(4, 0), (7, 0), (8, 2)}:
        raise ValueError(f"Unexpected graph launches: {names}")

    times = []
    pauses = []
    previous_end = None
    for replay in zip(*nodes):
        start, split = replay[0][:2]
        end = max(row[1] for row in replay)
        if previous_end is not None:
            pauses.append(start - previous_end)
        # Adjacent kernels can overlap slightly in the trace. Assign the overlap to the forward pass.
        if min(row[0] for row in replay[1:]) < start or end <= split:
            raise ValueError("Expected the backward pass to follow the forward pass.")
        times.append((split - start, end - split, end - start))
        previous_end = end

    warm_up = (nodes[0][-48][0] - nodes[0][0][0]) / 1e9
    if warm_up < 0.99 or min(pauses) < 0:
        raise ValueError("Check warm-up duration and replay synchronization.")
    return {
        "median_us": dict(zip(("forward", "backward", "total"), [median(t) / 1000 for t in zip(*times[-40:])])),
        "warm_up_s": warm_up,
        "max_pause_us": max(pauses[-48:]) / 1000,
        "launches": [dict(name=rows[0][2], registers=rows[0][3], local_bytes=rows[0][4]) for rows in nodes],
        "replays_ns": times[-48:],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        result = summarize(read_graph(database))
    print(json.dumps(result, indent=2))
    if result["max_pause_us"] > 500:
        parser.error("A pause exceeded 0.5 ms. Repeat this process.")
