"""Verify rank-local CUDA activity in one profiled all-gather experiment."""

import re
import sqlite3

from collections import defaultdict
from contextlib import closing
from statistics import median


def windows(db, trial):
    """Bind complete NVTX intervals to this process, including backend, case order and sample number."""
    marked = list(db.execute("""
        SELECT coalesce(e.text, s.value), e.start, e.end
        FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId
        WHERE coalesce(e.text, s.value) LIKE 'ag/%' ORDER BY e.start
    """))

    expected = [(f"ag/{trial['trace_id']}/{name}/{i}", name, i)
                for i, order in enumerate(trial["order"]) for name in order]
    if not marked or [label for label, _, _ in marked] != [label for label, _, _ in expected]:
        raise ValueError("missing, stale or reordered NVTX ranges")

    previous = 0
    for (_, start, end), (_, name, index) in zip(marked, expected, strict=True):
        if end is None or start < previous or end - start < trial["elapsed_ns"][name][index]:
            raise ValueError("overlapping or truncated NVTX ranges")
        yield name, start, end
        previous = end


def intervals(name, kernels):
    """Check the receive dependency and measure activity intersections on a single rank."""
    collective = [k for k in kernels if re.search("nccl.*allgather", k[3], re.IGNORECASE)]
    products = [k for k in kernels if re.search("gemm|matmul|cutlass|nvjet", k[3], re.IGNORECASE)]
    tiled = name in ("serial", "overlap")
    if len(collective) != 1 or len(products) != (2 if tiled else 1) or len(kernels) != len(products) + 1:
        raise ValueError(f"unexpected CUDA launches for {name}: {[k[3] for k in kernels]}")
    ((start, end, stream, *_),) = collective

    compute = products[0][2]
    if any(k[2] != compute for k in products) or (name in ("serial", "overlap", "whole") and stream == compute):
        raise ValueError("unexpected stream assignment")
    if name in ("whole", "serial", "xla_split") and products[0][0] < end:
        raise ValueError(f"{name} product started before communication completed")
    if tiled and products[1][0] < end:
        raise ValueError("remote tile used before receipt")

    # Successive kernels in one stream can have slightly intersecting activity intervals. Report their union and
    # distinguish this effect from separate streams making progress at the same time.
    product_ns = sum(k[1] - k[0] for k in products)
    if tiled:
        product_ns -= max(0, min(products[0][1], products[1][1]) - products[1][0])
    intersection = max(0, min(end, products[0][1]) - max(start, products[0][0]))
    return dict(communication_stream=stream, compute_stream=compute, communication_ns=end - start,
                product_ns=product_ns, intersection_ns=intersection,
                cross_stream_ns=intersection if stream != compute else 0,
                span_ns=max(k[1] for k in kernels) - min(k[0] for k in kernels))


def validate(db, trial):
    """Reject profiles with extra work, missing participants or a changed tiled product schedule."""
    devices = db.execute("SELECT cudaId, uuid FROM TARGET_INFO_CUDA_DEVICE ORDER BY cudaId").fetchall()
    if devices != list(enumerate(trial["devices"])):
        raise ValueError("trace participants differ from the measured ranks")

    launches = list(db.execute("""
        SELECT k.deviceId, k.start, k.end, k.streamId, s.value,
               k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ, k.graphNodeId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName ORDER BY k.start
    """))
    transfers = []
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            transfers.extend(db.execute(f"SELECT start,end FROM {table}"))

    results = defaultdict(list)
    signatures = {}
    for name, start, end in windows(db, trial):
        active = [k for k in launches if k[1] < end and k[2] > start]
        if any(s < end and e > start for s, e in transfers):
            raise ValueError("unexpected CUDA transfer or fill in resident call")
        if any(k[-1] or not start <= k[1] < k[2] <= end or k[0] not in (0, 1) for k in active):
            raise ValueError("unexpected graph, device or activity crossing host boundary")

        for rank in range(2):
            kernels = [k[1:-1] for k in active if k[0] == rank]
            row = intervals(name, kernels)

            # Start order can differ under overlap. The same kernels must run with the same grids.
            key = "tiled" if name in ("serial", "overlap") else name
            signature = sorted(k[3:] for k in kernels)
            if signatures.setdefault(key, signature) != signature:
                raise ValueError(f"changed {key} kernels or launch dimensions")
            results[name].append(dict(rank=rank, **row))
    return results, signatures


def profile(path, trial):
    """Summarize device intervals only. Timed host trials are handled separately."""
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        results, kernels = validate(db, trial)
    summary = {}
    for name, rows in results.items():
        streams = sorted({(r["rank"], r["communication_stream"], r["compute_stream"]) for r in rows})
        overlap = sum(r["cross_stream_ns"] for r in rows) / sum(r["communication_ns"] for r in rows)
        times = {k: median(r[k] for r in rows) for k in rows[0] if k.endswith("_ns")}
        summary[name] = dict(rank_calls=len(rows), streams=streams, median_ns=times, cross_stream_fraction=overlap)
    return dict(kernels=kernels, cases=summary)
