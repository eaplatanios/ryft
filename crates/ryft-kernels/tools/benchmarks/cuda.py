"""Read just the launches and transfers needed for the CUDA workload checks."""

import sqlite3

from pathlib import Path

ENTRIES = {"Triton": "ryft_kernel", "CuTile": "ryft_cutile_kernel", "Mosaic": "ryft_kernel_mosaic_gpu_kernel"}
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
FIELDS = "start,end,deviceId,streamId,correlationId,graphNodeId"


def extract(db: sqlite3.Connection, source: Path, *, invocations: bool = False) -> None:
    """Build a minimal re-readable trace. Exclude process information, addresses and unrelated strings."""
    db.execute("ATTACH DATABASE ? AS raw", (source.resolve().as_uri() + "?mode=ro",))
    tables = {r[0] for r in db.execute("SELECT name FROM raw.sqlite_master WHERE type='table'")}
    if not tables.intersection(API_TABLES):
        raise ValueError("missing CUDA API trace")
    if invocations:
        # Retain only thread equality. Compiler workers can issue the same kernels as a measured call.
        driver = next(table for table in reversed(API_TABLES) if table in tables)
        db.execute("CREATE TABLE Devices AS SELECT cudaId, uuid FROM raw.TARGET_INFO_CUDA_DEVICE")
        db.execute(f"""
            CREATE TABLE DriverCalls AS
            SELECT a.start, a.end, dense_rank() OVER (ORDER BY a.globalTid) AS thread,
                   a.correlationId, a.returnValue, s.value AS name,
                   k.registersPerThread AS registers, k.staticSharedMemory + k.dynamicSharedMemory AS shared
            FROM raw.{driver} a JOIN raw.StringIds s ON a.nameId = s.id
            LEFT JOIN raw.CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId)
            WHERE a.globalTid IS NOT NULL AND (s.value LIKE 'cuLaunchKernel%' OR s.value LIKE 'cuLaunchHostFunc%')
        """)

    symbols = []
    for table in API_TABLES:
        if table in tables:
            db.execute(f"""
                CREATE TABLE {table} AS
                SELECT a.start, a.end, a.correlationId, a.nameId, a.returnValue FROM raw.{table} a
                JOIN raw.StringIds s ON a.nameId = s.id
                WHERE s.value LIKE 'cuGraphLaunch%' OR s.value LIKE 'cudaGraphLaunch%'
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
                WHERE s.value LIKE 'cuGraphLaunch%' OR s.value LIKE 'cudaGraphLaunch%'
            """):
                api.append(dict(row))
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
