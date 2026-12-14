"""Check CUDA graph evidence independently of the replay mode requested by the test driver."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from megakernel_replay import activities, analyze, category, extract, phases


def fixture(db: sqlite3.Connection, native=False) -> str:
    """Build matching host observations and device intervals for ordinary and captured execution."""
    db.executescript("""
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD'), (2, 'CUDA_MEMCPY_KIND_DTOH'),
            (8, 'CUDA_MEMCPY_KIND_DTOD');
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId, returnValue, globalTid);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, streamId, correlationId, graphNodeId, shortName, gridX, gridY, gridZ,
            blockX, blockY, blockZ
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start, end, deviceId, streamId, correlationId, graphNodeId, copyKind, bytes, virtualAddress
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, streamId, correlationId, graphNodeId, bytes);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'input_fusion'), (2, 'ryft_kernel'), (3, 'ryft_cutile_kernel'),
            (4, 'cuGraphLaunch'), (5, 'cuGraphInstantiateWithFlags'), (6, 'cuGraphExecDestroy'),
            (7, 'cuMemAllocFromPoolAsync'), (8, 'cudaDeviceGetAttribute_v3020'), (9, 'private process data');
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1, 4, 1, 5, 0, 4096), (5, 7, 2, 8, 0, 4096),
            (100000, 100003, 3, 6, 0, 4096);
    """)
    mode = "native" if native else "triton"
    names = ("uncaptured", "segmented", "whole", "replacement") if native else ("validation", "warmup", "measured")
    lines = [f"replay_mode {mode} replay"]
    correlation = 10
    for phase, name in enumerate(names):
        start = 20000 * phase + 100
        size = 1028 + 4 * phase
        calls = 20 if native else 32 if name == "measured" else 4
        lines.append(f"replay_begin {mode} {name} {size} {calls}")
        transfers = [(start, 2, size), (start + 10000, 2, size)]
        for i in range(calls):
            step = start + 100 + i * 200
            graph = name != "uncaptured"
            if graph:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, 4, 0, 4096)",
                           (step - 2, step + 1, correlation))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, 7, 0, 4096)",
                       (step - 10, step - 5, correlation + 1))
            for index, (symbol, grid) in enumerate([(3, 4), (3, 2)] if native else [(1, 7), (2, 16)]):
                node = graph and (index == 0 or name in ("whole", "replacement"))
                db.execute("""
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, ?, ?, ?, ?, 1, 1, 128, 1, 1)
                """, (step + 15 * index, step + 25 + 15 * index, correlation if node else correlation + 2,
                      index + 1 if node else None, symbol, grid))
            if native:
                if i < 17:
                    transfers.append((step - 20, 1, 16))
                if i < 17 or i == 19:
                    transfers.append((step + 60, 2, 2048))
            elif name == "validation":
                transfers.extend((step + offset, 2, size) for offset, size in [(60, 131072), (70, 131072), (80, 16384)])
            correlation += 3
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?+5, 0, 1, 0, NULL, ?, ?, 65536)",
                       [(t, t, kind, length) for t, kind, length in transfers])
        lines.append(f"replay_end {mode} {name}")
        lines.append(f"replay_ns {mode} {name} {list(range(100, 100 + (16 if native else calls)))}")
    lines.append("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s")
    return "\n".join(lines)


class ReplayTest(unittest.TestCase):
    """Validate markers, actual CUDA execution and resource accounting."""

    def test_phases(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db)
        mode, request, windows = phases(text)
        self.assertEqual((mode, request), ("triton", "replay"))
        self.assertEqual([w.calls for w in windows], [4, 4, 32])
        for before, after in [("1036 32", "1036 31"), ("[100, 101", "[0, 101"), ("replay_end", "missing")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                phases(text.replace(before, after))

    def test_category(self):
        self.assertEqual(category("cudaGraphLaunch_v10000"), "launch")
        self.assertEqual(category("cuStreamBeginCapture_v2_ptsz"), "capture_begin")
        self.assertEqual(category("cuGraphInstantiateWithParams"), "instantiate")
        self.assertEqual(category("cudaGraphExecDestroy"), "exec_destroy")
        self.assertEqual(category("cuGraphExecKernelNodeSetParams_v2"), "update")
        self.assertEqual(category("cuMemAllocFromPoolAsync"), "allocate")
        self.assertEqual(category("cudaFreeHost"), "")

    def test_extract(self):
        with tempfile.TemporaryDirectory() as temporary, closing(sqlite3.connect(":memory:", uri=True)) as db:
            path = Path(temporary) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as source:
                text = fixture(source)
                source.commit()
            extract(db, path)
            self.assertNotIn("private process data", [r[0] for r in db.execute("SELECT value FROM StringIds")])
            self.assertNotIn("globalTid", [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")])
            copy_fields = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")]
            self.assertNotIn("virtualAddress", copy_fields)
            self.assertEqual(len(activities(db)[0]), 82)
            self.assertEqual(analyze(db, text)[0][-1]["verified_launches"], 32)

    def test_extract_submission_threads(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as source:
                fixture(source)
                source.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=0x34000029")
                source.commit()
            for name in ("reduced", "reread"):
                with closing(sqlite3.connect(":memory:", uri=True)) as db:
                    extract(db, path, requests=True)
                    links = list(db.execute("SELECT correlation,tid FROM RequestAPI ORDER BY start"))
                    self.assertEqual(len(links), 40)
                    self.assertEqual(links[0], (10, 41))
                    self.assertEqual(links[-1], (127, 41))
                    path = Path(temporary) / name
                    path.write_bytes(db.serialize())

    def test_preparation(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db) + "\nreplay_retained triton measured 256 bytes 16 addresses\nreplay_drain_ns triton 7"
            first = list(range(100, 104))
            flags = "--xla_gpu_enable_command_buffer=FUSION --xla_gpu_graph_min_graph_size=1"
            costs = dict(policy="segmented", flags=flags, compile_ns=200, placement_ns=50,
                         argument_ns=list(range(40)), first_ns=first, warmup_ns=first,
                         steady_ns=list(range(100, 132)), drain_ns=7, retained_bytes=256)
            log = text + "\nreplay_cost triton " + json.dumps(costs)
            profiled = analyze(db, log)[0]
            host = analyze(None, log)[0]
        self.assertEqual([r["observed"] for r in host], ["unprofiled"] * 4)
        self.assertEqual(profiled[-1]["observed"], "segmented")
        for rows in (host, profiled):
            self.assertEqual(rows[0]["compile_ns"], 200)
            self.assertEqual(rows[0]["placement_ns"], 50)
            self.assertEqual(rows[1]["argument_ns"], 6)
            self.assertEqual(rows[2]["argument_ns"], 22)
            self.assertEqual(rows[-1]["argument_ns"], sum(range(8, 40)))
            self.assertEqual([rows[-1][f"bound_p{p}_ns"] for p in (50, 95, 99)], [138, 168, 170])
        for field, change, error in [
            ("compile_ns", -1, "invalid replay compile_ns"),
            ("flags", "--xla_gpu_enable_command_buffer=", "inconsistent replay policy"),
            ("policy", "uncaptured", "inconsistent replay policy"),
            ("argument_ns", [1] * 39, "argument timings"),
            ("drain_ns", 3, "retention or drain"),
            ("steady_ns", [3] * 32, "inconsistent replay steady_ns"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                analyze(None, text + "\nreplay_cost triton " + json.dumps({**costs, field: change}))

    def test_analyze(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db) + "\nreplay_scratch triton 32\nreplay_retained triton measured 256 bytes 16 addresses"
            rows, api, kernels = analyze(db, text)
        total, validation, warmup, measured = rows
        self.assertEqual((total["instantiate_calls"], total["exec_destroy_calls"]), (1, 1))
        self.assertEqual((validation["dtoh_bytes"], warmup["dtoh_bytes"]), (1114112, 0))
        self.assertEqual((measured["observed"], measured["order"]), ("segmented", "Xr"))
        self.assertEqual((measured["kernel_nodes"], measured["verified_launches"]), (32, 32))
        self.assertEqual((measured["host_p50_ns"], measured["host_p95_ns"]), (115.5, 130))
        self.assertEqual((measured["active_ns"], measured["idle_ns"]), (1280, 8715))
        self.assertEqual((measured["kernel_p50_ns"], measured["span_p50_ns"]), (40, 40))
        self.assertEqual((measured["scratch_bytes"], measured["retained_bytes"]), (32, 256))
        self.assertEqual((measured["allocate_calls"], measured["allocate_ns"]), (32, 160))
        self.assertEqual(api[-1]["phase"], "outside")
        self.assertEqual((kernels[-2]["call"], kernels[-2]["graph_node_id"]), (31, 1))

    def test_analyze_native(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db, native=True) + (
                "\nnative_graph phase=replacement generation=1 capture_ns=2300 free_before=512 free_after=128 "
                "binding_bytes=64 artifact_bytes=16"
            )
            rows, _, _ = analyze(db, text)
        self.assertEqual([row["observed"] for row in rows[1:]], ["uncaptured", "segmented", "whole", "whole"])
        self.assertEqual([row["explicit_nodes"] for row in rows[1:]], [0, 20, 40, 40])
        self.assertEqual((rows[-1]["calls"], rows[-1]["samples"]), (20, 16))
        self.assertEqual((rows[-1]["htod_bytes"], rows[-1]["dtoh_bytes"]), (272, 36864))
        self.assertEqual((rows[-1]["capture_ns"], rows[-1]["device_free_decrease_bytes"]), (2300, 384))

    def test_analyze_capture(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db)
            db.executescript("""
                INSERT INTO StringIds VALUES
                    (10, 'cuStreamBeginCapture'), (11, 'cuStreamEndCapture'), (12, 'cuCtxSynchronize');
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (110, 120, 4, 10, 0, 4096),
                    (132, 135, 5, 12, 0, 4096), (140, 143, 6, 7, 0, 4096), (150, 170, 7, 11, 0, 4096);
            """)
            _, validation, _, measured = analyze(db, text)[0]
            self.assertEqual(validation["capture_span_ns"], 60)
            self.assertEqual(validation["capture_allocations"], 1)
            self.assertEqual(validation["capture_context_syncs"], 1)
            self.assertIsNone(measured["capture_span_ns"])

    def test_analyze_no_evidence(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db)
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET returnValue = 1 WHERE nameId = 4")
            self.assertEqual(analyze(db, text)[0][-1]["observed"], "failed_replay")
            db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE nameId = 4")
            self.assertEqual(analyze(db, text)[0][-1]["observed"], "unverified_replay")
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId = NULL")
            self.assertEqual(analyze(db, text)[0][-1]["observed"], "zero_replay")
            self.assertEqual(analyze(db, text.replace("triton replay", "triton control"))[0][-1]["observed"],
                             "uncaptured")
            with self.assertWarnsRegex(UserWarning, "unsuccessful test"):
                rows, _, _ = analyze(db, text.replace("ok. 1 passed", "FAILED. 0 passed"))
            self.assertEqual([row["observed"] for row in rows], ["failed_test"])

    def test_analyze_segmented(self):
        with closing(sqlite3.connect(":memory:")) as db:
            text = fixture(db)
            # A separate ordinary graph follows the explicit attention call on the same stream.
            db.executescript("""
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME
                SELECT start+50, end+50, correlationId+1000, nameId, returnValue, globalTid
                FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE nameId=4;
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                SELECT start+50, end+30, deviceId, streamId, correlationId+1000, 3, shortName, gridX, gridY,
                       gridZ, blockX, blockY, blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName=1;
            """)
            measured = analyze(db, text)[0][-1]
            self.assertEqual((measured["observed"], measured["order"]), ("segmented", "XrX"))
            self.assertEqual((measured["verified_launches"], measured["explicit_nodes"]), (64, 0))
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=correlationId-2 WHERE shortName=2")
            self.assertEqual(analyze(db, text)[0][-1]["observed"], "unverified_replay")

    def test_analyze_invalid(self):
        for change, error in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes=1036", "markers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=9 WHERE shortName=2", "explicit kernels"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=40200", "incomplete kernel"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=100 WHERE bytes=16384", "validation outputs"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE start=40200", "single CUDA device"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                text = fixture(db)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, error):
                    analyze(db, text)


if __name__ == "__main__":
    unittest.main()
