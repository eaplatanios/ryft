"""Check reconstruction of resident attention calls and attribution of device resources."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_sweep import attach, cases, summary

NAMES = ["xla", "single", "guarded", "bounded", "sequential", "fused"]
ORDERS = [[(start + offset) % 6 for offset in [0, 1, 5, 2, 4, 3]] for start in range(6)]


def log() -> str:
    """One series with two warmup cycles and six measured cycles."""
    key = "Triton r1g8s2n2p16 skewed"
    lines = [
        f"sweep_lengths {key} [32, 1]",
        f"sweep_begin {key} 36 12 {json.dumps(NAMES)}",
        f"sweep_order {key} {ORDERS}",
        f"sweep_marker {key} 1028 [0, 1, 2, 2, 2, 1]",
        f"sweep_end {key}",
    ]
    for index, name in enumerate(NAMES):
        values = [1000 + index * 100 + i for i in range(36)]
        lines.append(f"sweep_ns {key} {name} {values}")
    lines.append("sweep_series 1")
    lines.append("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s")
    return "\n".join(lines)


def trace(db: sqlite3.Connection) -> None:
    """A matching trace with two overlapping ordinary kernels and disjoint custom launches."""
    db.executescript("""
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (2, 'CUDA_MEMCPY_KIND_DTOH'), (8, 'CUDA_MEMCPY_KIND_DTOD');
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10, 20, 2, 1028), (30, 40, 8, 16), (30000, 30010, 2, 1028);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'ordinary_fusion'), (2, 'ryft_kernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ,
            registersPerThread, staticSharedMemory, dynamicSharedMemory, localMemoryPerThread
        );
    """)
    grids = [[1, 2], [8], [16, 32], [16, 32], [8, 32], [8]]
    start = 100
    for order in ORDERS * 8:
        for candidate in order:
            for launch, grid in enumerate(grids[candidate]):
                # Longer warmups make accidental inclusion observable. The block shape and compiled
                # resources stay unchanged through the measurement boundary.
                first = start + launch * (16 if candidate else 5)
                end = first + (12 if start < 7300 else 10)
                db.execute("""
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, ?, ?, 1, 1, 128, 1, 1, ?, 1024, 512, 8)
                """, (first, end, 2 if candidate else 1, grid, 100 + candidate))
            start += 100


class SweepTest(unittest.TestCase):
    """Validate timing boundaries before interpreting a comparison."""

    def test_cases(self):
        case, = cases(log())
        self.assertEqual(case.key, dict(
            backend="Triton", shape="r1g8s2n2p16", pattern="skewed", live_splits=2, live_pages=3, tokens=33,
        ))
        self.assertEqual(len(case.calls), 288)
        self.assertEqual(case.calls[71]["round"], -1)
        self.assertIsNone(case.calls[71]["host_ns"])
        self.assertEqual(case.calls[72], dict(**case.key, variant="xla", round=0, position=0, host_ns=1000))
        self.assertEqual(case.calls[80], dict(**case.key, variant="xla", round=1, position=2, host_ns=1001))

    def test_cases_reversed(self):
        block, result = log().split("sweep_series 1")
        second = block.replace("1028 [0,", "1032 [0,").replace("Triton", "CuTile")
        second = second.replace(str(ORDERS), str([order[::-1] for order in ORDERS]))
        first, second = cases(block + second + "sweep_series 2" + result)
        self.assertEqual(first.calls[72]["variant"], "xla")
        self.assertEqual(second.calls[72]["variant"], "bounded")
        self.assertEqual(second.calls[77]["variant"], "xla")
        self.assertEqual(second.marker_bytes, 1032)

    def test_cases_invalid(self):
        for old, new, error in [
            ("0 failed", "1 failed", "successful sweep"),
            ("sweep_end", "missing_end", "measurement boundaries"),
            ("[32, 1]", "[33, 0]", "split lengths"),
            ("[0, 1, 5, 2", "[0, 1, 1, 2", "balanced rounds"),
            ("1028", "1032", "marker or launch counts"),
            ("[0, 1, 2, 2", "[0, 1, 1, 2", "marker or launch counts"),
            ("1000, 1001", "1000", "incomplete samples"),
            ("sweep_series 1", "sweep_series 2", "incomplete sweep"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, error):
                cases(log().replace(old, new, 1))

    def test_attach(self):
        series = cases(log())
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db)
            resources = attach(db, series)
        self.assertEqual(len(resources), 10)
        self.assertEqual(resources[2], dict(
            **series[0].key, variant="single", launch=0, kernel="ryft_kernel", grid_x=8, grid_y=1, grid_z=1,
            block_x=128, block_y=1, block_z=1, registers_per_thread=101, static_shared_bytes=1024,
            dynamic_shared_bytes=512, local_bytes_per_thread=8, kernel_p50_ns=10, series_d2d_copies=1,
            series_d2d_bytes=16,
        ))
        self.assertEqual(series[0].calls[72]["kernel_ns"], 15)
        self.assertEqual(series[0].calls[72]["gap_ns"], 0)
        self.assertEqual(series[0].calls[77]["kernel_ns"], 20)
        self.assertEqual(series[0].calls[77]["gap_ns"], 6)
        self.assertEqual(summary(series)[3]["span_p50_ns"], 26)

    def test_attach_invalid(self):
        for statement, error in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start = 10", "readbacks"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET copyKind = 1 WHERE copyKind = 8", "host transfers"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start = 100", "kernel count"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX = 16 WHERE start = 200", "custom kernel or grid"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName = 2 WHERE start = 100", "ordinary kernel"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end = 201 WHERE start = 100", "call boundary"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET registersPerThread = 8 WHERE start = 7300", "kernel changed"),
        ]:
            with self.subTest(statement=statement), closing(sqlite3.connect(":memory:")) as db:
                trace(db)
                db.execute(statement)
                with self.assertRaisesRegex(ValueError, error):
                    attach(db, cases(log()))

    def test_attach_foreign_name_requires_independent_confirmation(self):
        block, result = log().split("sweep_series 1")
        second = block.replace("1028 [0,", "1032 [0,").replace("Triton", "CuTile")
        series = cases(block + second + "sweep_series 2" + result)
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db)
            # Replicate the ordinary control on a second adapter. Only the second ordinary launch reports
            # the other adapter's entry point. Keep the explicit cuTile calls correctly labeled.
            db.executescript("""
                INSERT INTO StringIds VALUES (3, 'ryft_cutile_kernel');
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (40010, 40020, 2, 1032), (70000, 70010, 2, 1032);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                    SELECT start + 40000, end + 40000, deviceId,
                           CASE WHEN shortName = 2 THEN 3 WHEN gridX = 2 THEN 2 ELSE 1 END,
                           gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread, staticSharedMemory,
                           dynamicSharedMemory, localMemoryPerThread
                    FROM CUPTI_ACTIVITY_KIND_KERNEL;
            """)
            with self.assertWarnsRegex(UserWarning, "foreign kernel name in ordinary XLA for CuTile"):
                resources = attach(db, series)
            self.assertEqual(resources[11]["variant"], "xla")
            self.assertEqual(resources[11]["kernel"], "ryft_kernel")
            with self.assertRaisesRegex(ValueError, "uncorroborated ordinary kernel sequence"):
                attach(db, series[1:])
            # Even a change to a different launch in the same ordinary program invalidates the match.
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET registersPerThread = 8 WHERE start > 40000 AND gridX = 1")
            with self.assertRaisesRegex(ValueError, "uncorroborated ordinary kernel sequence"):
                attach(db, series)

    def test_summary(self):
        series = cases(log())
        self.assertEqual(summary(series)[1], dict(
            **series[0].key, variant="single", samples=36, host_p50_ns=1117.5, host_p95_ns=1134,
            paired_host_minus_xla_p50_ns=100,
        ))

    def test_summary_paired(self):
        # Rotating one vector changes the paired differences while preserving the two marginal medians.
        times = list(range(1100, 1136))
        series = cases(log().replace(str(times), str(times[-1:] + times[:-1])))
        self.assertEqual(summary(series)[1]["paired_host_minus_xla_p50_ns"], 99)


if __name__ == "__main__":
    unittest.main()
