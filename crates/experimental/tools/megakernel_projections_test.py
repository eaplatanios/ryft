"""Verify reconstruction of attention and projection comparison logs and CUDA traces."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_projections import attach, cases, report

LABEL = "Triton r1g1s2n3p16h17"
NAMES = ["xla", "guarded", "bounded", "fused", "projected"]
CYCLE = [[(i + j) % 5 for j in (0, 1, 4, 2, 3)] for i in range(5)]
CYCLE += [order[::-1] for order in CYCLE]


def log(reverse=False) -> str:
    """One filtered workload, with a partial second page and a masked output tile."""
    key = f"{LABEL} skewed"
    cycle = [row[::-1] for row in CYCLE] if reverse else CYCLE
    lines = []
    for name in NAMES:
        lines.append(f"projection_config {LABEL} {name}")
        lines.append(f"{name} compiled memory Ok(ExecutableMemoryStatistics {{ device_temporary_size_in_bytes: 123 }})")
        lines.append(f"Triton {name} staged 20ns, lowered 1.001µs, compiled 1.2s, "
                     "serialized and reloaded 34 bytes in 5ms")
    lines += [
        f"projection_lengths {key} [48, 45]",
        f"projection_begin {key} 40 20 {json.dumps(NAMES)}",
        f"projection_order {key} {cycle}",
        f"projection_marker {key} 1028 [0, 2, 2, 1, 2]",
    ]
    for phase in ("before", "after"):
        for name in NAMES:
            lines.append(f"projection_validate {key} {phase} {name} 34")
    lines.append(f"projection_end {key}")
    for index, name in enumerate(NAMES):
        lines.append(f"projection_ns {key} {name} {[1000 + 100 * index + i for i in range(40)]}")
    lines.append("projection_series 1")
    lines.append("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s")
    return "\n".join(lines)


def trace(db: sqlite3.Connection) -> None:
    """The ordinary launch pair overlaps. One custom program includes a device copy and an XLA projection."""
    db.executescript("""
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (2, 'CUDA_MEMCPY_KIND_DTOH'), (8, 'CUDA_MEMCPY_KIND_DTOD');
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
            (10, 20, 2, 1028), (600, 610, 2, 1028), (31000, 31010, 2, 1028), (32000, 32010, 2, 1028);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'ordinary_fusion'), (2, 'ryft_kernel'), (3, 'gemm');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ,
            registersPerThread, staticSharedMemory, dynamicSharedMemory, localMemoryPerThread
        );
    """)
    launches = [[(1, 3), (3, 5)], [(2, 2), (2, 4), (3, 5)], [(2, 2), (2, 4), (3, 5)],
                [(2, 1), (3, 5)], [(2, 2), (2, 2)]]
    for start, rounds in [(100, [range(5)]), (700, CYCLE * 6), (31100, [range(5)])]:
        for order in rounds:
            for candidate in order:
                for index, (symbol, grid) in enumerate(launches[candidate]):
                    first = start + index * (15 if candidate else 5)
                    end = first + (12 if start < 10700 else 10)
                    db.execute("""
                        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, ?, ?, 1, 1, 128, 1, 1, ?, 0, 512, 8)
                    """, (first, end, symbol, grid, 100 + candidate))
                if candidate == 2:
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 8, 32)", (start + 45, start + 50))
                if start < 600 or start >= 31100:
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 2, 34)", (start + 80, start + 90))
                start += 100


class ProjectionTest(unittest.TestCase):
    """Keep warmup, validation and resident execution boundaries distinct."""

    def test_cases(self):
        case, = cases(log())
        self.assertEqual(case.key, dict(
            backend="Triton", shape="r1g1s2n3p16h17", pattern="skewed", live_splits=2, live_pages=6, tokens=93,
            weight_bytes=17408, table_bytes=24, lengths_bytes=8, output_bytes=34,
        ))
        self.assertEqual(len(case.calls), 300)
        self.assertIsNone(case.calls[99]["host_ns"])
        self.assertEqual(case.calls[100], dict(**case.key, variant="xla", round=0, position=0, host_ns=1000))
        self.assertEqual(case.calls[102], dict(**case.key, variant="projected", round=0, position=2, host_ns=1400))
        self.assertEqual(cases(log(reverse=True))[0].calls[100]["variant"], "fused")

    def test_cases_invalid(self):
        for old, new, error in [
            ("0 failed", "1 failed", "successful projection"),
            ("projection_end", "missing_end", "measurement boundaries"),
            ("[48, 45]", "[49, 0]", "split lengths"),
            (', "projected"]', ']', "incomplete candidate set"),
            ("[0, 1, 4, 2", "[0, 1, 1, 2", "balanced rounds"),
            ("1028", "1032", "marker or launch counts"),
            ("[0, 2, 2, 1, 2]", "[0, 2, 2, 1, 1]", "marker or launch counts"),
            ("after guarded 34", "after guarded 68", "output checks"),
            ("1000, 1001", "1000", "incomplete samples"),
            ("projection_series 1", "projection_series 2", "incomplete projection"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, error):
                cases(log().replace(old, new, 1))

    def test_report(self):
        series = cases(log())
        projected = report(log(), series)[-1]
        self.assertEqual(projected, dict(
            **series[0].key, variant="projected", samples=40, host_p50_ns=1419.5, host_p95_ns=1437,
            paired_host_minus_xla_p50_ns=400, partial_bytes=68, attention_passes=2, stage_ns=20,
            lower_ns=1001, compile_ns=1200000000, serialized_bytes=34, reload_ns=5000000, temporary_bytes=123,
        ))
        with self.assertRaisesRegex(ValueError, "missing compilation timings"):
            report(log().replace("Triton fused staged", "missing"), series)

    def test_attach(self):
        series = cases(log())
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db)
            resources = attach(db, series)
        self.assertEqual(len(resources), 12)
        self.assertEqual(resources[-1], dict(
            **series[0].key, variant="projected", launch=1, kernel="ryft_kernel", grid_x=2, grid_y=1, grid_z=1,
            block_x=128, block_y=1, block_z=1, registers_per_thread=104, static_shared_bytes=0,
            dynamic_shared_bytes=512, local_bytes_per_thread=8, kernel_p50_ns=10, d2d_copies=0, d2d_bytes=0,
        ))
        xla, _, bounded, _, _ = report(log(), series)
        self.assertEqual((xla["kernel_p50_ns"], xla["span_p50_ns"], xla["gap_p95_ns"]), (15, 15, 0))
        self.assertEqual((bounded["kernel_p50_ns"], bounded["span_p50_ns"], bounded["gap_p95_ns"]), (30, 40, 10))
        self.assertEqual((bounded["d2d_copies"], bounded["d2d_bytes"], bounded["d2d_p50_ns"]), (1, 32, 5))

    def test_attach_invalid(self):
        for change, error in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start = 600", "markers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=68 WHERE start=180", "transfers"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (752, 754, 1, 10)", "transfers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1 WHERE start=200", "explicit kernel or grid"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=1 WHERE start=500", "explicit kernel or grid"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET registersPerThread=7 WHERE start=700", "launch sequence"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=910 WHERE start=800", "call boundary"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE start=700", "inconsistent devices"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=9 WHERE start=31345", "sequence or copies"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=31100", "launch sequence"),
            ("UPDATE StringIds SET value='ryft_cutile_kernel' WHERE id=1", "uncorroborated ordinary"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                trace(db)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, error):
                    attach(db, cases(log()))

    def test_attach_foreign_symbol(self):
        # Two independent adapters agree on ordinary XLA's resource signatures despite one conflicting label.
        block, result = log().split("projection_series 1")
        second = block.replace("Triton", "CuTile").replace("1028 [0,", "1032 [0,")
        series = cases(block + second + "projection_series 2" + result)
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db)
            db.executescript("""
                INSERT INTO StringIds VALUES (4, 'ryft_cutile_kernel'), (5, 'ryft_kernel_mosaic_gpu_kernel');
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY
                SELECT start + 33000, end + 33000, copyKind, CASE bytes WHEN 1028 THEN 1032 ELSE bytes END
                FROM CUPTI_ACTIVITY_KIND_MEMCPY;
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                SELECT start + 33000, end + 33000, deviceId, CASE shortName WHEN 2 THEN 4 ELSE shortName END,
                       gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread, staticSharedMemory,
                       dynamicSharedMemory, localMemoryPerThread FROM CUPTI_ACTIVITY_KIND_KERNEL;
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=5 WHERE shortName=1 AND start<33000;
            """)
            with self.assertWarnsRegex(UserWarning, "foreign kernel name"):
                resources = attach(db, series)
            self.assertEqual(resources[0]["kernel"], "ryft_kernel_mosaic_gpu_kernel")
            self.assertEqual(resources[12]["kernel"], "ordinary_fusion")


if __name__ == "__main__":
    unittest.main()
