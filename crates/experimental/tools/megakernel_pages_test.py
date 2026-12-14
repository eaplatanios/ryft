"""Validate host and CUDA evidence for independent cache pages against both whole-pool controls."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_pages import analyze, trials

MASKS = [1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 3] * 3


def log(reverse=False, asynchronous=False):
    """Three successful trials on a single adapter with the same 66 active rows."""
    modes = ["Paged", "Upload", "Readback"] if asynchronous else ["Direct", "Batched", "Paged"]
    if reverse:
        modes.reverse()
    lines = ["pages BF16[2, 32, 128] maximum absolute error 0"]
    for mode in modes:
        lines.append("pages " + json.dumps(dict(
            backend="CuTile", mode=mode, reverse=reverse, masks=MASKS, elapsed_ns=5000,
            pack_ns=[0] * 39 if mode == "Direct" else [2] * 39, upload_ns=[5] * 39, dispatch_ns=[10] * 39,
            wait_ns=[20] * 39, commit_ns=[10] * 39, step_ns=list(range(60, 99)),
            scratch_bytes=[128, 256] if asynchronous or mode == "Paged" else [512], startup_ns=6000,
            validation_pending_uploads=0 if mode == "Paged" else 19, validation_pending_calls=33,
        )))
    return "\n".join([*lines, "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"])


def trace(db, asynchronous=False):
    """Each tick has one ordinary fusion, two copies and the explicit launches of the selected policy."""
    db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId, returnValue);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, streamId, correlationId, graphNodeId, shortName, gridX, gridY, gridZ,
            blockX, blockY, blockZ
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start, end, deviceId, streamId, correlationId, graphNodeId, copyKind, bytes
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, streamId, correlationId, graphNodeId, bytes);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'fusion'), (2, 'ryft_cutile_kernel'), (3, 'ryft_kernel'), (4, 'cuGraphLaunch');
    """)
    sizes_by_mode = [[24592]] * 3 if asynchronous else [[4096, 4096, 16, 16, 16384, 32, 16], [24656], [24592]]
    for i, sizes in enumerate(sizes_by_mode):
        paged = asynchronous or i == 2
        base = i * 5000
        transfers = [(base, 2, 1308), (base + 4000, 2, 1308)]
        for tick, mask in enumerate(MASKS):
            start = base + 100 + 100 * tick
            transfers.extend((start + index, 1, size) for index, size in enumerate(sizes))
            if tick in (12, 25):
                transfers.append((start + 20, 1, 64))
            if tick % 13 != 8:
                transfers.append((start + 40, 2, 16384))
            transfers.extend((start + offset, 8, 32768 if paged else 131072) for offset in (15, 16))
            grids = [8, 8] if mask == 3 else [8]
            for index, grid in enumerate([1] + (grids if paged else [32, 16])):
                time = start + 10 * (index + 1)
                db.execute("""
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, 0, NULL, ?, ?, 1, 1, 128, 1, 1)
                """, (time, time + 5, 2 if index else 1, grid))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 1, 0, NULL, ?, ?)",
                       [(time, time + 1, kind, size) for time, kind, size in transfers])


class PagesTest(unittest.TestCase):
    """Check every comparison before reporting individual samples."""

    def test_trials(self):
        self.assertEqual([r["mode"] for r in trials(log())], ["Direct", "Batched", "Paged"])
        self.assertEqual([r["mode"] for r in trials(log(True))], ["Paged", "Batched", "Direct"])
        for before, after in [
            ("1 passed", "0 passed"), ("Direct", "Paged"), ("CuTile", "Mosaic"), ("false", "true"),
            ('"masks": [1', '"masks": [2'), ('"masks": [1', '"masks": [3'),
            ('"step_ns": [60, ', '"step_ns": ['), ('"upload_ns": [5', '"upload_ns": [-5'),
            ('"scratch_bytes": [512]', '"scratch_bytes": []'),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                trials(log().replace(before, after, 1))
        with self.assertRaises(ValueError):
            trials(log() + log())

    def test_trials_asynchronous(self):
        forward = log(asynchronous=True)
        reverse = log(reverse=True, asynchronous=True)
        self.assertEqual([r["mode"] for r in trials(forward)], ["Paged", "Upload", "Readback"])
        self.assertEqual([r["mode"] for r in trials(reverse)], ["Readback", "Upload", "Paged"])
        rows, _ = analyze(trials(forward))
        self.assertEqual([r["validation_pending_uploads"] for r in rows], [0, 19, 19])
        for field, before, after in [
            ("validation_pending_uploads", 0, 1), ("validation_pending_calls", 33, 40), ("startup_ns", 6000, 6100),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                trials(forward.replace(f'"{field}": {before}', f'"{field}": {after}', 1))
        with self.assertRaisesRegex(ValueError, "unexpected page policy"):
            trials(forward.replace("Upload", "Batched"))
        with self.assertRaisesRegex(ValueError, "inconsistent page policy"):
            trials(forward.split("test result:")[0].replace("CuTile", "Triton") + log())

    def test_analyze(self):
        text = log()
        second = text.split("test result:")[0].replace("CuTile", "Triton")
        rows, samples = analyze(trials(second + text))
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(samples), 234)
        self.assertEqual([r["maximum_scratch_bytes"] for r in rows[:3]], [512, 512, 256])
        self.assertEqual((rows[0]["pack_ns"], rows[1]["pack_ns"]), (0, 78))
        self.assertEqual((rows[0]["step_p50_ns"], rows[0]["step_p95_ns"], rows[0]["step_p99_ns"]), (79, 97, 98))
        self.assertEqual((samples[-1]["backend"], samples[-1]["tick"], samples[-1]["step_ns"]), ("CuTile", 38, 98))
        self.assertNotIn("kernel_ns", rows[0])

    def test_analyze_trace(self):
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db)
            rows, steps = analyze(trials(log()), db)
        direct, batched, paged = rows
        self.assertEqual([r["htod_count"] for r in rows], [275, 41, 41])
        self.assertEqual([r["htod_bytes"] for r in rows], [961712, 961712, 959216])
        self.assertEqual([r["dtoh_bytes"] for r in rows], [36 * 16384] * 3)
        self.assertEqual([r["launches"] for r in rows], [117, 117, 105])
        self.assertEqual((direct["full_pool_copies"], batched["dtod_bytes"]), (78, 78 * 131072))
        self.assertEqual(json.loads(paged["dtod_sizes"]), {"32768": 78})
        self.assertEqual(json.loads(paged["kernel_choices"])["ryft_cutile_kernel[8,1,1]"], 66)
        self.assertEqual((direct["kernel_ns"], direct["kernel_gap_ns"]), (585, 390))
        # Both weight uploads overlap a kernel interval and must not reduce uncovered time twice.
        self.assertEqual(direct["uncovered_ns"], 3999 - 585 - 273 - 36 - 78)
        self.assertEqual((steps[8]["dtoh_count"], steps[12]["htod_count"]), (0, 8))
        self.assertEqual(steps[0]["upload_to_kernel_ns"], 9)

    def test_analyze_asynchronous(self):
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, asynchronous=True)
            # The first copy overlaps a kernel for two ticks. The second starts and ends in an idle gap.
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=10123,end=10128 WHERE start=10140")
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=10226,end=10228 WHERE start=10240")
            rows, steps = analyze(trials(log(asynchronous=True)), db)
        self.assertEqual([r["launches"] for r in rows], [105, 105, 105])
        self.assertEqual([r["htod_bytes"] for r in rows], [959216] * 3)
        self.assertEqual([r["upload_to_kernel_ns"] for r in rows], [351] * 3)
        self.assertEqual([r["kernel_to_readback_ns"] for r in rows], [270, 270, 239])
        self.assertEqual([r["readback_overlap_steps"] for r in rows], [0, 0, 1])
        self.assertEqual((rows[2]["readback_overlap_ns"], rows[2]["readback_overlap_p99_ns"]), (2, 2))
        self.assertEqual(rows[2]["kernel_to_readback_p50_ns"], 5)
        first, second = steps[78:80]
        self.assertEqual((first["kernel_to_readback_ns"], first["readback_overlap_ns"]), (-2, 2))
        self.assertEqual((second["kernel_to_readback_ns"], second["readback_overlap_ns"]), (-9, 0))
        self.assertIsNone(steps[86]["kernel_to_readback_ns"])
        self.assertIsNone(steps[86]["readback_overlap_ns"])

    def test_analyze_invalid_asynchronous(self):
        for change, error in [
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=123,end=128 WHERE start=140", "premature output"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=5123,end=5128 WHERE start=5140", "premature output"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=10101,end=10102 WHERE start=10140", "premature output"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=131072 WHERE start=5115", "full pool copy"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=32 WHERE start=10120", "kernel choice"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                trace(db, asynchronous=True)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, error):
                    analyze(trials(log(asynchronous=True)), db)

    def test_analyze_invalid_trace(self):
        for change, error in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=0", "markers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=1 WHERE start=5100", "weight transfers"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes=64", "weight transfers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=940,end=941 WHERE start=140", "delivery transfers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=131072 WHERE start=10115", "full pool copy"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE start=120", "uncaptured kernels"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (105, 106, 7, 4, 0)", "graph launch"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET graphNodeId=7 WHERE start=115", "graph transfer"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=120 WHERE start=106", "incomplete input upload"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=32 WHERE start=10120", "kernel choice"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=3 WHERE start=120", "kernel choice"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=201 WHERE start=120", "crosses step"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=4001 WHERE start=120", "crosses page marker"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                trace(db)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, error):
                    analyze(trials(log()), db)


if __name__ == "__main__":
    unittest.main()
