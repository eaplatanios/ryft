"""Exercise matrix scaling measurements with synthetic launch order and resource data."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_matrix import attach, trials


def records(tiles=4, reverse=False):
    """Use distinct host timings in each schedule and an extra control for the longer reduction."""
    names = ["direct", "single", "drained", "partial"]
    if tiles > 4:
        names.append("window")
    rows = [dict(tiles=tiles, batches=64, variant=name, window=min(tiles, 4), stages=2, depth=1,
                 instructions=100, module_bytes=300, shared_bytes=384 + i * 256, artifact_bytes=1200,
                 compile_ns=200, reload_ns=30, temporary_bytes=0, reverse=reverse,
                 host_ns=list(range(100 * i + 32, 100 * i, -1))) for i, name in enumerate(names)]
    return rows[::-1] if reverse else rows


def log(rows):
    """Interleave a successful set of results with compiler messages."""
    return "\n".join([*("info\n" + ("matrix_limit " if "required" in r else "matrix_scale ") + json.dumps(r)
                        for r in rows),
                      "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"])


def limited(reverse=False):
    """Only the four-tile window fits when the full reduction exceeds the shared-memory budget."""
    finite = [dict(tiles=32, batches=64, variant=row["variant"], reverse=reverse, required=53248, maximum=49152)
              for row in records(32, reverse) if row["variant"] != "window"]
    return finite + [dict(records(32)[4], reverse=reverse)]


def trace(db, groups):
    """Launch each variant once per round, rotating the list after each round and resetting for validation."""
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES(1, 'ryft_kernel_mosaic_gpu_kernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, gridX, gridY, gridZ, shortName, graphNodeId,
                                               registersPerThread, staticSharedMemory, dynamicSharedMemory);
    """)
    launches = []
    for rows in groups:
        order = list(range(len(rows)))
        for step in range(39):
            for i in order:
                duration = 900 if step < 5 or step >= 37 else i * 100 + step
                start = 1000 * len(launches)
                launches.append((start, start + duration, 32 + i, rows[i]["shared_bytes"] - 128))
            if 1 <= step < 36:
                order = order[1:] + order[:1]
            else:
                order = list(range(len(rows)))
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 64, 1, 1, 1, 0, ?, 128, ?)", launches)


class MatrixTest(unittest.TestCase):
    """Keep host and GPU percentiles independent and reject ambiguous traces."""

    def test_trials(self):
        for reverse in (False, True):
            short, long = trials(log(records(4, reverse) + records(8, reverse)))
            self.assertEqual(len(short), 4)
            self.assertEqual(len(long), 5)
            direct = short[-1 if reverse else 0]
            self.assertEqual(direct["variant"], "direct")
            self.assertEqual((direct["host_median_ns"], direct["host_p95_ns"]), (16.5, 31))
            self.assertNotIn("device_median_ns", direct)

    def test_trials_polling(self):
        for budget in (None, 0, 1_000_000):
            rows = [dict(row, poll_ns=budget) for row in records()]
            self.assertEqual(trials(log(rows))[0][0]["poll_ns"], budget)
        for budget in (False, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "polling budget"):
                trials(log([dict(row, poll_ns=budget) for row in records()]))
        for budget in (None, 0):
            with self.assertRaisesRegex(ValueError, "polling budget"):
                trials(log(records() + [dict(row, poll_ns=budget) for row in records(8)]))

    def test_trials_loops(self):
        names = ["window_pair", "loop_direct", "loop_unit", "loop_single", "loop_drained", "loop",
                 "loop_pair_drained", "loop_pair", "loop_three"]
        for reverse in (False, True):
            rows = records(8) + [dict(records(8)[0], variant=name) for name in names]
            if reverse:
                rows = [dict(row, reverse=True) for row in reversed(rows)]
            self.assertEqual(len(trials(log(rows))[0]), 14)
            with self.assertRaisesRegex(ValueError, "out-of-order variants"):
                trials(log([row for row in rows if row["variant"] != "loop_pair_drained"]))

    def test_trials_incomplete(self):
        rows = records()
        with self.assertRaisesRegex(ValueError, "completed matrix test"):
            trials(log(rows).replace("ok.", "FAILED."))
        for group in [rows[:-1], rows + rows, rows[::-1], records(8)[:4]]:
            with self.assertRaisesRegex(ValueError, "out-of-order variants"):
                trials(log(group))
        for field, value, error in [("tiles", True, "tiles"), ("host_ns", [1] * 31, "host samples"),
                                    ("host_ns", [False] * 32, "host samples"), ("reverse", True, "direction")]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                trials(log([dict(rows[0], **{field: value}), *rows[1:]]))

    def test_trials_shared_memory_limit(self):
        for reverse in (False, True):
            groups = trials(log(records(24, reverse) + limited(reverse)))
            self.assertEqual([r["variant"] for r in groups[-1]], ["window"])
            with closing(sqlite3.connect(":memory:")) as db:
                trace(db, groups)
                attach(db, groups)
            self.assertEqual(groups[-1][0]["device_median_ns"], 20.5)

    def test_trials_invalid_rejection(self):
        first, *rest = limited()
        for fields in [dict(tiles=24), dict(variant="window"), dict(required=49152), dict(maximum=0),
                       dict(host_ns=[1] * 32)]:
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "shared-memory rejection"):
                trials(log([dict(first, **fields), *rest]))
        for rows in [rest, limited()[:-1], [first, *limited()], limited() + [records(32)[0]]]:
            with self.assertRaisesRegex(ValueError, "out-of-order variants"):
                trials(log(rows))
        with self.assertRaisesRegex(ValueError, "rejection after"):
            trials(log([*rest, first]))

    def test_attach(self):
        groups = trials(log(records() + records(8)))
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, groups)
            attach(db, groups)
        for group in groups:
            for i, row in enumerate(group):
                self.assertEqual(row["device_median_ns"], 100 * i + 20.5)
                self.assertEqual(row["device_p95_ns"], 100 * i + 35)
                self.assertEqual(row["registers"], 32 + i)
                self.assertEqual(row["device_shared_bytes"], 384 + i * 256)

    def test_attach_invalid_trace(self):
        groups = trials(log(records()))
        for change, error in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=0", "launch count"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1", "launch count"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridY=2 WHERE start=0", "grid"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE start=1000", "one device"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET registersPerThread=72 WHERE start=155000", "resources"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET dynamicSharedMemory=0", "resources"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=1001 WHERE start=0", "serialized"),
            ("DELETE FROM StringIds", "kernel"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                trace(db, groups)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, error):
                    attach(db, groups)


if __name__ == "__main__":
    unittest.main()
