"""Verify the matched kernel comparison protocol without importing either GPU framework."""

import hashlib
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_comparison import CASES, COUNT, MARKER, attach, compare, fixtures, parse, summarize, trials


def fixture(case):
    data = dict(case=case, inputs=[], expected=dict(dtype="F32", shape=[1], hex="0000803f"))
    identity = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(id=identity, data=data)


RECORDS = {name: fixture(name) for name in CASES}


def trial_rows(profile=False):
    for case, name, variant in trials("pallas"):
        # Search favors the alternate while the held-out run favors the default.
        samples = [[i, 10 + int((variant == "default") == (i < 5)), 20] for i in range(COUNT)]
        result = dict(first_ns=100, compile_ns=80, reload_ns=None, artifact=50, workspace=0, samples=samples,
                      output="0000803f")
        yield dict(id=RECORDS[case]["id"], case=case, implementation=name, variant=variant, result=result,
                   profile=profile)


def log(rows):
    return "".join(f"comparison {json.dumps(row)}\n" for row in rows) + "comparison_end pallas\n"


class ComparisonTest(unittest.TestCase):
    def test_fixtures(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixtures.json"
            records = list(RECORDS.values())
            path.write_text(json.dumps(records))
            self.assertEqual(fixtures(path), records)
            path.write_text(path.read_text().replace("0000803f", "00000000"))
            with self.assertRaisesRegex(ValueError, "changed fixture"):
                fixtures(path)

    def test_search(self):
        rows = parse(log(trial_rows()), RECORDS)
        summarize(rows)
        self.assertEqual(len(rows), 14)
        self.assertEqual([row["selected"] for row in rows], [False, True] * 7)
        self.assertEqual([row["host_ns"] for row in rows], [10, 11] * 7)
        self.assertTrue(all(row["max_error"] == 0 for row in rows))

    def test_partial(self):
        rows = list(trial_rows())
        for text in [log(rows[:-1]), log(rows[:1] + rows), log(rows[::-1]), log(rows).split("comparison_end")[0]]:
            with self.subTest(lines=text.count("\n")), self.assertRaises(ValueError):
                parse(text, RECORDS)

    def test_measurements(self):
        mutations = [
            lambda row: row.update(id="wrong"),
            lambda row: row.update(profile=True),
            lambda row: row["result"].update(output="00000000"),
            lambda row: row["result"].update(cache_hit=True),
            lambda row: row["result"]["samples"].reverse(),
            lambda row: row["result"]["samples"].pop(),
            lambda row: row["result"].update(artifact=-1),
            lambda row: row["result"].update(rejected="skipped"),
        ]
        for mutate in mutations:
            rows = list(trial_rows())
            mutate(rows[0])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                parse(log(rows), RECORDS)

    def test_cache_hit(self):
        rows = list(trial_rows())
        rows[0]["result"].update(cache_hit=True, compile_ns=None)
        self.assertIsNone(parse(log(rows), RECORDS)[0]["compile_ns"])
        self.assertEqual(parse(log(rows), RECORDS)[2]["reuse_ns"], 80)

    def test_precision(self):
        self.assertEqual(compare(dict(dtype="BF16", hex="803f"), bytes.fromhex("813f")), 1 / 128)
        for expected, actual in [("803f", "823f"), ("0000", "0100"), ("803f", "c07f"), ("803f", "807f")]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare(dict(dtype="BF16", hex=expected), bytes.fromhex(actual))
        with self.assertRaisesRegex(ValueError, "F32 result"):
            compare(dict(dtype="F32", hex="00000000"), bytes.fromhex("00000080"))

    def test_trace(self):
        rows = parse(log(trial_rows()), RECORDS)[:1]
        profiled = parse(log(trial_rows(True)), RECORDS, True)[:1]
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE ENUM_CUDA_MEMCPY_OPER(name,id);
                INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES('CUDA_MEMCPY_KIND_DTOH',2);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,bytes,deviceId,copyKind);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId);
                CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS(start,bytes,memKind,memoryOperationType);
                CREATE TABLE ENUM_CUDA_MEM_KIND(id,name);
                CREATE TABLE ENUM_CUDA_DEV_MEM_EVENT_OPER(id,name);
                INSERT INTO ENUM_CUDA_MEM_KIND VALUES(2,'CUDA_MEMOPR_MEMORY_KIND_DEVICE');
                INSERT INTO ENUM_CUDA_DEV_MEM_EVENT_OPER VALUES(0,'CUDA_DEV_MEM_EVENT_OPR_ALLOCATION');
                INSERT INTO ENUM_CUDA_DEV_MEM_EVENT_OPER VALUES(1,'CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION');
                INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES(0,2048,2,0),(9,2048,2,1);
            """)
            for i in range(COUNT):
                t = i * 100
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,?,?,0,2)",
                               [(t, t + 1, MARKER), (t + 11, t + 12, 4)])
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,0)",
                               [(t + 2, t + 4), (t + 6, t + 10), (t + 20, t + 50)])
            attach(rows, profiled, db)
            self.assertEqual(rows[0]["device_ns"], 8)
            self.assertEqual(rows[0]["process_device_bytes"], 2048)
            db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=0")
            with self.assertRaisesRegex(ValueError, "incomplete trace"):
                attach(rows, profiled, db)


if __name__ == "__main__":
    unittest.main()
