"""Check grouped submissions and trace validation on deterministic CPU fixtures."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_overlap_test import MASKS, trace
from megakernel_submission import analyze, trials


def records(reverse=False):
    """Four independent requests arrive together and finish in reverse order at the end of each tick."""
    policies = ["inline", "workers", "group"]
    rows = []
    for policy in reversed(policies) if reverse else policies:
        group = policy == "group"
        times = [100 * (i // 4) for i in range(156)]
        submit = [t + 1 + (0 if group else i % 4 * 5) for i, t in enumerate(times)]
        rows.append(dict(
            backend="CuTile", reverse=reverse, policy=policy, masks=MASKS.copy(),
            program_ns=500, startup_ns=45, elapsed_ns=3900, retries=0, scratch_bytes=20,
            host_bytes=164624 if group else 163904,
            arrival_ns=times, submit_ns=submit, queued_ns=[t + (10 if group else 4) for t in submit],
            finish_ns=[t + 85 - i % 4 for i, t in enumerate(times)],
            submissions=39 if group else 156, submission_ns=[8] * 39 if group else [3] * 156,
        ))
    return rows


def log(rows):
    """Render the successful test trailer after all complete records."""
    return "\n".join([*("submission " + json.dumps(r) for r in rows),
                      "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"])


def grouped_trace(db):
    """Give each four-request tick one packet before its kernels and one readback unless cancelled."""
    trace(db, [])
    launches = []
    copies = [(0, 1, 2, 1324), (3900, 3901, 2, 1324)]
    for i, mask in enumerate(MASKS[::4]):
        start = 100 * i
        copies.append((start + 5, start + 10, 1, 99088))
        if i in (12, 25):
            copies.append((start + 12, start + 14, 1, 64))
        if i % 13 != 8:
            copies.append((start + 90, start + 95, 2, 65536))
        launches.append((start + 10, start + 15, 1, 1))
        for j in range(4 * mask.bit_count()):
            t = start + 20 + j * 8
            launches.append((t, t + 5, 2, 8))
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, 0, NULL, ?, ?, 1, 1, 128, 1, 1)",
                   launches)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 2, 0, NULL, ?, ?)", copies)


class SubmissionTest(unittest.TestCase):
    """Compare measurement consistency and accounting across the host and device clocks."""

    def test_trials(self):
        for reverse in (False, True):
            data = [dict(r, backend=a) for a in ("Triton", "CuTile", "Mosaic") for r in records(reverse)]
            self.assertEqual(trials(log(data)), data)
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                trials(log(data[:-1]))
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                trials(log(data[::-1]))
        with self.assertRaisesRegex(ValueError, "completed"):
            trials(log(data).replace("ok.", "FAILED."))
        data[0]["reverse"] = False
        with self.assertRaisesRegex(ValueError, "direction"):
            trials(log(data))

    def test_host_work(self):
        inline, workers, group = analyze(records())
        self.assertEqual(inline["requests_per_second"], 40_000_000)
        self.assertEqual(workers["submission_per_request_p50_ns"], 3)
        self.assertEqual(group["submission_p50_ns"], 8)
        self.assertEqual(group["submission_per_request_p50_ns"], 2)
        self.assertEqual(group["submission_ns"], 39 * 8)
        self.assertEqual(group["service_p50_ns"], 82)
        self.assertEqual(group["latency_p50_ns"], 83)
        self.assertEqual(group["latency_p95_ns"], 85)
        self.assertEqual(group["latency_p99_ns"], 85)
        self.assertEqual(group["drain_ns"], 15)
        self.assertEqual(group["requests"], 156)

    def test_host_work_invalid_timing(self):
        for field, value, message in [
            ("submissions", 156, "invocation count"), ("host_bytes", 1, "retained storage"),
            ("masks", MASKS[:-1], "active rows"), ("scratch_bytes", -1, "scratch_bytes"),
            ("finish_ns", [3800] * 156, "before drain"), ("submit_ns", [True] * 156, "submit_ns"),
            ("submission_ns", [1] * 156, "submission_ns samples"), ("submission_ns", [100] * 39, "outside request"),
        ]:
            group = records()[-1]
            group[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                analyze([group])
        group = records()[-1]
        group["queued_ns"][2] += 1
        with self.assertRaisesRegex(ValueError, "group admission"):
            analyze([group])

    def test_device_work(self):
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, [dict(workload="Pages", masks=MASKS)])
            ordinary, = analyze(records()[:1], db)
        with closing(sqlite3.connect(":memory:")) as db:
            grouped_trace(db)
            group, = analyze(records()[-1:], db)
        self.assertEqual((ordinary["htod_count"], ordinary["dtoh_count"]), (158, 144))
        self.assertEqual((group["htod_count"], group["dtoh_count"]), (41, 36))
        self.assertEqual(group["htod_bytes"] - ordinary["htod_bytes"], 39 * 720)
        for field in ("dtoh_bytes", "explicit_launches"):
            self.assertEqual(ordinary[field], group[field])
        self.assertEqual(group["explicit_launches"], 264)
        self.assertEqual(group["explicit_kernel_ns"], 264 * 5)
        self.assertEqual(group["kernel_ns"], (264 + 39) * 5)
        self.assertEqual(group["window_ns"], 3899)
        # Both weight updates occur within ordinary kernels and add nothing to the union.
        self.assertEqual(group["uncovered_ns"], 3899 - (264 + 39 + 39 + 36) * 5)

    def test_device_work_invalid_trace(self):
        for sql, message in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=5", "packet"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes=64", "weight"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (50, 55, 0, 2, 0, NULL, 2, 65536)", "result transfers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=92 WHERE start=105", "previous tick"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=16 WHERE start=20", "kernel choices"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE start=20", "graph kernel"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (20, 25, 0, 4, 0)", "graph launch"),
            ("INSERT INTO StringIds VALUES (5, 'cuStreamBeginCapture');"
             "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (20, 25, 0, 5, 0)", "graph capture"),
        ]:
            with self.subTest(sql=sql), closing(sqlite3.connect(":memory:")) as db:
                grouped_trace(db)
                db.executescript(sql)
                with self.assertRaisesRegex(ValueError, message):
                    analyze(records()[-1:], db)


if __name__ == "__main__":
    unittest.main()
