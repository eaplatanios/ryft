"""Checks the host series and trace boundaries used to measure resident paged attention."""

import sqlite3
import unittest
from contextlib import closing

from megakernel_trace import COUNTS, attach, cases, durations


def log() -> str:
    lines = [
        f"timeline_ns Triton {size} [{left}, {right}] {index} {name} [10, 20, 30, 40, 90, 50, 60, 70] false"
        for size, left, right in [(16, 19, 0), (16, 32, 21), (64, 67, 0), (64, 128, 69)]
        for index in range(70)
        for name in COUNTS
    ]
    lines.append("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s")
    return "\n".join(lines)


class TimelineTest(unittest.TestCase):
    def test_cases(self):
        rows = cases(log())[0]
        self.assertEqual(len(rows[50:]), 300)
        self.assertEqual(rows[50]["round"], 10)
        self.assertEqual(rows[50]["submit_ns"], 10)
        self.assertEqual(rows[50]["wake_minus_callback_ns"], -40)
        self.assertEqual(rows[50]["total_ns"], 50)

    def test_cases_invalid(self):
        for text in (
            log().replace("0 failed", "1 failed"),
            log().replace(" 1 parallel ", " 0 parallel ", 1),
            "\n".join(log().splitlines()[350:]),
            log().replace(" 1 parallel ", " 1 xla "),
            log().replace("10, 20", "30, 20"),
            log().replace("Triton", "Unknown"),
            log().split("\n", 1)[1],
        ):
            with self.assertRaises(ValueError):
                cases(text)

    def test_attach_invalid_readbacks(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes)")
            with self.assertRaisesRegex(ValueError, "readbacks"):
                attach(db, cases(log()))

    def test_durations(self):
        self.assertEqual(durations([]), 0)
        self.assertEqual(durations([(1, 7), (3, 5), (5, 9), (10, 11)]), 9)


if __name__ == "__main__":
    unittest.main()
