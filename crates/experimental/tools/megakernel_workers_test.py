"""Check that both independent orders include the same full set of worker experiments."""

import json
import unittest

from megakernel_workers_report import CASES, compare


def log(reverse, edit=lambda row: None):
    """Change the winning static policy with order. Use a distinct p95 and two upper outliers."""
    rows = [dict(device="GPU", torch="2", triton="3")]
    for count, workers, profile, fresh in CASES:
        times = {name: [200] * 40 for name in ("direct", "cyclic", "chunked", "bucketed", "queue")}
        times["chunked" if reverse else "direct"] = [100] * 37 + [110, 120, 130]
        times["queue"] = [90] * 40
        rows.append(dict(count=count, workers=workers, profile=profile, fresh=fresh, reverse=reverse, times_ns=times))
    edit(rows)
    return "\n".join([*map(json.dumps, rows), "verified"])


class WorkerReportTest(unittest.TestCase):
    def test_compare(self):
        rows = list(compare(log(False), log(True)))
        self.assertEqual(len(rows), 18)
        for row in rows:
            self.assertEqual(row[4:9], ("direct", 100, 90, 110, 90))
            self.assertEqual(row[10:15], ("chunked", 100, 90, 110, 90))
            self.assertAlmostEqual(row[9], 10)
            self.assertAlmostEqual(row[15], 10)

    def test_reject_unmatched_or_incomplete_runs(self):
        for change in (
            lambda rows: rows[0].update(device="different"),
            lambda rows: rows.pop(),
            lambda rows: rows[-1].update(rows[1]),
            lambda rows: rows[1]["times_ns"].pop("bucketed"),
            lambda rows: rows[1]["times_ns"]["queue"].pop(),
            lambda rows: rows[1]["times_ns"].update(queue=[0] * 40),
        ):
            with self.assertRaises(ValueError):
                list(compare(log(False), log(True, change)))
        for second in (log(False), log(True).removesuffix("verified")):
            with self.assertRaises(ValueError):
                list(compare(log(False), second))


if __name__ == "__main__":
    unittest.main()
