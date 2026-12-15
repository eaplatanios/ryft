"""CPU-only checks of the comparisons most sensitive to capture and submission order."""

import tempfile
import unittest
from pathlib import Path

from analyze import compare, contrasts, crossover_summary, ordinary_reports, validate_generation


class ComparisonTests(unittest.TestCase):
    """Check which build owns each measurement independently of the GPU."""

    def test_validate_generation(self):
        # Runs zero and four have identical pair and offset schedules.
        rows = []
        for case, bursts in (("disjoint", (1, 64)), ("exact", (1, 64)), ("shifted", (1, 4, 16, 64)),
                             ("reverse", (1, 4, 16, 64)), ("quarter", (1, 64))):
            for burst in bursts:
                for slot in (0, 1):
                    for batch in range(16):
                        rows.append(dict(workload="sync", run="0", phase="sync", case=case, mode="direct",
                                         burst=burst, round=batch, pair="AB", offset=0, slot=slot, host_slot=slot,
                                         version="AB"[slot], event_us=batch + 1, host_us=1, total_us=1))

        rows[:0] = [dict(rows[index], phase="first", case="shifted") for index in (0, 16)]

        def validate(samples, run=0):
            """Reduce the first generation of the specified sync process."""
            return list(validate_generation(samples, "sync", run, 0, "AB", 0))

        first, steady, *_ = validate(rows)
        self.assertEqual((first["event0"], steady["event0"]), (1, 10.5))

        with self.assertRaises(AssertionError):
            validate(rows, run=4)
        with self.assertRaises(AssertionError):
            validate([rows[1], rows[0], *rows[2:]])
        with self.assertRaises(AssertionError):
            validate(rows[2:] + rows[:2])
        with self.assertRaises(AssertionError):
            validate([*rows[:2], rows[3], rows[2], *rows[4:]])

    def test_validate_generation_crossover(self):
        # Run one starts with BA. Repeat a fixed shuffle for both assignments and put outliers in warmup.
        rows = []
        for phase, rounds in (("mixed", 16), ("replay", 20)):
            cases = ("shifted", "reverse")
            if phase == "mixed":
                cases += ("disjoint", "exact", "quarter")
            for batch in range(rounds):
                for case in cases:
                    for mode in (("direct", "replay") if phase == "mixed" else ("replay",)):
                        for slot in ((0, 1) if batch % 2 == 0 else (1, 0)):
                            exchanged = mode == "replay" and batch % 8 in (0, 1, 6, 7)
                            host = 1 - slot if exchanged else slot
                            time = 1000 if batch < 4 else 100 + 10 * slot + host + batch
                            rows.append(dict(workload="crossover", run="1", phase=phase, case=case, mode=mode,
                                             burst=64, round=batch, pair="BA",
                                             offset=0, slot=slot, host_slot=host, version="BA"[host],
                                             event_us=time, host_us=time, total_us=time))

        def validate(samples):
            """Reduce the synthetic generation after enforcing the full schedule."""
            return list(validate_generation(samples, "crossover", 1, 0, "BA", 0))

        # Median retained round numbers are 10.5 for the original hosts and 8.5 for exchanged hosts.
        mixed = validate(rows)[0]
        self.assertEqual([mixed["event" + cell] for cell in ("AA", "AB", "BA", "BB")], [121.5, 118.5, 109.5, 110.5])

        # Moving a complete round preserves all within-round shuffle checks.
        with self.assertRaises(AssertionError):
            validate(rows[20:40] + rows[:20] + rows[40:])
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(AssertionError):
            validate(rows)

    def test_compare(self):
        # Average the measurements for each build across placements before taking their ratio.
        rows = [
            dict(pair="AB", event0=100, event1=105, host0=100, host1=105, total0=100, total1=105),
            dict(pair="BA", event0=45, event1=25, host0=45, host1=25, total0=45, total1=25),
        ]
        result = compare(rows)
        self.assertEqual(result["event_before_us"], 62.5)
        self.assertEqual(result["event_after_us"], 75)
        self.assertAlmostEqual(result["event_delta_pct"], 20)

    def test_ordinary_reports(self):
        # The slowest process contributes to the pooled change and range. Each process contributes just one percentage
        # to the median, regardless of its baseline time.
        rows = []
        for run, (before, after) in enumerate(((10, 9), (20, 20), (50, 51), (100, 120))):
            for generation, pair in enumerate(("AB", "BA") * 4 + ("AA", "BB")):
                if run % 2:
                    pair = pair[::-1]
                left, right = (before, after) if pair == "AB" else (after, before)
                if generation >= 8:
                    right = 1000
                row = dict(workload="fixed", run=run, generation=generation, pair=pair, case="shifted",
                           offset=generation // 4 % 2, host0=1, host1=1, event0=left, event1=right,
                           total0=left + 1, total1=right + 1)
                if generation < 8:
                    rows.append(dict(row, phase="first", mode="direct", burst=1))
                rows.append(dict(row, phase="mixed", mode="replay", burst=64))

        with tempfile.TemporaryDirectory() as directory:
            result, = ordinary_reports(Path(directory), rows, 4)
        self.assertEqual(result["event_delta_pct"], 11.1111)
        self.assertEqual(result["event_run_median_pct"], 1)
        self.assertEqual(result["event_run_min_pct"], -10)
        self.assertEqual(result["event_run_max_pct"], 20)
        self.assertEqual(result["host_run_median_pct"], 0)
        self.assertEqual(result["total_run_median_pct"], 0.9804)

    def test_contrasts(self):
        # Only the captured executable changes the time. Swapping submitters reverses the apparent gain.
        change = contrasts([dict(eventAA=120, eventAB=120, eventBA=100, eventBB=100)], "event")
        self.assertEqual(change["host_pct"], 0)
        self.assertAlmostEqual(change["capture_pct"], -100 / 6)
        self.assertAlmostEqual(change["exchanged_pct"], 20)

        # Only the submitting host changes the time.
        change = contrasts([dict(eventAA=120, eventAB=100, eventBA=120, eventBB=100)], "event")
        self.assertEqual(change["capture_pct"], 0)
        self.assertAlmostEqual(change["host_pct"], -100 / 6)

    def test_crossover_summary(self):
        # Each host submits both graphs. Only the last process has a large submission penalty.
        rows = []
        for run, after in enumerate((99, 100, 102, 119)):
            for pair in ("AB", "BA") * 4 + ("AA", "BB"):
                times = (100, after, 200, 2 * after) if pair in ("AB", "BA") else (100, 500, 100, 500)
                cells = {metric + cell: value for metric in ("host", "event", "total")
                         for cell, value in zip(("AA", "AB", "BA", "BB"), times)}
                rows.append(dict(phase="mixed", case="shifted", run=run, pair=pair, **cells))

        event = next(row for row in crossover_summary(rows, 4) if row["metric"] == "event")
        self.assertAlmostEqual(event["median_host_pct"], 1)
        self.assertAlmostEqual(event["mean_host_pct"], 5)
        self.assertAlmostEqual((event["low_pct"] + event["high_pct"]) / 2, 5)


if __name__ == "__main__":
    unittest.main()
