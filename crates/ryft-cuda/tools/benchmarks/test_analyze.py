"""CPU-only checks of the comparisons most sensitive to capture and submission order."""

import unittest

from analyze import compare, contrasts, validate_generation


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
        self.assertEqual(result["event_delta_pct"], 20)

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


if __name__ == "__main__":
    unittest.main()
