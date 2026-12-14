"""Tests of warmed selections, placement of CUDA intervals and local work accounting."""

import json
import unittest

from megakernel_traffic import analyze, device_work, trials


def sample():
    """One complete forward comparison with the middle three calls of each cohort using the direct kernels."""
    lines = []
    for mode, direct in [("Ordinary", [False] * 39), ("Direct", [True] * 39),
                         ("Mixed", ([False] * 5 + [True] * 3 + [False] * 5) * 3)]:
        lines.append("traffic " + json.dumps(dict(
            backend="Triton", reverse=False, mode=mode, direct=direct, direct_calls=sum(direct),
            resident_bytes=2048, client_peak_bytes=8192, pending_at_update=[False, True], membership_changes=30,
            elapsed_ns=10000, step_ns=dict(p50=200, p95=300, p99=400),
            work=dict(active=66, discarded=21, consumed_groups=2, consumed_actions=12, local_actions_per_second=40),
            sessions=dict(met_deadlines=6, local_sessions_per_second=20, jain_index=0.9, starved_over_four_ticks=0),
        )))
    return "\n".join([*lines, "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"])


class TrafficTest(unittest.TestCase):
    def test_trials(self):
        text = sample()
        self.assertEqual([r["mode"] for r in trials(text)], ["Ordinary", "Direct", "Mixed"])
        for wrong in [
            "", text + text, text.replace("Mixed", "Direct"), text.replace('"discarded": 21', '"discarded": 1'),
            text.replace('"direct_calls": 9', '"direct_calls": 8'), text.replace("1 passed", "0 passed"),
        ]:
            with self.assertRaises(ValueError):
                trials(wrong)

    def test_device_work(self):
        record = trials(sample())[-1]
        kernels = []
        moves = []
        for step, direct in enumerate(record["direct"]):
            t = step * 100
            sizes = [4096, 4096, 16, 16, 16384, 32, 16]
            if step in (12, 25):
                sizes.append(64)
            moves.extend(dict(kind=1, bytes=size, start=t + i, end=t + i + 1) for i, size in enumerate(sizes))
            if step % 13 != 8:
                moves.append(dict(kind=2, bytes=16384, start=t + 60, end=t + 65))
            for i, grid in enumerate([32, 16] if direct else [1]):
                kernels.append(dict(name="ryft_kernel" if direct else "fusion", gridX=grid, graph_node_id=0,
                                    start=t + 10 + 10 * i, end=t + 20 + 10 * i))
        result = device_work(record, 0, 3900, kernels, moves)
        self.assertEqual(result["launches"], 48)
        self.assertEqual(result["kernel_ns"], 480)
        self.assertEqual(result["uncovered_ns"], 3900 - 480 - 275 - 180)
        self.assertEqual(result["dtoh_bytes"], 36 * 16384)
        for boundary in (0, 3811):
            with self.assertRaises(ValueError):
                device_work(record, 0, boundary, kernels, moves)
        with self.assertRaises(ValueError):
            device_work(record, 0, 3900, kernels, moves[1:])
        with self.assertRaises(ValueError):
            device_work(record, 0, 3900, kernels, moves[:-1])
        kernels[5]["gridX"] = 7
        with self.assertRaises(ValueError):
            device_work(record, 0, 3900, kernels, moves)

    def test_analyze(self):
        rows = list(analyze(trials(sample())))
        self.assertEqual([r["direct_calls"] for r in rows], [0, 39, 9])
        self.assertEqual(rows[0]["step_p95_ns"], 300)
        self.assertEqual(rows[2]["pending_updates"], 1)
        self.assertNotIn("uncovered_ns", rows[2])


if __name__ == "__main__":
    unittest.main()
