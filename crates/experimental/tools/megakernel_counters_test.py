"""Require original launch identities and complete physical measurements from Nsight Compute."""

import csv
import io
import unittest

from megakernel_counters import DIMENSIONS, METRICS, counters, invocation, options, value


def table(rows):
    """Write dictionaries with the same CSV quoting used for the raw and replay reports."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def launches():
    """A leading autotuning launch, one warmup and two measured calls with distinct grids."""
    return [
        dict(phase=phase, call=call, name=name, gridX=grid, gridY=1, gridZ=1, blockX=128, blockY=1,
             blockZ=1, graph_node_id="", graph_id="")
        for phase, call in (("outside", ""), ("warmup", 0), ("measured", 0), ("measured", 1))
        for name, grid in (("fusion", 32), ("ryft_cutile_kernel", 16))
        if phase != "outside" or grid == 32
    ]


def raw():
    """Nsight's first data row holds the units, followed by one row per profiled kernel."""
    units = {"ID": "", "Kernel Name": "", **dict.fromkeys(DIMENSIONS, "")}
    units.update({key: unit for key, (unit, _) in METRICS.items()})
    result = [units]
    for i, launch in enumerate(launches()[3:5]):
        row = {"ID": i, "Kernel Name": launch["name"]}
        row.update({key: launch[field] for key, field in DIMENSIONS.items()})
        row.update({key: "32.75" if unit == "%" else "2" for key, (unit, _) in METRICS.items()})
        row.update({"dram__bytes_read.sum": "1,024.00", "dram__bytes_write.sum": "0"})
        result.append(row)
    return result


class CountersTest(unittest.TestCase):
    """Check the full measured call including ordinary operations and the selected kernel."""

    def test_invocation(self):
        skip, kernels = invocation(table(launches()))
        self.assertEqual(skip, 3)
        self.assertEqual([k["name"] for k in kernels], ["fusion", "ryft_cutile_kernel"])
        for index, key, change, message in [
            (3, "graph_node_id", 7, "uncaptured"),
            (4, "graph_id", 1, "uncaptured"),
            (4, "gridZ", 0, "identity"),
        ]:
            data = launches()
            data[index][key] = change
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                invocation(table(data))
        with self.assertRaisesRegex(ValueError, "warmup"):
            invocation(table(launches()[3:]))
        with self.assertRaisesRegex(ValueError, "missing or split"):
            invocation(table(launches()[:3]))

    def test_options(self):
        flags = options(*invocation(table(launches())))
        for token in ("--launch-skip 3", "--launch-count 2", "--page raw", "--csv", "--print-units base",
                      "--cache-control all", "--clock-control none", "--replay-mode kernel"):
            self.assertIn(token, flags)
        self.assertEqual(set(flags.split("--metrics ")[1].split()[0].split(",")), {*DIMENSIONS, *METRICS})

    def test_value(self):
        self.assertEqual(value("dram__bytes_write.sum", "1,024", "byte"), 1024)
        for metric, text, unit in [
            ("dram__bytes_write.sum", "2", "Mbyte"),
            ("dram__bytes_read.sum", "n/a", "byte"),
            ("dram__bytes_read.sum", "nan", "byte"),
            ("profiler__replayer_passes", "0", ""),
            ("profiler__replayer_passes", "2.5", ""),
            ("lts__t_sector_hit_rate.pct", "101", "%"),
            ("lts__t_sector_hit_rate.pct", "1", "ratio"),
        ]:
            with self.subTest(metric=metric, text=text), self.assertRaises(ValueError):
                value(metric, text, unit)

    def test_counters(self):
        text = "==PROF== Connected\n" + table(raw())
        rows = counters(text, *invocation(table(launches())))
        self.assertEqual([row["launch"] for row in rows], [3, 4])
        self.assertEqual(rows[0]["dram__bytes_read.sum"], 1024)
        self.assertEqual(rows[0]["dram__bytes_write.sum"], 0)
        self.assertEqual(rows[1]["lts__t_sector_hit_rate.pct"], 32.75)
        self.assertEqual(rows[1]["profiler__replayer_passes"], 2)

    def test_counters_rejections(self):
        expected = invocation(table(launches()))
        for field, change, message in [
            ("ID", 0, "mismatched launch"),
            ("Kernel Name", "other", "mismatched launch"),
            ("launch__block_dim_y", 2, "mismatched launch blockY"),
            ("launch__grid_dim_x", 32, "mismatched launch gridX"),
            ("profiler__replayer_passes", "", "missing counter"),
        ]:
            data = raw()
            data[2][field] = change
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                counters(table(data), *expected)
        with self.assertRaisesRegex(ValueError, "number of profiled"):
            counters(table(raw()[:2]), *expected)
        with self.assertRaisesRegex(ValueError, "duplicate counter"):
            counters(table(raw()).replace("dram__bytes_read.sum", "dram__bytes_write.sum"), *expected)
        with self.assertRaisesRegex(PermissionError, "ERR_NVGPUCTRPERM"):
            counters("==ERROR== ERR_NVGPUCTRPERM", *expected)


if __name__ == "__main__":
    unittest.main()
