"""Exercise the host and CUDA trace decoders with only the Python standard library."""

import json
import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import inspect_trace
import provider
import summarize


def trial(backend, reverse=False, profile=False):
    """One balanced synthetic process with distinct inputs and an ordered device pair."""
    names = summarize.CASES[backend]
    if reverse:
        names = names[::-1]

    count = 6 if profile else 36
    order = [names[i:] + names[:i] for i in range(len(names))] * (count // len(names))
    details = (dict(versions={"nccl": 23207}, library_sha256="9" * 64, resident_bytes_per_rank=18 * 4096**2)
               if backend == "native" else dict(jax="1", jaxlib="1", devices=["GPU", "GPU"]))
    return dict(backend=backend, validated=True, profile=profile, reverse=reverse, devices=["left", "right"],
                size=4096, samples=count, warmup=6, order=order, trace_id="example", details=details,
                setup_ns=20, first_call_ns=10, numpy="1", xla_flags="", input_sha256=[str(i) * 64 for i in range(4)],
                oracle_sha256=[["4" * 64, "5" * 64], ["6" * 64, "7" * 64]],
                elapsed_ns={name: list(range(1, count + 1)) for name in names})


def populate(db, record):
    """Include a same-stream intersection and a genuine two-stream overlap on both GPUs."""
    db.executescript("""
        CREATE TABLE TARGET_INFO_CUDA_DEVICE(cudaId, uuid);
        INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 'left'), (1, 'right');
        CREATE TABLE NVTX_EVENTS(textId, text, start, end);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'ncclDevKernel_AllGather_RING'), (2, 'nvjet_sm100');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            deviceId, start, end, streamId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, graphNodeId
        );
    """)

    base = 0
    for i, order in enumerate(record["order"]):
        for name in order:
            db.execute("INSERT INTO NVTX_EVENTS VALUES (NULL, ?, ?, ?)", (f"ag/example/{name}/{i}", base, base + 99))
            tiled = name in ("serial", "overlap")
            stream = 1 if record["backend"] == "xla" else 2
            begin = {"xla": 38, "overlap": 20}.get(name, 45)
            kernels = [(10, 40, 1, 1, 32), (begin, 70, stream, 2, 512 if tiled else 1024)]
            if tiled:
                kernels.append((68, 95, stream, 2, 512))
            for rank in (0, 1):
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,1,1,256,1,1,0)",
                               [(rank, base + a, base + b, s, k, g) for a, b, s, k, g in kernels])
            base += 100


class CollectiveTest(unittest.TestCase):
    """Reject missing launches, incompatible trials and changed stream dependencies."""

    def test_summarize(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for backend in summarize.CASES:
                for suffix in ("", "-reverse"):
                    row = trial(backend, reverse=bool(suffix))
                    (root / f"{backend}{suffix}.json").write_text(json.dumps(row))

                row = trial(backend, profile=True)
                (root / f"trace-{backend}.json").write_text(json.dumps(row))
                with closing(sqlite3.connect(root / f"trace-{backend}.sqlite")) as db:
                    populate(db, row)
                    db.commit()

            report = summarize.summarize(root, False)
            self.assertEqual(report["calls"]["overlap"][1], dict(reverse=True, median_ns=18.5, p95_ns=35))
            profiled = summarize.summarize(root, True)
            profiles = profiled.pop("profiles")
            self.assertEqual(profiled, report)
            self.assertEqual(profiles["native"]["cases"]["overlap"]["cross_stream_fraction"], 2 / 3)
            self.assertEqual(profiles["xla"]["cases"]["xla"]["cross_stream_fraction"], 0)

            row = trial("native", reverse=True)
            row["input_sha256"][0] = "a" * 64
            (root / "native-reverse.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                summarize.summarize(root, False)

    def test_check_fabric(self):
        # The CUDA order differs from the physical order, and the topology header includes terminal formatting.
        devices = "0, GPU-a\n2, GPU-b\n3, GPU-c\n"
        topology = "\t\x1b[4mGPU0 GPU2 GPU3\x1b[0m\nGPU0 X SYS SYS\nGPU2 SYS X NV18\nGPU3 SYS NV18 X\n"
        with patch("provider.subprocess.check_output", side_effect=[devices, topology]):
            provider.check_fabric(["c", "b"])
        for order, matrix in [(["a", "b"], topology), (["c", "b"], topology.replace("NV18", "SYS", 1))]:
            with self.subTest(order=order), patch("provider.subprocess.check_output", side_effect=[devices, matrix]):
                with self.assertRaisesRegex(ValueError, "NVLink"):
                    provider.check_fabric(order)

    def test_measure(self):
        with patch.dict("os.environ", RYFT_COLLECTIVE_TUNED="1"), patch("provider.subprocess.check_output") as run:
            run.return_value = "test result: ok. 1 passed\n"
            for tuned in (False, True):
                provider.measure("binary", "inputs", False, "local", tuned)
                self.assertEqual(run.call_args.kwargs["env"]["RYFT_COLLECTIVE_TUNED"], "1" if tuned else "0")

    def test_provider(self):
        base = trial("xla")
        settings = summarize.validate(base, "xla", False, False)
        times = list(range(1, 37))
        rows = [dict(reverse=reverse, setup_ns=120, first_call_ns=25, close_ns=30,
                     ryft_serial=times, ryft_overlap=times[::-1]) for reverse in (False, True)]
        record = dict(settings=settings, binary_sha256="a" * 64, trials=rows, resident_bytes_per_rank=16 * 4096**2)
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)

            def replay(**changes):
                report = dict(calls={}, processes={}, settings=settings)
                (root / "provider.json").write_text(json.dumps(dict(record, **changes)))
                summarize.add_provider(root, report)
                return report

            report = replay()
            self.assertEqual(report["calls"]["ryft_serial"][0], dict(reverse=False, median_ns=18.5, p95_ns=35))
            self.assertEqual(report["processes"]["provider-reverse"]["first"], "ryft_overlap")
            peer_rows = [dict(reverse=reverse, compile_ns=12, setup_ns=100, first_call_ns=25, close_ns=30,
                              cubin_sha256="b" * 64, ryft_peer=times) for reverse in (False, True)]
            peer = dict(resident_bytes_per_rank=16 * 4096**2 + 4, trials=peer_rows)
            report = replay(peer=peer)
            self.assertEqual(report["calls"]["ryft_peer"][1], dict(reverse=True, median_ns=18.5, p95_ns=35))
            self.assertEqual(report["processes"]["peer"]["compile_ns"], 12)

            extra = 32 * 1024**2 + 4096
            staged_rows = [dict(reverse=reverse, compile_ns=13, setup_ns=110, first_call_ns=28, close_ns=31,
                                cubin_sha256="c" * 64, ryft_staged=times, staging_bytes=extra, chunk_elements=16384)
                           for reverse in (False, True)]
            staged = dict(resident_bytes_per_rank=peer["resident_bytes_per_rank"] + extra, trials=staged_rows)
            report = replay(peer=peer, staged=staged)
            self.assertEqual(report["calls"]["ryft_staged"][0], dict(reverse=False, median_ns=18.5, p95_ns=35))
            self.assertEqual(report["processes"]["staged-reverse"]["compile_ns"], 13)
            self.assertEqual(report["staged"]["staging_bytes"], extra)

            for change in [
                dict(peer=peer, tuned=False), dict(peer=peer, staged=staged, tuned=True),
                dict(staged=staged),
                dict(peer=peer, staged=dict(staged, resident_bytes_per_rank=peer["resident_bytes_per_rank"])),
                dict(peer=peer, staged=dict(staged, trials=staged_rows[::-1])),
                dict(peer=peer, staged=dict(staged, trials=[dict(row, cubin_sha256="b" * 64) for row in staged_rows])),
                dict(peer=peer, staged=dict(staged, trials=[staged_rows[0], dict(staged_rows[1], chunk_elements=0)])),
                dict(peer=peer, staged=dict(staged, trials=[staged_rows[0], dict(staged_rows[1], staging_bytes=0)])),
                dict(peer=dict(peer, resident_bytes_per_rank=0)), dict(peer=dict(peer, trials=peer_rows[:1])),
                dict(peer=dict(peer, trials=[peer_rows[0], dict(peer_rows[1], cubin_sha256="c" * 64)])),
                dict(peer=dict(peer, trials=[peer_rows[0], dict(peer_rows[1], compile_ns=0)])),
                dict(peer=dict(peer, trials=[peer_rows[0], dict(peer_rows[1], ryft_peer=times[:-1])])),
                dict(settings=dict(settings, devices=["right", "left"])), dict(binary_sha256=""),
                dict(resident_bytes_per_rank=0), dict(trials=rows[:1]), dict(trials=rows[::-1]),
                dict(trials=[dict(rows[0], ryft_overlap=times[1:]), rows[1]]),
                dict(trials=[dict(rows[0], first_call_ns=0), rows[1]]),
            ]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    replay(**change)

            local_rows = [dict(reverse=reverse, compile_ns=14, setup_ns=112, first_call_ns=23, close_ns=32,
                               cubin_sha256="d" * 64, ryft_local=times) for reverse in (False, True)]
            local = dict(resident_bytes_per_rank=224 * 1024**2, trials=local_rows)
            with self.assertRaisesRegex(ValueError, "missing cuTile tuning request"):
                replay(peer=peer, staged=staged, local=local)

            for tuned in (False, True):
                for row in peer_rows + staged_rows + local_rows:
                    is_local = "ryft_local" in row
                    row.update(unroll=2 if tuned and is_local else 1, occupancy=2 if tuned else 0,
                               tma_stores=not tuned or is_local)
                report = replay(tuned=tuned, peer=peer, staged=staged, local=local)
                self.assertIs(report["provider"]["tuned"], tuned)
                self.assertEqual(report["local"]["unroll"], 2 if tuned else 1)
                self.assertEqual(report["staged"]["unroll"], 1)
                self.assertIs(report["staged"]["tma_stores"], not tuned)
                self.assertIs(report["local"]["tma_stores"], True)
            self.assertEqual(report["calls"]["ryft_local"][1], dict(reverse=True, median_ns=18.5, p95_ns=35))
            self.assertEqual(report["processes"]["local"]["compile_ns"], 14)
            self.assertEqual(report["local"]["resident_bytes_per_rank"], 224 * 1024**2)
            for invalid in [
                dict(local, resident_bytes_per_rank=record["resident_bytes_per_rank"]),
                dict(local, trials=local_rows[::-1]),
                dict(local, trials=[dict(row, cubin_sha256="c" * 64) for row in local_rows]),
                dict(local, trials=[local_rows[0], dict(local_rows[1], cubin_sha256="e" * 64)]),
                dict(local, trials=[local_rows[0], dict(local_rows[1], tma_stores=1)]),
                dict(local, trials=[local_rows[0], dict(local_rows[1], unroll=1)]),
            ]:
                with self.subTest(local=invalid), self.assertRaises(ValueError):
                    replay(tuned=True, peer=peer, staged=staged, local=invalid)

    def test_validate(self):
        for fields in [dict(profile=True), dict(validated=False), dict(order=[]), dict(elapsed_ns={}),
                       dict(devices=["one", "one"]), dict(samples=0), dict(oracle_sha256=[])]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                summarize.validate(dict(trial("xla"), **fields), "xla", False, False)

    def test_trace(self):
        for backend, case, intersection, overlap in [("xla", "xla", 2, 0), ("native", "overlap", 20, 20)]:
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            record = trial(backend, profile=True)
            populate(db, record)
            rows, _ = inspect_trace.validate(db, record)
            self.assertEqual(len(rows[case]), 12)
            self.assertEqual(rows[case][0]["intersection_ns"], intersection)
            self.assertEqual(rows[case][0]["cross_stream_ns"], overlap)
            if backend == "native":
                self.assertEqual(rows[case][0]["product_ns"], 75)
                self.assertEqual(rows["serial"][0]["cross_stream_ns"], 0)

    def test_trace_errors(self):
        for change, error in [
            ("DELETE FROM TARGET_INFO_CUDA_DEVICE WHERE cudaId=1", "participants"),
            ("DELETE FROM NVTX_EVENTS WHERE start=0", "NVTX"),
            ("UPDATE NVTX_EVENTS SET end=1 WHERE start=100", "truncated"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=1", "launches"),
            ("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY AS SELECT 1 AS start, 2 AS end", "transfer"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=1 WHERE start=220", "stream"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=135 WHERE start=145", "communication"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=235 WHERE start=268", "remote tile"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1 WHERE start=220", "dimensions"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE start=10", "graph"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                db = sqlite3.connect(":memory:")
                self.addCleanup(db.close)

                record = trial("native", profile=True)
                populate(db, record)
                db.execute(change)
                inspect_trace.validate(db, record)


if __name__ == "__main__":
    unittest.main()
