"""Check the tensor-memory controls' offline measurements without importing JAX or NumPy."""

import json
import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path

import analyze_tensor as tensor


def process(path, reverse=False, profile=False):
    """Write a complete process in the requested order, with independently verifiable host percentiles."""
    settings = dict(jax="1", jaxlib="1", gpu="Blackwell", visible="GPU-example", xla_flags=tensor.XLA_FLAGS)
    with path.open("w") as log:
        print(json.dumps(settings), file=log)
        for p, names in tensor.CASES.items():
            for name in names[::-1] if reverse else names:
                row = dict(products=p, variant=name, reverse=reverse, profile=profile, validated=True,
                           rows=128, contraction=16, columns=32, preserved_inputs=True, samples_sha256=tensor.DIGEST[p],
                           artifact_bytes=4, compile_ns=5, reload_ns=6, temporary_bytes=0,
                           host_ns=list(range(100, 132)), median_ns=115.5, p95_ns=130)
                print("tensor_memory", json.dumps(row), file=log)


def trace(db):
    """Emit one complete rotation per case with a two-kernel XLA product and a gap between launches."""
    db.executescript("""
        CREATE TABLE TARGET_INFO_CUDA_DEVICE(cudaId, uuid);
        INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 'example');
        CREATE TABLE NVTX_EVENTS(textId, text, start, end);
        CREATE TABLE StringIds(id, value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, graphNodeId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ,
            staticSharedMemory, dynamicSharedMemory, registersPerThread, streamId
        );
    """)

    base = 0
    for p, names in tensor.CASES.items():
        for i in range(32):
            first = i % len(names)
            for name in names[first:] + names[:first]:
                label = f"tm/{p}/{name}/{i}"
                db.execute("INSERT INTO NVTX_EVENTS VALUES (NULL, ?, ?, ?)", (label, base, base + 190))
                symbol = "gemm" if name == "xla" else f"mgpu_tcgen05_{p}_{name}"
                db.execute("INSERT INTO StringIds VALUES (?, ?)", (base, symbol))
                for j in range(p if name == "xla" else 1):
                    start = base + 20 + 50 * j
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,0,?,1,1,1,128,1,1,1024,0,40,9)",
                               (start, start + 40, base))
                base += 200


class TensorTest(unittest.TestCase):
    def test_read_trials(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "trial.log"
            process(path)
            lines = path.read_text().splitlines()
            row = json.loads(lines[1].removeprefix("tensor_memory "))
            for override in [dict(samples_sha256="0" * 64), dict(preserved_inputs=False), dict(p95_ns=131),
                             dict(rows=64), dict(host_ns=[])]:
                with self.subTest(override=override), self.assertRaises(ValueError):
                    lines[1] = "tensor_memory " + json.dumps(row | override)
                    path.write_text("\n".join(lines))
                    tensor.read_trials(path, False, False)

    def test_intervals(self):
        self.assertEqual(tensor.intervals([(10, 30), (12, 25), (20, 35), (40, 50)]), (40, 35))

    def test_summarize(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            process(root / "forward.log")
            process(root / "reverse.log", reverse=True)
            host = tensor.summarize(root, False)
            self.assertEqual(host["reverse"]["2/warp"]["median_ns"], 115.5)
            process(root / "profile.log", profile=True)

            path = root / "trace.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                trace(db)
            report = tensor.summarize(root, True)
            device = report.pop("device")
            self.assertEqual(report, host)
            self.assertEqual(device["cases"]["2/xla"]["span_ns"]["median"], 90)
            self.assertEqual(device["cases"]["2/xla"]["busy_ns"]["median"], 80)

            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET blockX=64 WHERE start=20")
            with self.assertRaisesRegex(ValueError, "Pallas kernel"):
                tensor.summarize(root, True)


if __name__ == "__main__":
    unittest.main()
