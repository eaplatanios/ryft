"""Exercise the request and evidence checks without a CUDA driver or a Rust build."""

import json
import sqlite3
import subprocess
import tempfile
import tomllib
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import analyze
import analyze_boundary
import cuda
import run
import workers
import workloads

DIGEST = "a" * 64
SUCCESS = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"


def request(name="pages", profile=False):
    """Model a single-adapter run with both source trees and a shared set of inputs."""
    adapters = ["Mosaic"] if name in workloads.MOSAIC_ONLY else ["CuTile"]
    selection = dict(workloads=[name], adapters=adapters, profile=profile)
    builds = dict(A=DIGEST, B="b" * 64)
    inputs = dict(shared=DIGEST, fixtures=DIGEST, attention=DIGEST, lock=DIGEST, resolved_lock=DIGEST,
                  sources=builds, baseline="before")
    device = dict(uuid="GPU-1", name="test", capability="12.1", driver="1", compiler="rustc", cargo="cargo",
                  features=workloads.features(selection["workloads"]))
    return dict(schema=2, selection=selection, plan=workloads.protocol(**selection), files={}, inputs=inputs,
                device=device, binaries=builds, tools=analyze.tool_digests())


def log(job):
    """Build complete successful logs with known A/B and A/A ratios and a finite matrix rejection."""
    name = job["workload"]
    reverse = job["order"] == "reverse"
    adapter = "Mosaic" if name in workloads.MOSAIC_ONLY else "CuTile"
    lines = [f"test {job['test']} ... adapter {adapter}, CUDA 13, compute capability 12.1"]
    if name == "matrix":
        for tiles in workloads.matrix.TILES:
            if tiles == 32:
                lines.append("matrix_limit " + json.dumps(dict(tiles=32, batches=1024, variant="direct",
                                                              window=32, stages=0, requested_depth=0,
                                                              required=50000, maximum=49152, reverse=reverse)))

            for variant in list(workloads.matrix.schedules(tiles))[::(-1 if reverse else 1)]:
                if tiles == 32 and variant == "direct":
                    continue
                row = dict.fromkeys(workloads.matrix.COUNTS, 1)
                row["window"], row["stages"], row["requested_depth"] = workloads.matrix.schedules(tiles)[variant]
                row.update(tiles=tiles, batches=1024, variant=variant, reverse=reverse, poll_ns=None,
                           host_ns=list(range(1, 33)), samples_sha256=DIGEST)
                lines.append("matrix_scale " + json.dumps(row))
    elif name == "tensor_memory":
        for products, digest in [(1, DIGEST), (2, "b" * 64)]:
            variants = ["tmem", "xla"] if products == 1 else ["tmem", "default", "shared", "specialized", "xla"]
            for variant in variants[::-1] if reverse else variants:
                row = dict(products=products, variant=variant, samples_sha256=digest, reverse=reverse,
                           rows=128, contraction=16, columns=32, artifact_bytes=256, temporary_bytes=0,
                           compile_ns=100, reload_ns=50, host_ns=list(range(1, 33)))
                lines.append("tensor_memory " + json.dumps(row))
    else:
        modes = list(workloads.pages.UPLOADS if name == "pages" else workloads.pages.PAGE_MODES)

        for mode in modes[::-1] if reverse else modes:
            row = {field: [2] * 39 for field in workloads.pages.TIMINGS}
            scratch = [8] if mode in ("Direct", "Batched") else [8, 8, 8]
            row["step_ns"] = [10] * 39
            row.update(backend=adapter, mode=mode, reverse=reverse, masks=workloads.MASKS, samples_sha256=DIGEST,
                       scratch_bytes=scratch, startup_ns=500, elapsed_ns=1000 if job["build"] == "A" else 500,
                       validation_pending_uploads=0, validation_pending_calls=1)
            lines.append("pages " + json.dumps(row))
    return "\n".join([*lines, SUCCESS])


def trace_tables(db):
    """Create the subset of Nsight Systems tables used by the launch and copy checks."""
    db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId, returnValue);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, deviceId, streamId, correlationId, graphNodeId, shortName, gridX, gridY, gridZ,
            blockX, blockY, blockZ
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start, end, deviceId, streamId, correlationId, graphNodeId, copyKind, bytes
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, streamId, correlationId, graphNodeId, bytes);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'fusion'), (2, 'ryft_cutile_kernel'), (3, 'ryft_kernel'), (4, 'cuGraphLaunch');
    """)


def trace(db):
    """Each tick has one ordinary fusion, two copies and the explicit launches of the selected policy."""
    trace_tables(db)
    sizes_by_mode = [[4096, 4096, 16, 16, 16384, 32, 16], [24656], [24592]]
    for i, sizes in enumerate(sizes_by_mode):
        paged = i == 2
        base = i * 5000
        transfers = [(base, 2, 1308), (base + 4000, 2, 1308)]
        for tick, mask in enumerate(workloads.MASKS):
            start = base + 100 + 100 * tick
            transfers.extend((start + index, 1, size) for index, size in enumerate(sizes))

            if tick in (12, 25):
                transfers.append((start + 20, 1, 64))
            if tick % 13 != 8:
                transfers.append((start + 40, 2, 16384))
            transfers.extend((start + offset, 8, 32768 if paged else 131072) for offset in (15, 16))
            grids = [8, 8] if mask == 3 else [8]
            for index, grid in enumerate([1] + (grids if paged else [32, 16])):
                time = start + 10 * (index + 1)
                db.execute("""
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, 0, NULL, ?, ?, 1, 1, 128, 1, 1)
                """, (time, time + 5, 2 if index else 1, grid))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 1, 0, NULL, ?, ?)",
                       [(time, time + 1, kind, size) for time, kind, size in transfers])


def tensor_memory_trace(db):
    """Rotate resident calls, including a two-kernel XLA sum and unrelated autotuning on a compiler thread."""
    trace_tables(db)
    db.executescript("""
        CREATE TABLE TARGET_INFO_CUDA_DEVICE(cudaId, uuid);
        INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, '1');
        ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME ADD COLUMN globalTid;
        ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN registersPerThread;
        ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN staticSharedMemory;
        ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN dynamicSharedMemory;
        INSERT INTO StringIds VALUES (5, 'cuLaunchKernelEx'), (6, 'cuLaunchHostFunc'),
            (7, 'ryft_kernel_mosaic_gpu_kernel'), (8, 'gemm_fusion_dot');
    """)
    time = 0

    def launch(thread, name, duration, shared):
        nonlocal time
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, 5, 0, ?)",
                   (time, time + 1, time, thread))
        db.execute("""
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, ?, NULL, ?, 1, 1, 1, 128, 1, 1, 32, 0, ?)
        """, (time + 2, time + 2 + duration, time, name, shared))
        time += 100

    def copy(kind, sizes):
        nonlocal time
        for size in sizes:
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 2, ?, NULL, ?, ?)",
                       (time, time + 1, time, kind, size))
            time += 10

    for products, variants in [(1, 2), (2, 5)]:
        launch(2, 8, 99, 0)
        fields = [4096, 1024] * products
        for iteration, first in enumerate([0, *range(36), 0, 0]):
            for offset in range(variants):
                if iteration in (0, 38):
                    copy(1, fields)
                variant = (first + offset) % variants
                for _ in range(products if variant == variants - 1 else 1):
                    launch(1, 8 if variant == variants - 1 else 7, variant + 10 if 4 < iteration <= 36 else 90, variant)
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, 6, 0, 1)",
                           (time, time + 1, time))
                time += 10
                if iteration in (0, 37, 38):
                    copy(2, [16384, *fields])


class BenchmarkTest(unittest.TestCase):
    """Keep process boundaries, paired orders and reference evidence intact during offline replay."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def collect(self, name="pages", profile=False):
        manifest = request(name, profile)
        for job in manifest["plan"]["jobs"]:
            path = self.output / (job["id"] + ".log")
            path.write_text(log(job))
            manifest["files"][path.name] = analyze.digest(path)

            if profile:
                db = path.with_suffix(".sqlite")
                raw = self.output / "profile"
                with closing(sqlite3.connect(raw)) as connection:
                    (tensor_memory_trace if name == "tensor_memory" else trace)(connection)
                    connection.commit()
                with closing(sqlite3.connect(":memory:", uri=True)) as reduced:
                    cuda.extract(reduced, raw, invocations=name == "tensor_memory")
                    db.write_bytes(reduced.serialize())
                raw.unlink()
                manifest["files"][db.name] = analyze.digest(db)

        path = self.output / "run.json"
        analyze.write(path, manifest)
        (self.output / "run.sha256").write_text(analyze.digest(path))
        return manifest

    def test_protocol(self):
        self.assertEqual(workloads.DEFAULTS, ["pages", "transfers", "matrix"])
        for names, adapters in [([], ["Mosaic"]), (["matrix"], ["CuTile"]), (["matrix"], ["Triton", "Mosaic"]),
                                (["tensor_memory"], ["Triton"]), (["matrix", "tensor_memory"], ["Mosaic", "CuTile"]),
                                (["pages", "pages"], ["Mosaic"]), (["pages"], ["CuTile", "CuTile"])]:
            with self.subTest(names=names, adapters=adapters), self.assertRaises(ValueError):
                workloads.protocol(names, adapters, False)

    def test_features(self):
        self.assertEqual(workloads.features(workloads.DEFAULTS, check=True), "")
        self.assertEqual(workloads.features(workloads.DEFAULTS), "benchmark-cuda")
        names = ["matrix", "tensor_memory"]
        self.assertEqual(workloads.features(names, check=True), "benchmark-tensor-memory")
        self.assertEqual(workloads.features(names), "benchmark-cuda,benchmark-tensor-memory")
        manifest = request("tensor_memory")
        manifest["device"]["features"] = "benchmark-cuda"
        with self.assertRaisesRegex(ValueError, "unexpected Cargo features"):
            analyze.provenance(manifest)

    def test_validate(self):
        plan = request()["plan"]
        job = plan["jobs"][0]
        case = plan["cases"]["pages"]
        text = log(job)
        rows = text.splitlines()

        for bad in (text.replace("adapter CuTile", "adapter Mosaic"), text.replace("12.1", "12.0"),
                    text.replace(SUCCESS, "FAILED"), text + "\npanicked at failed reference check",
                    text.replace("false", "true"), text.replace("[1, 3", "[3, 1"),
                    text.replace('"elapsed_ns": 1000', '"elapsed_ns": 389'),
                    text.replace('"wait_ns": [2,', '"wait_ns": [3,'),
                    "\n".join([*rows[:1], rows[2], rows[1], *rows[3:]]), "\n".join([*rows, *rows[1:4]]),
                    "\n".join([rows[0], SUCCESS]), text.replace('"step_ns": [10, ', '"step_ns": [', 1)):
            with self.subTest(text=bad[:80]), self.assertRaises(ValueError):
                workloads.validate(job, case, "12.1", bad)

        # A valid one-adapter log must fail a request for two, even when the test exits successfully.
        extra = dict(case, adapters=["CuTile", "Mosaic"])
        with self.assertRaisesRegex(ValueError, "CUDA adapter"):
            workloads.validate(job, extra, "12.1", text)

    def test_validate_matrix(self):
        manifest = self.collect("matrix")
        report = analyze.evaluate(self.output, manifest)
        rows = report["comparisons"]
        self.assertEqual(len(rows), 81)
        self.assertEqual([r for r in rows if r["status"] == "unsupported"], [
            dict(workload="matrix", adapter="Mosaic", tiles=32, variant="direct", status="unsupported")
        ])
        self.assertEqual(report["trials"]["0-matrix-0-A"][0]["metrics"]["host_median_ns"], 16.5)

        job = manifest["plan"]["jobs"][0]
        text = log(job)
        finite = [line for line in text.splitlines() if '"loop' not in line and '"window_pair"' not in line]
        for bad in (text.replace("50000", "49152"), text.replace('"poll_ns": null', '"poll_ns": 1'),
                    text.replace('"requested_depth": 2', '"requested_depth": 0'),
                    text.replace('"window": 4', '"window": 2'),
                    "\n".join(line for line in text.splitlines() if '"tiles": 8' not in line),
                    "\n".join(finite)):
            with self.assertRaises(ValueError):
                workloads.validate(job, manifest["plan"]["cases"]["matrix"], "12.1", bad)

    def test_evaluate(self):
        manifest = self.collect("transfers")
        report = analyze.replay(self.output)
        self.assertEqual(len(report["trials"]), 12)
        for row in report["comparisons"]:
            self.assertEqual(row["baseline_over_working"], [2.0] * 4)
            self.assertEqual(row["baseline_over_baseline"], [1.0] * 2)
        self.assertEqual(len(report["comparisons"]), 3)
        manifest["plan"]["jobs"].reverse()
        with self.assertRaisesRegex(ValueError, "trial order"):
            analyze.evaluate(self.output, manifest)

    def test_tensor_memory(self):
        manifest = self.collect("tensor_memory")
        report = analyze.replay(self.output)
        self.assertEqual([row["variant"] for row in report["comparisons"]], [
            "product/tmem", "product/xla", "sum_of_products/tmem", "sum_of_products/default",
            "sum_of_products/shared", "sum_of_products/specialized", "sum_of_products/xla",
        ])
        self.assertEqual({row["metric"] for row in report["comparisons"]}, {"host_median_ns"})

        job = manifest["plan"]["jobs"][0]
        self.assertEqual(job["env"]["RYFT_KERNEL_TENSOR_MEMORY"], "forward")
        self.assertEqual(report["trials"][job["id"]][0]["metrics"]["host_median_ns"], 16.5)

        text = log(job)
        lines = text.splitlines()
        for bad in ("\n".join(lines[0:1] + lines[2:]), "\n".join([lines[0], lines[2], lines[1], *lines[3:]]),
                    text.replace("false", "true"), text.replace('"rows": 128', '"rows": 64'),
                    text.replace('"host_ns": [1, ', '"host_ns": ['), text.replace('"reload_ns": 50', '"reload_ns": 0'),
                    text.replace(DIGEST, "b" * 64), text.replace(DIGEST, "c" * 64, 1), text + "\npages {}"):
            with self.subTest(text=bad[:80]), self.assertRaises(ValueError):
                workloads.validate(job, manifest["plan"]["cases"]["tensor_memory"], "12.1", bad)

        # Even a consistent pair of implementations must use the same samples in later trials.
        path = self.output / (job["id"] + ".log")
        path.write_text(text.replace(DIGEST, "d" * 64))
        manifest["files"][path.name] = analyze.digest(path)
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            analyze.evaluate(self.output, manifest)

    def test_tensor_memory_profile(self):
        manifest = self.collect("tensor_memory", profile=True)
        report = analyze.replay(self.output)
        self.assertEqual(report["comparisons"], [])
        job = manifest["plan"]["jobs"][0]
        rows = report["trials"][job["id"]]

        # The XLA sum spans both launches, including the gap between them.
        self.assertEqual([row["metrics"]["device_p95_ns"] for row in rows], [10, 11, 10, 11, 12, 13, 114])
        with closing(sqlite3.connect(self.output / (job["id"] + ".sqlite"))) as db:
            for fault in ("UPDATE Devices SET uuid = '2'",
                          "DELETE FROM DriverCalls WHERE start=(SELECT max(start) FROM DriverCalls)",
                          "DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start="
                          "(SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1)",
                          "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=CASE bytes WHEN 4096 THEN 1024 ELSE 4096 END "
                          "WHERE start IN (SELECT start FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start LIMIT 2)",
                          "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=0 WHERE bytes=16384",
                          "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1",
                          "UPDATE DriverCalls SET shared=999 WHERE start=(SELECT min(start) FROM DriverCalls "
                          "WHERE thread=1 AND shared=0)"):
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    db.execute(fault)
                    workloads.validate(job, manifest["plan"]["cases"]["tensor_memory"], "12.1", log(job), db, "GPU-1")
                db.rollback()

    def test_evaluate_inputs(self):
        manifest = self.collect()
        path = self.output / "0-pages-1-B.log"
        path.write_text(path.read_text().replace(DIGEST, "c" * 64))
        with self.assertRaisesRegex(ValueError, "changed .*log"):
            analyze.replay(self.output)
        manifest["files"][path.name] = analyze.digest(path)
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            analyze.evaluate(self.output, manifest)

    def test_evaluate_profile(self):
        self.collect(profile=True)
        report = analyze.replay(self.output)
        self.assertEqual(report["comparisons"], [])
        direct, batched, _ = (trial["metrics"] for trial in report["trials"]["0-pages-0-A"])
        self.assertEqual(direct["launches"], 39 * 3)
        self.assertGreater(direct["kernel_ns"], 0)
        self.assertEqual(direct["upload_to_kernel_ns"], 39 * 3)
        self.assertEqual(batched["upload_to_kernel_ns"], 39 * 9)
        (self.output / "0-pages-0-A.sqlite").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "changed .*sqlite"):
            analyze.replay(self.output)

    def test_matrix_launch_rotation(self):
        # Two distinct schedules trade places on alternate rounds. Validation and warmups take longer.
        rows = [dict(batches=1024, shared_bytes=n) for n in (256, 512)]
        trace = self.output / "matrix.sqlite"
        with closing(sqlite3.connect(trace)) as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (1, 'ryft_kernel_mosaic_gpu_kernel');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, gridX, gridY, gridZ, shortName,
                    graphNodeId, registersPerThread, staticSharedMemory, dynamicSharedMemory);
            """)

            for invocation, first in enumerate([0, *range(36), 0, 0]):
                for offset in range(2):
                    index = (first + offset) % 2
                    start = (2 * invocation + offset) * 100
                    duration = 90 if invocation < 5 or invocation >= 37 else 20 + 10 * index
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1024, 1, 1, 1, 0, 32, 0, ?)",
                               (start, start + duration, rows[index]["shared_bytes"]))
            db.commit()

        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            workloads.matrix.extract(db, trace)
            workloads.matrix.attach(db, [rows])
            self.assertEqual([row["device_median_ns"] for row in rows], [20, 30])

            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET dynamicSharedMemory = 0 WHERE start = 0")
            with self.assertRaisesRegex(ValueError, "inconsistent matrix launch resources"):
                workloads.matrix.attach(db, [rows])

    def test_replay(self):
        manifest = self.collect()
        (self.output / "other.log").touch()
        with self.assertRaisesRegex(ValueError, "unexpected result files"):
            analyze.replay(self.output)
        manifest["inputs"]["fixtures"] = "0" * 64
        analyze.write(self.output / "run.json", manifest)
        with self.assertRaisesRegex(ValueError, "changed run manifest"):
            analyze.replay(self.output)

    def test_replay_previous_tools(self):
        manifest = self.collect()
        report = analyze.replay(self.output)
        manifest["tools"]["run.py"] = DIGEST
        path = self.output / "run.json"
        analyze.write(path, manifest)
        (self.output / "run.sha256").write_text(analyze.digest(path))
        analyze.write(self.output / "report.json", report)
        self.assertEqual(analyze.replay(self.output), report)
        report["comparisons"][0]["median_ratio"] = 5
        analyze.write(self.output / "report.json", report)
        with self.assertRaisesRegex(ValueError, "reconstructed report differs"):
            analyze.replay(self.output)

    def test_snapshot(self):
        # Only the two compared packages are present in this export. Neither tree has Git history.
        root = self.output / "working"
        baseline = self.output / "before"
        for path in run.SOURCES:
            for tree in (root, baseline):
                (tree / path).mkdir(parents=True)
                (tree / path / "lib.rs").write_text(f"// {tree.name}")
        for name in ("Cargo.lock", "rust-toolchain.toml", "LICENSE-APACHE", "LICENSE-MIT", "NOTICE"):
            (root / name).touch()
        members = ["crates/ryft-kernels", "crates/ryft-macros"]
        (root / "Cargo.toml").write_text(f'[workspace]\nmembers = {json.dumps([*members, "crates/other"])}\n')
        package = Path("crates/ryft-kernels")
        (root / package / "Cargo.toml").write_text("[features]\n[dev-dependencies]\n")

        tools = root / package / "tools/benchmarks"
        (tools / "kernels").mkdir(parents=True)
        (tools / "kernels/attention.rs").write_text("// local fixture")
        (tools / "benchmark.toml").write_text(
            '[[test]]\nname = "bench"\n[features]\ngpu = []\n[dev-dependencies]\nadapter.workspace = true\n'
        )

        original = analyze.tree_digest(root)
        with patch.object(run, "ROOT", root):
            inputs = run.snapshot(self.output, None, baseline)
        self.assertEqual(analyze.tree_digest(root), original)
        self.assertEqual(inputs["attention"], analyze.digest(tools / "kernels/attention.rs"))
        self.assertEqual(inputs["sources"]["A"], analyze.tree_digest(baseline))
        self.assertNotEqual(inputs["sources"]["A"], inputs["sources"]["B"])

        workspace = self.output / "workspace"
        self.assertEqual(tomllib.loads((workspace / "Cargo.toml").read_text())["workspace"]["members"], members)
        manifest = tomllib.loads((workspace / package / "Cargo.toml").read_text())
        self.assertEqual(manifest, {"test": [{"name": "bench"}], "features": {"gpu": []},
                                    "dev-dependencies": {"adapter": {"workspace": True}}})

    def test_machine(self):
        # CUDA ordinal zero is physical GPU 4 in this allocation. The other device has different capabilities.
        devices = "0, GPU-abc, NVIDIA GB10, 12.1, 590\n4, GPU-def, NVIDIA B200, 10.0, 600"
        commands = {"nvidia-smi": devices, "rustc": "rustc", "cargo": "cargo", "nsys": "nsys"}
        expected = dict(index=4, uuid="GPU-def", name="NVIDIA B200", capability="10.0", driver="600",
                        compiler="rustc", cargo="cargo", cpu_affinity=[1, 2], rustflags=None)

        with (patch.dict(run.os.environ, {"CUDA_VISIBLE_DEVICES": "4"}, clear=True),
              patch.object(run.os, "sched_getaffinity", create=True, return_value={2, 1}),
              patch.object(run, "command", side_effect=lambda name, *args: commands[name]),
              patch.object(run, "visible_gpus", return_value={"GPU-def"}) as visible):
            self.assertEqual(run.machine(False), expected)
            for hidden in ("0", "GPU-abc", "GPU-d", "8"):
                with self.subTest(gpu=hidden), self.assertRaisesRegex(ValueError, "visible physical GPU"):
                    run.machine(False, hidden)

            visible.return_value = {"GPU-def", "GPU-abc"}
            with self.assertRaisesRegex(ValueError, "--gpu"):
                run.machine(False)
            self.assertEqual(run.machine(False, "4"), expected)
            self.assertEqual(run.machine(True, "GPU-def"), dict(expected, nsys="nsys"))

            visible.return_value = set()
            with self.assertRaisesRegex(ValueError, "no CUDA devices"):
                run.machine(False)

    def test_invoke(self):
        manifest = request()
        job = manifest["plan"]["jobs"][0]
        (self.output / "workspace").mkdir()
        executable = self.output / "test-A"
        executable.write_text(f'#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES"\necho "{SUCCESS}"\nexit 1\n')
        executable.chmod(0o700)
        profiler = self.output / "nsys"
        profiler.write_text('#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES"\nexec ../test-A\n')
        profiler.chmod(0o700)

        with patch.dict(run.os.environ, {"CUDA_VISIBLE_DEVICES": "1,2", "PATH": str(self.output)}):
            for profile in (False, True):
                output = self.output / ("profile" if profile else "ordinary")
                output.mkdir()
                with self.assertRaises(subprocess.CalledProcessError):
                    run.invoke(self.output, output, job, manifest["device"], profile)

                expected = ["GPU-1", "GPU-1", SUCCESS] if profile else ["GPU-1", SUCCESS]
                self.assertEqual((output / "0-pages-0-A.partial").read_text().splitlines(), expected)
                self.assertFalse((output / "0-pages-0-A.log").exists())
            self.assertEqual(run.os.environ["CUDA_VISIBLE_DEVICES"], "1,2")

    def test_invoke_tensor_memory(self):
        manifest = request("tensor_memory")
        job = manifest["plan"]["jobs"][0]
        with patch.object(run.subprocess, "run") as launch:
            run.invoke(self.output, self.output, job, manifest["device"], False)
        self.assertEqual(launch.call_args.args[0][1:],
                         ["--exact", "kernels::tensor_memory::test_tensor_memory_on_cuda", "--nocapture",
                          "--test-threads=1", "--include-ignored"])
        self.assertEqual(launch.call_args.kwargs["env"]["RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS"], "1")

    def test_boundary_comparison(self):
        # A provider with one bad held-out result cannot set the performance target.
        shared = dict(seeds=DIGEST, held_out="b" * 64)
        providers = [
            dict(provider=name, visible="GPU-1", device="B200", jax="1", jaxlib="1",
                 errors=[0, 0, failures, 0], samples_ns=[latency] * 96, **shared)
            for name, latency, failures in (("xla", 80, 0), ("cudnn", 20, 1))
        ]
        rows = []
        for backend in ("Triton", "CuTile"):
            for name, latency in (("scores", 105), ("fused", 70), ("unrolled", 80)):
                ordinary = dict(name="ordinary", samples_ns=[100] * 96)
                explicit = dict(name=name, samples_ns=[latency] * 96, compiler_reports=[{}])
                rows.append(dict(backend=backend, workload=name, candidates=[ordinary, explicit],
                                 identity=backend + name, winner=name if latency < 100 else "ordinary",
                                 cache_hit=True, held_out_hits=2, persistent_hits=2 if latency < 100 else 1,
                                 prepare_ns=101, **shared))
        for i in range(6):
            suffix = f"{i}{'fr'[i % 2]}"
            order = -1 if i % 2 else 1
            log = "".join(f"boundary {json.dumps(row)}\n" for row in rows[::order])
            (self.output / f"bs-{suffix}").write_text(log + SUCCESS)
            path = self.output / f"jax-{suffix}"
            path.write_text("\n".join(map(json.dumps, providers[::order])))

        report = analyze_boundary.analyze(self.output)
        self.assertEqual(report["control"], "xla")
        self.assertEqual(report["rejected"], ["cudnn"])
        fused = report["results"]["Triton/fused"]
        self.assertEqual(fused["break_even_calls"], 11)
        self.assertEqual(fused["interval"], [0.125, 0.125])
        self.assertIsNone(report["results"]["CuTile/unrolled"]["break_even_calls"])
        schedule = report["results"]["CuTile/unrolled"]["against_bounded_loop"]
        self.assertEqual(schedule["saving_ns"], -10)

        original = path.read_text()
        for malformed in (original.replace(DIGEST, "c" * 64), original.splitlines()[0],
                          original.replace("80, 80", "80", 1)):
            path.write_text(malformed)
            with self.assertRaises(ValueError):
                analyze_boundary.analyze(self.output)

    def test_worker_control(self):
        for order in workers.ORDERS:
            lines = ["tasks,workers,mode,round,generation,policy,elapsed_ns"]
            policies = workers.POLICIES[::-1] if order.startswith("reverse") else workers.POLICIES
            for tasks in (17, 77):
                for mode in ("resident", "fresh"):
                    for iteration in range(40):
                        first = iteration % 8
                        for policy in policies[first:] + policies[:first]:
                            elapsed = 99 if policy in ("tickets", "continuous") else 100
                            if policy == "tickets" and mode == "fresh" and order == "forward2":
                                elapsed = 100
                            lines.append(f"{tasks},4,{mode},{iteration},{iteration % 2},{policy},{elapsed}")
            path = self.output / f"workers-{order}.csv"
            path.write_text("\n".join(lines))

        results = workers.compare(self.output)
        self.assertTrue(results["17/resident"]["tickets_improved"])
        self.assertFalse(results["17/fresh"]["tickets_improved"])
        self.assertTrue(results["77/fresh"]["continuous_improved"])

        for malformed in (lines[:-1], [lines[0], lines[2], lines[1], *lines[3:]]):
            path.write_text("\n".join(malformed))
            with self.assertRaises(ValueError):
                workers.compare(self.output)


if __name__ == "__main__":
    unittest.main()
