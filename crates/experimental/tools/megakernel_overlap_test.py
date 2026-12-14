"""Validate bounded request schedules and device overlap using deterministic CPU fixtures."""

import json
import sqlite3
import unittest
from contextlib import closing

from megakernel_overlap import analyze, controls, overlap, owners, trials

MASKS = [mask for mask in [1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 3] * 3 for _ in range(4)]


def records(reverse=False, workloads=("Pages", "Vector")):
    """Fill the pipeline, finish each group in reverse order and repeat until all requests drain."""
    result = []
    for workload in workloads:
        pages = workload == "Pages"
        indices = range(156 if pages else 24)
        for depth in ((4, 1) if reverse else (1, 4)):
            start = [100 * (i // depth) + 10 * (i % depth) + 2 for i in indices]
            result.append(dict(
                backend="CuTile", workload=workload, reverse=reverse, depth=depth, peak=depth, retries=0,
                elapsed_ns=len(indices) * 100 // depth, masks=MASKS.copy() if pages else [],
                arrival_ns=[400 * (i // 4) // depth if pages else 0 for i in indices],
                submit_ns=start, queued_ns=[t + 3 for t in start],
                finish_ns=[100 * (i // depth) + 80 - 5 * (i % depth) for i in indices],
            ))
            if not pages:
                result[-1].update(bytes=4194304, grid=8192)
    return result


def log(measurements):
    """Render one successful process log with an optional diagnostic before the JSON records."""
    lines = ["overlap finished validation", *["overlap " + json.dumps(r) for r in measurements]]
    return "\n".join([*lines, "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"])


def dispatch(reverse=False):
    """Submit four requests per tick and drain them in reverse order after all callbacks start."""
    policies = [
        ("dense", 0, False), ("dense", 4, False), ("dense", 0, True), ("dense", 4, True),
        ("prepared", 4, False), ("prepared", 4, True), ("rows", 4, False), ("grouped", 4, False),
    ]
    data = []
    for path, workers, direct in policies[::-1] if reverse else policies:
        starts = [400 * (i // 4) + (10 if workers else 100) * (i % 4) + 2 for i in range(156)]
        ends = [400 * (i // 4) + 390 - 3 * (i % 4) for i in range(156)]
        data.append(dict(
            backend="CuTile", workload="Pages", reverse=reverse, depth=4, peak=4, retries=2,
            elapsed_ns=15600, masks=MASKS, short=True, phase2=True, path=path, workers=workers,
            direct=direct, raw_copies=144 if direct else 0, startup_ns=33, program_ns=150, scratch_bytes=2048,
            marker_ns=[0, 1, 15601, 19001], host_bytes=4 * (24592 + 16384) + 16384 * (path == "rows"),
            slot_retries=1, occupancy=[1, 2, 3, 4] * 39,
            worker_tid=[101, 102, 103, 104] * 39 if workers else [101] * 156,
            arrival_ns=[400 * (i // 4) for i in range(156)], submit_ns=starts, pack_ns=[t + 1 for t in starts],
            handoff_ns=[t + 2 for t in starts], queued_ns=[t + (3 if workers else 59) for t in starts],
            worker_ns=[t + 3 for t in starts], upload_ns=[t + 4 for t in starts],
            uploaded_ns=[t + 6 for t in starts], launched_ns=[100 * i + 40 for i in range(156)],
            copy_ns=[100 * i + 60 for i in range(156)], wait_ns=[t - 4 for t in ends],
            wake_ns=[t - 2 for t in ends], publish_ns=[t - 1 for t in ends], finish_ns=ends,
        ))
    return data


def resident(reverse=False):
    """One measured interval for each two-row resident program on the same adapter."""
    paths = ["dense", "unpacked", "rows", "grouped"]
    if reverse:
        paths.reverse()
    return "\n".join("overlap_control " + json.dumps(dict(
        backend="CuTile", reverse=reverse, path=path, mask=3, elapsed_ns=900, startup_ns=66,
        scratch_bytes=1024, step_ns=[25] * 32, marker_ns=[0, 50, 950, 1000],
    )) for path in paths)


def trace(db, measurements):
    """Separate the requests on the GPU. Only the weight updates overlap kernels by default."""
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
        CREATE TABLE RequestAPI(start, end, correlation, tid);
        INSERT INTO StringIds VALUES (1, 'fusion'), (2, 'ryft_cutile_kernel'), (3, 'ryft_kernel'), (4, 'cuGraphLaunch');
    """)
    for index, record in enumerate(measurements):
        base = index * 20000
        pages = record["workload"] == "Pages"
        transfers = [(base, base + 1, 2, 1324), (base + 19000, base + 19001, 2, 1324)]
        launches = []
        for i, mask in enumerate(record["masks"] or [1] * 24):
            t = base + 100 * i
            transfers.append((t + 10, t + 20, 1, 24592 if pages else record["bytes"]))
            if pages and i in (51, 103):
                transfers.append((t + 35, t + 37, 1, 64))
            if not pages or i // 4 % 13 != 8:
                if record.get("path") == "rows":
                    transfers.extend((t + offset, t + offset + 5, 2, 8192)
                                     for offset in [60, 70][:mask.bit_count()])
                else:
                    transfers.append((t + 60, t + 70, 2, 16384 if pages else record["bytes"]))
            launches.append((t + 20, t + 25, 1, 1))
            if record.get("path") == "grouped" and mask == 3:
                launches.append((t + 30, t + 40, 2, 16))
            else:
                for offset in ([30, 45] if mask == 3 else [30]):
                    launches.append((t + offset, t + offset + 10, 2, 8 if pages else record["grid"]))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, 0, NULL, ?, ?, 1, 1, 128, 1, 1)",
                       launches)
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 2, 0, NULL, ?, ?)", transfers)


class OverlapTest(unittest.TestCase):
    """Compare queue evidence on the host with independent observations on the device."""

    def test_check_schedule(self):
        for index, field, value, message in [
            (0, "masks", [2] + MASKS[1:], "active rows"),
            (0, "retries", -1, "retry count"),
            (0, "peak", 4, "outstanding requests"),
            (0, "elapsed_ns", 100, "submission or completion order"),
            (1, "finish_ns", [100 * (i // 4) + 10 * (i % 4) + 7 for i in range(156)], "outstanding requests"),
            (1, "queued_ns", [1], "queued_ns samples"),
            (2, "grid", 0, "invalid grid"),
            (2, "bytes", 0, "invalid bytes"),
            (3, "bytes", 1024, "vector configuration"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                data = records()
                data[index][field] = value
                trials(log(data))
        for index, field, i, value, message in [
            (0, "finish_ns", 0, 110, "outstanding requests"),
            (1, "arrival_ns", 1, 1, "request arrivals"),
            (1, "arrival_ns", 4, 79, "tick arrived before drain"),
            (2, "arrival_ns", 0, 1, "request arrivals"),
            (3, "submit_ns", 1, 3, "submission or completion order"),
            (3, "queued_ns", 1, 76, "submission or completion order"),
        ]:
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                data = records()
                data[index][field][i] = value
                trials(log(data))

    def test_trials(self):
        data = records(True)
        second = [dict(r, backend="Mosaic") for r in data]
        self.assertEqual(trials(log(data + second)), data + second)
        self.assertEqual(trials(log(data[:2])), data[:2])
        self.assertEqual(trials(log(data[2:])), data[2:])
        for invalid in [[], data[1:], data[::-1], data + data, second + data, data + second[:2], data + records()]:
            with self.subTest(count=len(invalid)), self.assertRaises(ValueError):
                trials(log(invalid))
        with self.assertRaisesRegex(ValueError, "completed overlap test"):
            trials(log(data).replace("1 passed", "0 passed"))

    def test_trials_short(self):
        base = records(workloads=("Pages",))[1]
        data = [
            dict(base, short=True, workers=workers, direct=direct, startup_ns=11, raw_copies=144 if direct else 0)
            for direct in (False, True) for workers in (0, 4)
        ]
        for reverse in (False, True):
            ordered = [dict(r, reverse=reverse) for r in (data[::-1] if reverse else data)]
            with closing(sqlite3.connect(":memory:")) as db:
                trace(db, ordered)
                rows, samples = analyze(trials(log(ordered)), db)
            self.assertEqual([r["startup_ns"] for r in rows], [11] * 4)
            for field in ("workers", "direct", "raw_copies"):
                self.assertEqual([r[field] for r in rows], [r[field] for r in ordered])
            for field in ("workers", "direct"):
                self.assertEqual([s[field] for s in samples[::156]], [r[field] for r in ordered])
        for change, message in [
            (dict(raw_copies=143), "unverified readback"),
            (dict(workers=2), "incomplete"),
            (dict(startup_ns=-1), "unverified readback"),
            (dict(short=False), "inconsistent dispatch"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                trials(log([*data[:-1], dict(data[-1], **change)]))

    def test_overlap(self):
        # Two kernels share time with the same copy. The other copy fits exactly in a kernel gap.
        kernels = [dict(start=10, end=20), dict(start=15, end=25), dict(start=35, end=40)]
        copies = [dict(start=9, end=27, bytes=16), dict(start=27, end=35, bytes=16)]
        row = {}
        overlap(row, "upload", copies, kernels, kernels)
        self.assertEqual(row["upload_explicit_overlap_count"], 1)
        self.assertEqual(row["upload_explicit_overlap_ns"], 15)
        self.assertEqual(row["upload_all_overlap_fraction"], 15 / 26)

    def test_trials_phase2(self):
        for reverse in (False, True):
            data = dispatch(reverse)
            self.assertEqual(trials(log(data)), data)
        for field, value, message in [
            ("path", "invalid", "out-of-order"),
            ("slot_retries", 3, "packet slots"),
            ("host_bytes", 1, "retained bytes"),
            ("occupancy", [1] * 156, "queue occupancy"),
            ("marker_ns", [0, 1, 400, 900], "host marker"),
            ("worker_tid", [101], "worker_tid samples"),
            ("copy_ns", [0] * 156, "completion interval"),
            ("wait_ns", [0] * 156, "completion interval"),
        ]:
            data = dispatch()
            data[1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                trials(log(data))

    def test_host_work(self):
        rows, requests = analyze(dispatch())
        inline, workers = rows[:2]
        self.assertEqual(inline["host_submission_ns"], 32 * 156)
        # Per-tick overlapping workers submit over [8,40], [18,140], [28,240] and [38,340].
        self.assertEqual(workers["host_submission_ns"], 332 * 39)
        self.assertEqual(workers["host_packing_ns"], 156)
        self.assertEqual(workers["host_allocation_upload_p95_ns"], 2)
        self.assertEqual(workers["host_wait_ns"], 312)
        self.assertEqual(workers["drain_ns"], 10)
        self.assertEqual(workers["upload_padding_bytes"], 48 * 12296)
        self.assertEqual(workers["readback_padding_bytes"], 36 * 8192)
        self.assertEqual(rows[-2]["readback_padding_bytes"], 0)
        self.assertEqual(rows[-1]["grouped_pairs"], 108)
        self.assertEqual((requests[16]["outcome"], requests[32]["outcome"]), ("rejected", "cancelled"))
        self.assertEqual(requests[157]["host_submission_ns"], 122)
        self.assertEqual(requests[157]["occupancy"], 2)
        self.assertNotIn("worker_tid", requests[157])

    def test_owners(self):
        self.assertEqual(owners([[0, 1], [0, 1]], 1), [{0, 1}, {0, 1}])
        self.assertEqual(owners([[0], [0, 1], [1, 0], [0]], 2), [{0}, {1}, {1}, {0}])
        with self.assertRaisesRegex(ValueError, "no feasible assignment"):
            owners([[0], [0]], 1)

    def test_correlate(self):
        data = dispatch()
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, data)
            # Link one kernel and one upload directly. The other kernel has two possible workers.
            db.executescript("""
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=11 WHERE start=20030;
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=12 WHERE start=20130;
                UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET correlationId=13 WHERE start=20010;
                INSERT INTO RequestAPI VALUES (20024,20029,11,101), (20024,20029,12,101),
                    (20024,20029,12,102), (20007,20008,13,101);
            """)
            rows, requests = analyze(data, db)
        self.assertEqual(rows[1]["attributed_explicit_launches"], 1)
        self.assertEqual(rows[1]["attributed_uploads"], 39)
        self.assertEqual(rows[1]["attributed_readbacks"], 144)
        self.assertEqual(rows[1]["inferred_copies"], 38 + 144)
        self.assertEqual(rows[1]["unattributed_events"], 156 + 264 + 156 - 40)
        self.assertEqual(requests[156]["gpu_explicit_ns"], 10)
        self.assertEqual(requests[156]["gpu_covered_ns"], 30)
        self.assertEqual(requests[157]["gpu_explicit_ns"], 0)
        self.assertEqual(rows[-2]["readback_count"], 252)
        self.assertEqual(rows[-2]["readback_bytes"], 252 * 8192)
        self.assertEqual(rows[-1]["explicit_launches"], 156)

    def test_correlate_late_copy(self):
        data = dispatch()
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, data)
            # The first tick has already drained when this copy completes.
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=20399 WHERE start=20360")
            with self.assertRaisesRegex(ValueError, "no feasible assignment"):
                analyze(data, db)

    def test_controls(self):
        data = dispatch()
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, [])
            for i in range(4):
                base = i * 1000
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 0, 2, 0, NULL, 2, 1332)",
                               [(base, base + 1), (base + 950, base + 951)])
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,0,NULL,2,8,?,1,1,1,1)",
                               [(base + 10 * j, base + 10 * j + 5, 2 if i == 3 else 1)
                                for j in range(1, 33 if i == 3 else 65)])
            rows = controls(resident(), data, db)
            self.assertEqual([r["explicit_launches"] for r in rows], [64, 64, 64, 32])
            self.assertEqual([r["explicit_kernel_ns"] for r in rows], [320, 320, 320, 160])
            self.assertEqual(rows[0]["step_p99_ns"], 25)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (15,20,0,2,0,NULL,1,24592)")
            with self.assertRaisesRegex(ValueError, "resident graph, transfer"):
                controls(resident(), data, db)
        self.assertEqual(controls(resident(True), dispatch(True))[0]["path"], "grouped")
        with self.assertRaisesRegex(ValueError, "reordered resident"):
            controls(resident(True), data)
        with self.assertRaisesRegex(ValueError, "resident control samples"):
            controls(resident().replace("[25, 25", "[25", 1), data)

    def test_analyze(self):
        rows, samples = analyze(trials(log(records())))
        self.assertEqual([row["requests"] for row in rows], [156, 156, 24, 24])
        self.assertEqual(len(samples), 360)
        self.assertEqual([rows[0][f"latency_p{rank}_ns"] for rank in (50, 95, 99)], [180, 380, 380])
        self.assertEqual((rows[0]["service_p95_ns"], rows[0]["queue_p50_ns"]), (78, 102))
        self.assertEqual((samples[-1]["request"], samples[-1]["pending_ns"]), (23, 30))
        self.assertEqual(samples[-1]["latency_ns"], samples[-1]["queue_ns"] + samples[-1]["service_ns"])
        self.assertNotIn("kernel_ns", rows[0])

    def test_analyze_trace(self):
        data = records()
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, data)
            rows, _ = analyze(data, db)
        self.assertEqual([r["explicit_launches"] for r in rows], [264, 264, 24, 24])
        self.assertEqual([r["combined_all_overlap_ns"] for r in rows], [0] * 4)
        self.assertEqual([r["combined_explicit_overlap_count"] for r in rows], [0] * 4)
        pages = rows[0]
        self.assertEqual((pages["upload_count"], pages["htod_count"], pages["readback_count"]), (156, 158, 144))
        self.assertEqual(pages["combined_bytes"], 24592 * 156 + 16384 * 144)
        self.assertEqual(pages["uncovered_ns"], 18999 - 264 * 10 - 156 * 5 - 300 * 10)
        self.assertEqual(rows[3]["upload_bytes"], 24 * 4194304)
        self.assertIsNone(rows[3]["full_pool_copies"])

    def test_analyze_simultaneous_transfers(self):
        data = records(workloads=("Vector",))
        with closing(sqlite3.connect(":memory:")) as db:
            trace(db, data)
            # The first result and third input overlap the second explicit kernel and a separate fusion.
            db.executescript("""
                UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=20132,end=20142 WHERE start=20060;
                UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=20134,end=20144 WHERE start=20210;
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=20139,end=20146 WHERE start=20120;
            """)
            _, row = analyze(data, db)[0]
        self.assertEqual((row["upload_explicit_overlap_ns"], row["readback_explicit_overlap_ns"]), (6, 8))
        self.assertEqual(row["combined_explicit_overlap_ns"], 8)
        self.assertEqual(row["combined_all_overlap_ns"], 12)
        self.assertEqual(row["combined_explicit_overlap_count"], 2)
        self.assertEqual(row["combined_explicit_overlap_fraction"], 8 / 472)
        self.assertEqual(row["combined_all_overlap_fraction"], 12 / 472)
        self.assertEqual(row["uncovered_ns"], 18999 - 472 - (23 * 5 + 24 * 10 + 6) + 12)

    def test_analyze_invalid_trace(self):
        data = records(workloads=("Vector",))
        for change, message in [
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=0", "markers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=0 WHERE start=0", "invalid CUDA markers"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=19001 WHERE start=30", "crosses overlap marker"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=2 WHERE start=30", "graph kernel"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET graphNodeId=2 WHERE start=60", "graph transfer"),
            ("ALTER TABLE CUPTI_ACTIVITY_KIND_MEMCPY ADD COLUMN graphId INTEGER DEFAULT 5", "graph transfer"),
            ("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (20, 25, 7, 4, 0)", "graph launch"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=64 WHERE start=10", "packet or weight transfers"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=60", "result transfers"),
            ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=30", "kernel choices"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=8 WHERE start=30", "kernel choices"),
            ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=3 WHERE start=30", "kernel choices"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=20132 WHERE start=20110", "before input upload"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=20032 WHERE start=20060", "before kernel completion"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=135,end=145 WHERE start=60", "serial requests"),
            ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=41,end=46 WHERE start=110", "capacity"),
        ]:
            with self.subTest(change=change), closing(sqlite3.connect(":memory:")) as db:
                trace(db, data)
                db.execute(change)
                with self.assertRaisesRegex(ValueError, message):
                    analyze(data, db)


if __name__ == "__main__":
    unittest.main()
