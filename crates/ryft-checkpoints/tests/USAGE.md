# Checkpoint Integration Tests

## Profile a Distributed Restore

Use [the broadcast integration test](test_broadcast.rs) to check which host reads the checkpoint and whether a GPU
restore copies any data back to the host. Run the commands from the repository root.

### Local Check

```sh
timeout 600 cargo test -p ryft-checkpoints --features xla --test test_broadcast -- --nocapture
```

Two CPU clients exchange data over loopback. Each takes a turn reading a shared Safetensors checkpoint. The test checks
the restored bytes, device placement, storage requests and cleanup. Separate tests exercise the GPU trace parser with
synthetic events. The two-host test stays ignored.

### Two GPU Hosts

Use two machines with the same checkout, matching GPU backends, one visible GPU each, permission to profile device
activity and a writable directory mounted at the same absolute path. The coordinator address must reach host 0 from both
hosts. Use a fresh port for each run. Leave other profilers off.

For CUDA 13, build on both hosts first so compilation time does not count against the rendezvous timeout.

```sh
export RYFT_GPU=cuda
export CUDA_VISIBLE_DEVICES=0
export RYFT_COORDINATOR=10.0.0.1:24680
export RYFT_CHECKPOINT_DIRECTORY=/shared/ryft
timeout 600 cargo test -p ryft-checkpoints --features cuda-13 --test test_broadcast --no-run
```

Replace the address and directory with your own. Export `RYFT_PROCESS_INDEX` with value `0` on the coordinator and `1`
on the other host. Start this command on both hosts together.

```sh
timeout 600 cargo test -p ryft-checkpoints --features cuda-13 --test test_broadcast -- \
    --ignored --exact test_context_load_and_broadcast_on_two_hosts --nocapture
```

For CUDA 12, use `cuda-12` in both commands. For ROCm, use `rocm-10`, `RYFT_GPU=rocm` and `ROCR_VISIBLE_DEVICES=0` in
place of the CUDA settings. Host 0 creates a temporary subdirectory and removes it after both participants finish. If
one process stops during a collective, stop its peer before retrying.

### Reading the Report

Each process prints results for both reader assignments after warming up the collective. Check that both hosts pass.

- The independent load includes a deliberate download. Each GPU must report 1,048,832 bytes in each direction.
- In the collective only the reader uploads 1,048,832 bytes. The receiver skips four 256 KiB reads and one 256-byte
  read and uploads no bytes. Both read metadata. Neither downloads data until verification after capture.
- When supported, `bytes_in_use` and `peak_bytes_in_use` include every allocation on the device. Run on idle devices.
  The test requests a reset before each capture. Plugins without reset support may report a cumulative peak.
- `count`, `bytes` and `duration_ps` sum GPU copy events in each direction. Durations can overlap. These counters
  exclude device-to-device traffic and do not measure network bandwidth. If the control misses a transfer, check device
  profiling permissions and the PJRT profiler diagnostics.
- `load` measures the checkpoint operation, including `barrier` time. The deliberate control download and output
  verification are outside that timing. The test prints summaries to standard output and keeps no trace files.

## Benchmark Object Storage

Use [the object-store benchmark](test_object_store.rs) to compare saving, restoring all four arrays and restoring just
the first array. Run the following command from the repository root to check the workload and cleanup in memory.

```sh
timeout 600 cargo test -p ryft-checkpoints --features object-store,zarr --test test_object_store
```

### Live Run

Choose an existing bucket or container and a dedicated, writable prefix. Use a client with read, list, write, multipart
upload and delete permissions there. Pass provider settings through the environment. Keep credentials out of the URL.

| Store | Cargo feature | Example destination | Settings |
| --- | --- | --- | --- |
| Amazon S3 | `object_store/aws` | `s3://bucket/ryft-bench` | `AWS_*` |
| Google Cloud Storage | `object_store/gcp` | `gs://bucket/ryft-bench` | `GOOGLE_*` |
| Azure Blob Storage | `object_store/azure` | `az://container/ryft-bench` | `AZURE_*` |

The following example uses S3. Replace the URL and select the matching feature. Cargo 1.97 or newer can resolve the
optional provider dependencies in a separate lockfile. Reuse that file for comparable runs.

```sh
mkdir -p target/checkpoint-bench
export RYFT_OBJECT_STORE_URL=s3://bucket/ryft-bench
CARGO_RESOLVER_LOCKFILE_PATH="$PWD/target/checkpoint-bench/Cargo.lock" \
    timeout 600 cargo test --release -p ryft-checkpoints --features object-store,object_store/aws,zarr \
    --test test_object_store -- --ignored --exact test_benchmark_live --nocapture
```

Each format runs one warmup and three measured rounds. The 16 MiB write limit gives streamed files 8 MiB parts. The
single Safetensors file requires a multipart upload. Indexed Safetensors writes one file per 4 MiB array. Zarr writes
one chunk per array. Omit `zarr` to compare just the Safetensors formats.

Allow 64 MiB of writes and 80 MiB of reads per format, plus metadata and retries. Provider charges can apply. Each round
creates a random `ryft-benchmark-*` child and removes it after the reads. A forced stop can leave objects or unfinished
multipart uploads. Check the benchmark prefix before retrying.

### Reading the Measurements

Compare samples for the same operation. `ms` is the total operation time. On save, `publication_ms` is the portion spent
writing final metadata and publishing the checkpoint. `payload_mib_s` divides useful array bytes by elapsed time,
excluding validation and cleanup. `reads` and `writes` count checkpoint requests. An upload counts once even when split
into several parts. Listings, size queries and provider retries are excluded. `bytes_read` and `bytes_written` include
metadata. `peak_reserved_bytes` measures temporary space reserved by Ryft. A successful run also verifies both restores
against the original bytes.

## Benchmark Replication Across Two Nodes

[The replication test](test_replication.rs) uses two independent in-memory stores by default. Run it from the
repository root to check recovery, corruption, durable fallback, store selection and cleanup without network access.

```sh
timeout 600 cargo test -p ryft-checkpoints --features object-store --test test_replication
```

For a live run, [deploy one S3 service per node](../README.md#replicating-across-node-local-disks). Use a dedicated
scratch prefix in identically named buckets on the two servers. Supply the region and credentials for both through
the same `AWS_*` settings. Keep credentials out of URLs. The benchmark uses the CPU XLA runtime for coordination.
Restrict the coordinator port to the two hosts on a trusted network. No shared mount or accelerator is required.

On both hosts, replace the example addresses and bucket below. Use the same revision and Cargo 1.97 or newer.
Build first so neither process waits for the other to compile. Keep the provider dependencies in a separate lockfile.

```sh
export RYFT_COORDINATOR=10.0.0.1:24680
export RYFT_SNAPSHOT_ENDPOINT_0=https://node-a:9000
export RYFT_SNAPSHOT_ENDPOINT_1=https://node-b:9000
export RYFT_OBJECT_STORE_URL=s3://snapshots/ryft-bench
mkdir -p target/replication-bench
export CARGO_RESOLVER_LOCKFILE_PATH="$PWD/target/replication-bench/Cargo.lock"
timeout 600 cargo test --release -p ryft-checkpoints --features xla,object-store,object_store/aws \
    --test test_replication --no-run
```

In those shells, export `RYFT_PROCESS_INDEX=0` on the coordinator and `RYFT_PROCESS_INDEX=1` on the other host.
Start this command on both hosts together.

```sh
timeout 600 cargo test --release -p ryft-checkpoints --features xla,object-store,object_store/aws \
    --test test_replication -- --ignored --exact test_benchmark_live --nocapture
```

Process 0 conditionally creates a distinct marker on each server and checks that duplicate creation fails. Both
processes check the marker order. A warmup and three measured rounds each save a 16 MiB byte array, a shared step
and a different input cursor per process. Only the local tier accepts this step. To simulate losing the first disk,
both readers reopen with an empty in-memory store in its place. They must select the second server and restore every
value. The unused durable directory shares the second server for this test only.

Compare the slower process for each sample and phase. `replicate` includes staging, copying, verification and
publication. `recover` finds and verifies the surviving copy. `restore` loads its values. Each line reports elapsed
and barrier time, logical payload throughput, Ryft read and write counts, bytes and peak reserved memory. The counts
exclude provider overhead and retries. Opening the checkpointer, comparing results and cleanup are outside the timings.
Replication and individual barrier waits each have a 90-second timeout.

Allow at least 64 MiB of writes per server across all four rounds, plus metadata. The primary reads both copies
during replication and both processes read the survivor twice per round. The benchmark prints the random directory name
under `<prefix>/replication/`. The primary removes only the directories it claimed after both readers finish. If a
process dies or cleanup fails, stop both processes before removing that directory and any incomplete multipart uploads
on each server.

## Validate Conditional Writes

The [locking test](test_locking.rs) checks that only one of two writers can replace the same version of a record. Each
writer takes a turn holding the lock. The other writer must see the previous record and fail to acquire that lock. After
each race, both writers check the winning bytes, the empty lock file and the removal of a partial write.

### Local Check

Run the following command from the repository root. The Windows CI job runs the same tests, including recovery after a
sharing violation and release of a lock when a process exits.

```sh
timeout 600 cargo test --locked -p ryft-checkpoints --lib --test test_locking -- \
    test_local_file_system_compare_and_swap test_lock_record_process_exit test_lock_error test_publish_concurrent_edits
```

### Two Clients of a Shared File System

Use two hosts with the same checkout and the NFS or SMB mount options that checkpoint writers will use. Both clients
need permission to create directories and to read, write, rename and remove files in the same scratch directory. Build
on both hosts first.

```sh
timeout 600 cargo test --locked -p ryft-checkpoints --test test_locking --no-run
```

Choose a new directory name under the scratch directory. Writer 0 creates it. Use the path to that same directory on
each client, even if the mount points differ. Set `RYFT_LOCK_WRITER` to `0` on one host and `1` on the other. Start both
commands within 90 seconds of each other.

```sh
export RYFT_LOCK_DIRECTORY=/mnt/shared/scratch/ryft-lock-run-1
export RYFT_LOCK_WRITER=0
timeout 600 cargo test --locked -p ryft-checkpoints --test test_locking -- \
    --ignored --exact test_local_file_system_compare_and_swap_shared
```

For a Windows client running writer 1 in PowerShell, use the corresponding share path. Set the job timeout to ten
minutes in the runner.

```powershell
$env:RYFT_LOCK_DIRECTORY = '\\server\share\scratch\ryft-lock-run-1'
$env:RYFT_LOCK_WRITER = '1'
cargo test --locked -p ryft-checkpoints --test test_locking -- `
    --ignored --exact test_local_file_system_compare_and_swap_shared
```

Both hosts must report one passing test. A timeout can mean that the other writer failed or that a directory change was
invisible to the other client. Check both logs before using the mount for concurrent writes. Remove the run directory
after both processes exit. Use a fresh name for each run.

A local run checks contention between processes on one host. Repeat the two-host check for each client, server and mount
configuration. The test does not cover server failover or recovery after a network partition.
