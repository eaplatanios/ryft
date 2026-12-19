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
- The collective must upload the same number of bytes and download zero. Receivers upload placeholders. The test reads
  back each local shard for verification after profiling stops. The receiver skips four 256 KiB reads and one 256-byte
  read. Both processes still read metadata.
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
