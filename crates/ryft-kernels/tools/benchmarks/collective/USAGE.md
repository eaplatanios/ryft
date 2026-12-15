**Two-GPU All-Gather and Matrix Product**

---

*Measure how much communication a local matrix product can hide on one host.*

---

These optional controls compare JAX/XLA with NCCL and cuBLAS. They run independently of the
[single-GPU suite](../USAGE.md). The [Rust comparison](#run-the-ryft-provider) exercises the two-device provider in
`ryft-cuda`. An optional [cuTile kernel](peer.rs) performs the gather and product in one launch per GPU.

## Run

Use two idle peer-accessible GPUs in a single Linux allocation. Set `CUDA_VISIBLE_DEVICES` to the assigned pair in rank
order and use the same library paths throughout. [The runner](run.sh) expects Bash, GNU `timeout`, a C++17 compiler
(`CXX`, default `g++`) and the following local installations.

- `CUDA_HOME` points at the CUDA 13 toolkit with `include` and `lib64`. For a separate cuBLAS installation, set
  `CUBLAS_ROOT` to its directory with `include` and `lib` or `lib64`.
- `NCCL_ROOT` contains `include/nccl.h` and `lib/libnccl.so.2`.
- Activate a Python 3.11+ environment with NumPy, `ml_dtypes` and CUDA-enabled JAX. The B200 controls used CUDA 13.2,
  NCCL 2.32.7, JAX and jaxlib 0.12.1 and NumPy 2.5.5.
- For `--profile`, provide Nsight Systems (`nsys`) and the Python `nvtx` package.

Run from the repository root. Choose a new output directory outside the checkout. The script builds the
[native control](gather.cpp) there and runs each process with a 600-second timeout. It installs nothing.

```sh
tools=crates/ryft-kernels/tools/benchmarks/collective
out=$(mktemp -d)/results
bash "$tools/run.sh" "$out" --profile
```

Omit `--profile` for host measurements alone. The runner disables XLA command buffers and allocator preallocation and
sets `OPENBLAS_NUM_THREADS=8` for the host reference. It retains process JSON, compiled HLO, the native library, version
information and `summary.json` in the output directory. Profiling adds NVTX-tagged runs, raw Nsight reports and SQLite
exports. Inspect raw reports for local paths and process details before sharing them.

### Run the Ryft Provider

With the same two devices visible in the same order, run the Rust provider against those saved controls. Keep the Python
environment active, make `libnccl.so.2` and `libcublas.so.13` visible to the dynamic loader and use the repository's
Rust toolchain. The runner uses a private workspace containing the Ryft crates. It registers
[the measurement](provider.rs) as a temporary `ryft-cuda` test. By default it enables only `collectives`.

```sh
python3 -B "$tools/provider.py" "$out" > "$out/with-provider.json"
python3 -B "$tools/summarize.py" "$out" --provider
```

To include cuTile on two NVLink-connected B200s, add one flag to the first command.

- `--peer` adds direct reads.
- `--staged` adds direct and staged reads.
- `--local` adds both read schedules and a local matrix product with all inputs already resident.

Use `RYFT_CUTILE_TILEIRAS` to select a CUDA 13.5 or newer assembler with matching `ptxas` and NVVM. Each flag enables
`cutile` for the temporary target. The runner checks the physical UUIDs against `nvidia-smi topo -m`. With `--local` it
runs the library provider, direct reads, staged reads and the local product. It then repeats the selected cases in
reverse process order.

To compare scheduling choices, run `--local` with and without `--tuned`. Reuse the four control records from the same
devices. Each command writes its own `provider.json`.

```sh
for mode in default tuned; do
    mkdir "$out/$mode"
    cp "$out"/{native,xla}{,-reverse}.json "$out/$mode/"
done
python3 -B "$tools/provider.py" "$out/default" --local > "$out/default/summary.json"
python3 -B "$tools/provider.py" "$out/tuned" --local --tuned > "$out/tuned/summary.json"
```

The default schedule uses an unroll factor of one, leaves occupancy unspecified (`0`) and allows TMA stores. The tuned
schedule requests two resident blocks per multiprocessor in all three cuTile cases. It groups two iterations with
`#[unroll(2)]` only for the local product. Both gather kernels keep the original loop and disable TMA stores to
reserve shared memory for loads. Grouping their products increased compilation time on B200 without improving
execution. The runner overrides any inherited `RYFT_COLLECTIVE_TUNED` value. Offline analysis checks `unroll`,
`occupancy` and `tma_stores` in both orders and reports them for each case.

Each cuTile process makes one cold call, validates two generations, warms up six times, measures 36 resident calls and
repeats validation. Compilation includes the kernel definition. Each variant must produce the same cubin in both orders
and different cubins from the other variants. Direct reads add a four-byte rank scalar to each device's 256 MiB of
logical storage. Staging adds a 32 MiB copy and 4 KiB of publication flags per device. The local product retains 224 MiB
per device. These counts exclude allocation rounding and runtime workspaces.

[The runner](provider.py) regenerates the NumPy samples and checks the device UUIDs, input and reference hashes, NumPy
version and XLA flags against both control runs. Two fresh processes validate both input generations before and after
timing. Within each process six warmup pairs precede 36 alternating pairs of `ryft_serial` and `ryft_overlap`. Timings
cover Rust submission through completion. Both schedules reuse generation zero. The controls rotate the two resident
generations. This changes the cache workload. Setup includes device initialization and a single upload per rank. The
first submission, teardown and resident samples are reported separately. The provider retains 256 MiB per rank before
library workspaces.

The second command replays `provider.json` and the controls offline with only the Python standard library. Add
`--profile` if the original controls included traces. Traces in that report cover the controls. Use a fresh output
directory for a repeat. The runner refuses to overwrite `provider.json`.

## Compare the Schedules

Each [gather comparison](compare.py) starts with a resident `BF16` row shard of A and a distinct `BF16` column shard of
B on each GPU. Both shards have shape `[4096, 4096]`. Each rank returns the rank-ordered A and its `FP32` column shard
of A × B, both with shape `[8192, 4096]`. Each rank needs 32 MiB from the peer per call. This counts the logical payload
only.

| Case | Schedule |
|------|----------|
| `xla` | One compiled JAX `shard_map` with explicit `lax.all_gather` followed by a matrix product. |
| `xla_split` | Two compiled calls with a host wait between the gather and the product. |
| `whole` | One cuBLAS product after the NCCL receive event. |
| `serial` | Two rank-sized products, local then remote, both after the receive event. |
| `overlap` | The local product can run during the gather. The remote product waits on the receive event. |
| `ryft_peer` | One cuTile kernel reads the immutable peer shard directly for the gather and the product. |
| `ryft_staged` | The same program reads a local copy when its full window is ready and otherwise reads the peer. |
| `ryft_local` | Each GPU starts with all of A and returns only its product. |

All cuTile cases use 128-row, 128-column tiles and a reduction depth of 128. With direct reads, each of the 32 product
column tiles needs the complete peer shard. Counting the gather, each rank requests 1,056 MiB of remote loads per call.
The logical payload remains 32 MiB.

With staging, 1,024 additional blocks in the same kernel each copy 16,384 `BF16` elements to the other device and
publish one flag. A consumer checks all 32 flags for its 128 rows once. If any flag is missing, it reads the original
immutable peer input without waiting. Timings include the flag reset on every submission. Use fabric counters to measure
actual traffic, which depends on how many consumers take the fallback.

Use `ryft_local` to time the matrix product through the same paired launcher. Each rank holds all 64 MiB of A, 32 MiB
of B and 128 MiB of output. The peer binding points to the other rank's existing B shard, but the kernel never reads it.
This case omits the gather, its output, the flag resets and the associated cross-device waits. Compare schedules
within each case. Subtracting local latency from staged latency cannot isolate communication time.

Compare `overlap` with `serial` to isolate the position of the stream wait. Both read the immutable local shard
directly, use separate communication and compute streams and write disjoint output tiles. Compare with `whole` to
include the cost of splitting the product. The native cases reuse explicit buffers. XLA manages its own storage.
Comparisons across runtimes include their different allocation and dispatch costs.

Two generations change A on both ranks. Signed integers of magnitude at most three keep all partial sums exact in
`FP32`. Each right shard repeats a distinct 251-column pattern to reduce host reference work. Before and after timing,
each variant checks both generations and every product element against independent NumPy results. The gather comparisons
also check both gathered arrays. The XLA and native controls verify that the inputs remain unchanged. Native validation
first fills destinations with NaNs.

## Interpret Saved Results

[Offline analysis](summarize.py) and the [tests](test_collective.py) use only the Python standard library. Keep all
process JSON and, for `--profile`, the matching SQLite exports. Replay with the same profile flag.

```sh
python3 -B "$tools/test_collective.py"
python3 -B "$tools/summarize.py" "$out" --profile
```

- **Calls.** Fresh processes run XLA, native, then native and XLA with reversed case order. Each rotates cases and
  alternates generations over 36 samples per case after six warmups. Each sample measures host dispatch through
  completion on both GPUs, excluding readback and validation. Compare medians and nearest-rank p95 in nanoseconds
  separately for each process order.
- **Processes.** Setup covers device checks, runtime initialization, placement, and compilation or library loading. The
  first call includes lazy work for the first variant only. Native teardown is timed separately. JAX process exit is
  excluded. Native storage totals 288 MiB per rank including both generations. The free-memory change also reflects
  libraries and other device activity. JAX reports its allocator snapshots and executable memory estimates separately.
  These statistics have different scopes.
- **Profiles.** Separate processes collect six samples per case. [Trace checks](inspect_trace.py) match device UUIDs and
  NVTX ranges, check kernel counts, streams and launch dimensions, and reject extra copies, fills and graph launches.
  Different Nsight SQLite schemas or kernel names may need a decoder update. Device medians combine both ranks.
  `cross_stream_fraction` divides the sum of rank-local intersections of collective and product intervals on distinct
  streams by the sum of collective durations. Same-stream timestamps can intersect slightly. NCCL activity includes
  waiting, so the fraction alone cannot establish useful link throughput or an end-to-end gain.
