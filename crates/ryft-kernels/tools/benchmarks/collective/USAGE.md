**Two-GPU All-Gather and Matrix Product**

---

*Measure how much communication a local matrix product can hide on one host.*

---

These optional controls compare JAX/XLA with NCCL and cuBLAS. They run independently of the
[single-GPU suite](../USAGE.md). The [Rust comparison](#run-the-ryft-provider) exercises the
two-device provider in `ryft-cuda`. All three paths use library operations.

## Run

Use two idle peer-accessible GPUs in a single Linux allocation. Set `CUDA_VISIBLE_DEVICES` to the assigned
pair in rank order and use the same library paths throughout. [The runner](run.sh) expects Bash, GNU
`timeout`, a C++17 compiler (`CXX`, default `g++`) and the following local installations.

- `CUDA_HOME` points at the CUDA 13 toolkit with `include` and `lib64`. For a separate cuBLAS installation,
  set `CUBLAS_ROOT` to its directory with `include` and `lib` or `lib64`.
- `NCCL_ROOT` contains `include/nccl.h` and `lib/libnccl.so.2`.
- Activate a Python 3.11+ environment with NumPy, `ml_dtypes` and CUDA-enabled JAX. The B200 controls used
  CUDA 13.2, NCCL 2.32.7, JAX and jaxlib 0.12.1 and NumPy 2.5.5.
- For `--profile`, provide Nsight Systems (`nsys`) and the Python `nvtx` package.

Run from the repository root. Choose a new output directory outside the checkout. The script builds the
[native control](gather.cpp) there and runs each process with a 600-second timeout. It installs nothing.

```sh
tools=crates/ryft-kernels/tools/benchmarks/collective
out=$(mktemp -d)/results
bash "$tools/run.sh" "$out" --profile
```

Omit `--profile` for host measurements alone. The runner disables XLA command buffers and allocator
preallocation and sets `OPENBLAS_NUM_THREADS=8` for the host reference. It retains process JSON,
compiled HLO, the native library, version information and `summary.json` in the output directory.
Profiling adds NVTX-tagged runs, raw Nsight reports and SQLite exports. Inspect raw reports for local
paths and process details before sharing them.

### Run the Ryft provider

With the same two devices visible in the same order, run the Rust provider against those saved controls.
Keep the Python environment active, make `libnccl.so.2` and `libcublas.so.13` visible to the dynamic loader
and use the repository's Rust toolchain. The runner uses a private workspace containing the Ryft crates.
It registers [the measurement](provider.rs) as a temporary `ryft-cuda` test and enables only `collectives`.

```sh
python3 -B "$tools/provider.py" "$out" > "$out/with-provider.json"
python3 -B "$tools/summarize.py" "$out" --provider
```

[The runner](provider.py) regenerates the NumPy samples and checks the device UUIDs, input and reference
hashes, NumPy version and XLA flags against both control runs. Two fresh processes validate both input
generations before and after timing. Within each process six warmup pairs precede 36 alternating pairs of
`ryft_serial` and `ryft_overlap`. Timings cover Rust submission through completion. Both schedules reuse
generation zero. The controls rotate the two resident generations. This changes the cache workload.
Setup includes device initialization and a single upload per rank. The first submission, teardown and
resident samples are reported separately. The provider retains 256 MiB per rank before library workspaces.

The second command replays `provider.json` and the controls offline with only the Python standard library.
Add `--profile` if the original controls included traces. Traces in that report cover the controls.
Use a fresh output directory for a repeat. The runner refuses to overwrite `provider.json`.

## Compare the schedules

[Each process](compare.py) starts with a resident `BF16` row shard of A and a distinct `BF16` column shard of B
on each GPU. Both shards have shape `[4096, 4096]`. Each rank returns the complete `[8192, 4096]`
rank-ordered A and its `[8192, 4096]` `FP32` column shard of A × B. Each rank needs 32 MiB from the peer
per call. This counts the logical payload only.

| Case | Schedule |
|------|----------|
| `xla` | One compiled JAX `shard_map` with explicit `lax.all_gather` followed by a matrix product. |
| `xla_split` | Two compiled calls with a host wait between the gather and the product. |
| `whole` | One cuBLAS product after the NCCL receive event. |
| `serial` | Two rank-sized products, local then remote, both after the receive event. |
| `overlap` | The local product can run during the gather. The remote product waits on the receive event. |

Compare `overlap` with `serial` to isolate the position of the stream wait. Both read the immutable local
shard directly, use separate communication and compute streams and write disjoint output tiles. Compare with
`whole` to include the cost of splitting the product. The native cases reuse explicit buffers. XLA manages
its own storage. Comparisons across runtimes include their different allocation and dispatch costs.

Two generations change A on both ranks. Signed integers of magnitude at most three keep all partial sums
exact in `FP32`. Each right shard repeats a distinct 251-column pattern to reduce host reference work.
Before and after timing, each variant checks both generations, both gathered arrays, every product element
against independent NumPy results and all preserved inputs. Native validation first fills destinations with NaNs.

## Interpret saved results

[Offline analysis](summarize.py) and the [tests](test_collective.py) use only the Python standard library.
Keep all process JSON and, for `--profile`, the matching SQLite exports. Replay with the same profile flag.

```sh
python3 -B "$tools/test_collective.py"
python3 -B "$tools/summarize.py" "$out" --profile
```

- **Calls.** Fresh processes run XLA, native, then native and XLA with reversed case order. Each rotates
  cases and alternates generations over 36 samples per case after six warmups. Each sample measures host
  dispatch through completion on both GPUs, excluding readback and validation. Compare medians and nearest-rank
  p95 in nanoseconds separately for each process order.
- **Processes.** Setup covers device checks, runtime initialization, placement, and compilation or library
  loading. The first call includes lazy work for the first variant only. Native teardown is timed separately.
  JAX process exit is excluded. Native storage totals 288 MiB per rank including both generations.
  The free-memory change also reflects libraries and other device activity. JAX reports its allocator
  snapshots and executable memory estimates separately. These statistics have different scopes.
- **Profiles.** Separate processes collect six samples per case. [Trace checks](inspect_trace.py) match
  device UUIDs and NVTX ranges, check kernel counts, streams and launch dimensions, and reject extra copies,
  fills and graph launches. Different Nsight SQLite schemas or kernel names may need a decoder update.
  Device medians combine both ranks. `cross_stream_fraction` divides the sum of rank-local intersections of
  collective and product intervals on distinct streams by the sum of collective durations. Same-stream
  timestamps can intersect slightly. NCCL activity includes waiting, so the fraction alone cannot establish
  useful link throughput or an end-to-end gain.
