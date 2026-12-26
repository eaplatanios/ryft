**Two-GPU All-Gather and Matrix Product**

---

*Measure how much communication a local matrix product can hide on one host.*

---

How much time can you save by computing local rows while the other GPU sends the rest of the matrix? Compare `serial`
and `overlap` in the native NCCL and cuBLAS controls. Both split the product in two. Only `serial` waits for the
transfer before computing the local rows.

The same run measures JAX/XLA. You can reuse those results to [run the Ryft provider](#run-the-ryft-provider) in
`ryft-cuda` and [compare the schedules](#compare-the-schedules), including optional [cuTile kernels](peer.rs). These
controls run independently of the [single-GPU suite](../USAGE.md). To check the analyzer or [interpret saved
results](#interpret-saved-results), you only need Python.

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

Run from the repository root. Choose a path outside the checkout that does not yet exist. The script creates the
directory, builds the [native control](gather.cpp) there as `libgather.so` and runs each process with a 600-second
timeout. It installs nothing.

```sh
tools=crates/ryft-kernels/tools/benchmarks/collective
out=$(mktemp -d)/results
bash "$tools/run.sh" "$out" --profile
```

Omit `--profile` to measure only the time from host dispatch through completion on both GPUs. Both modes disable XLA
command buffers and allocator preallocation and set `OPENBLAS_NUM_THREADS=8` for the host reference.

Read `$out/summary.json` first. Keep the four control records (`xla.json`, `native.json`, `xla-reverse.json` and
`native-reverse.json`) for the comparisons below. The runner also saves compiled HLO, the native library and version
information. Profiling adds NVTX-tagged runs, raw Nsight reports and SQLite exports. Inspect raw reports for local paths
and process details before sharing them.

### Compare the Pallas Gather

On an NVSwitch pair with multicast support, you can replace the XLA gather with the Pallas Mosaic GPU implementation
from JAX 0.12.1. The comparison keeps the XLA `F32` product and returns both arrays because the supplied Pallas
collective matrix product only supports lower-precision outputs. Keep the same environment for both orders.

```sh
export OPENBLAS_NUM_THREADS=8 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
timeout 600 python3 "$tools/compare.py" pallas "$out/pallas.json"
timeout 600 python3 "$tools/compare.py" pallas "$out/pallas-reverse.json" --reverse
python3 "$tools/summarize.py" "$out" --pallas
```

`pallas` runs the gather and product in one compiled call. `pallas_split` waits for the gather on the host before
starting the product. Both check the Mosaic GPU call in the compiled HLO. Offline analysis requires matching JAX and
jaxlib versions across the XLA and Pallas controls. Combine `--pallas` with `--provider` to include the Rust runs. With
`--profile`, only the XLA and native controls contribute traces.

### Run the Ryft Provider

With the same two devices visible in the same order, run the Rust provider against those saved controls. Keep the Python
environment active, make `libnccl.so.2` and `libcublas.so.13` visible to the dynamic loader and use the repository's
Rust toolchain. The runner uses a private workspace containing the Ryft crates. It registers [the
measurement](provider.rs) as a temporary `ryft-cuda` test. By default it enables only `collectives`. To include [cuTile
schedules](#choose-cutile-schedules), select the flags before running `provider.py`. It refuses to overwrite
`provider.json`.

```sh
python3 -B "$tools/provider.py" "$out" > "$out/with-provider.json"
python3 -B "$tools/summarize.py" "$out" --provider
```

[The runner](provider.py) regenerates the NumPy samples and checks the device UUIDs, input and reference hashes, NumPy
version and XLA flags against both control runs. Two fresh processes validate both input generations before and after
timing. Within each process six warmup pairs precede 36 alternating pairs of `ryft_serial` and `ryft_overlap`. Timings
cover Rust submission through completion. Both schedules reuse generation zero. The controls rotate the two resident
generations, so the cache workload differs. Setup includes device initialization and a single upload per rank. The
report separates the first submission, teardown and resident samples. The provider retains 256 MiB per rank before
library workspaces.

The second command replays `provider.json` and the controls offline with only the Python standard library. Add
`--profile` to `summarize.py` if the original controls included traces. Only the controls contribute traces. To repeat
the Rust measurement, copy the four control records into a new directory and use that directory for both commands.

### Choose cuTile Schedules

To include cuTile on two NVLink-connected B200s, add one of these flags to the `provider.py` command above.

- `--peer` adds direct reads.
- `--staged` adds direct and staged reads.
- `--local` adds both read schedules and a local matrix product with all inputs already resident.
- `--gather` compares both gathered input schedules and includes all the `--local --tuned --reuse` controls.
- `--packed` includes `--gather` and adds two comparisons with prepacked inputs.
- `--panels` includes `--packed` and adds the three-stage resident matrix product.
- `--overlap` includes `--panels` and compares two schedules for gathering A during a three-stage product.
- `--persistent` includes `--overlap` and repeats both copy schedules with 148 persistent workers per GPU.
- `--pipeline` includes `--persistent` and generates a second implementation using the same persistent grid.
- `--tile-schedules` includes `--persistent` and compares ordinary Tile IR against the explicit native implementations.
  Supply mode names to restrict the comparison, for example `--tile-schedules tuned group8 packed8`.

Use `RYFT_CUTILE_TILEIRAS` to select a CUDA 13.5 or newer assembler with matching `ptxas` and NVVM. Each flag enables
`cutile` for the temporary target. The runner checks the physical UUIDs against `nvidia-smi topo -m`. With `--local` it
runs the library provider, direct reads, staged reads and the local product. It then repeats the selected cases in
reverse process order.

### Compare Local Product Schedules

To compare scheduling choices, run the three `--local` configurations below in Bash. Use the same four control records
from the same devices. Each command writes its own `provider.json` and `summary.json`.

```bash
for mode in default tuned reuse; do
    mkdir "$out/$mode"
    cp "$out"/{native,xla}{,-reverse}.json "$out/$mode/"
done
python3 -B "$tools/provider.py" "$out/default" --local > "$out/default/summary.json"
python3 -B "$tools/provider.py" "$out/tuned" --local --tuned > "$out/tuned/summary.json"
python3 -B "$tools/provider.py" "$out/reuse" --local --tuned --reuse > "$out/reuse/summary.json"
```

The default schedule uses an unroll factor of one, leaves occupancy unspecified (`0`) and allows TMA stores. The tuned
schedule requests two resident blocks per multiprocessor. It groups two iterations with `#[unroll(2)]` for the local
product. The direct and staged kernels keep the original loop and disable TMA stores to reserve shared memory for loads.
Grouping their products increased compilation time on B200 without improving execution.

`--reuse` requires `--local --tuned`. For the local product it groups two row tiles of the same column so that
consecutive blocks can reuse the same right tile through the cache. It requests pointer loads for parameter one, the
right matrix. The direct and staged kernels keep their tuned schedules. Compare the tuned and reuse runs to measure the
combined effect of these choices.

### Account for Gathering and Packing

To measure the cost of producing A and selecting its rows, use `--gather` in a fresh results directory. The gathered
input and the local product use the same tile sizes, row grouping, unroll factor and load settings. Both gathered input
schedules run the same kernel body. The default gather copies the missing half of A before the matrix kernel on each
submission. The chunked version copies it during execution. Both include the transfer in every timed sample, even when
the same generation is submitted repeatedly.

The [packing helpers](packing.rs) prepare the inputs for the two packed layouts. When cuTile is enabled, the runner
checks tile order, both panel orientations and the inline dot on the host in a separate process before timing. These
checks need no GPU or CUDA toolkit.

Use `--packed` to include the `--gather` comparisons and two more kernels with contiguous matrix tiles. The gathered
case packs each B shard into panels of 128 columns before upload. The resident case also packs the complete A into 128 ×
128 tiles. Each process reports `pack_ns` for preparing the first generation on the host, including both B shards and,
for the resident case, one shared A. The second generation is only for validation. Count preparation again whenever
those matrices change. Both kernels preserve the 128-element contractions, ordered additions and physical device storage
of the corresponding unpacked case.

Use `--panels` to compare the three-stage Blackwell pipeline with the same controls. The host packs A and the transpose
of each B shard in groups of eight `BF16` values along the contraction dimension. Packing uses up to eight host threads
per matrix. Wall time includes starting and joining those threads. Each `panel_dot` computes an independent 128-element
contraction before the kernel adds its `F32` result to the running sum. As with the other resident products, both
devices start with the full A and return only the product. Compare `ryft_panel_local` with `ryft_packed_local` and
include `pack_ns` when estimating how many calls justify preparing the inputs.

### Measure Overlap and Persistent Execution

Use `--overlap` to isolate the effect of moving the wait for the incoming shard of A. Both schedules use
`shared_product` with two rows per group, no loop unrolling and ordinary dense A and B. They return the complete dense A
and the product. Neither schedule packs inputs, so neither reports `pack_ns`. Each GPU copies the other rank's 32 MiB
shard on every submission and launches the same product twice, once per shard. With `ryft_panel_serial` it waits for the
copy before computing the local rows. With `ryft_panel_gather` the copy can run alongside that first product. The second
product always waits for the copy. Compare timings between those two cases in each process order. The resident control
uses packed A and B and a single launch.

Use `--persistent` to compare two ways to distribute the same 1,024 output tiles in each shard. The ordinary grid
launches one block per tile. The persistent grid launches 148 blocks and each block processes multiple tiles. Compare
`ryft_persistent_serial` with `ryft_panel_serial` and `ryft_persistent_gather` with `ryft_panel_gather` to hold the copy
schedule fixed. Compare the two persistent cases to measure the effect of overlap for that grid.

Use `--pipeline` to compare the [coordinated kernel](../blackwell/matrix/mod.rs) against the [handwritten
PTX](product.ptx). The kernel pairs 128-column slices of A with 128-row slices of B. The first binding produces a
separately rounded product and the second statement adds it to the accumulator. Both input and result queues have depth
three. The benchmark's `matrix_pipeline` generates the native instructions for this verified definition. Both entries
use `ptxas` and can produce byte-identical cubins. To include the dense and packed Tile IR controls, use
`--pipeline --tile-schedules group8 packed8`. These Tile IR controls use compact loops. On two B200s, `tileiras` 13.5.79
exceeded the 120-second compiler timeout for the fully unrolled 32-step coordinated definition with 148 workers. The
short GPU tests compile that definition with both assemblers.

On Linux, `--panels` runs both [native GPU tests](products.rs) on two B200s before timing. They cover short contractions
and incomplete waves. Both PTX implementations of the gathered product must agree bit for bit with the unrolled Tile IR
pipeline. All three round each panel product before adding it to the sum. The ordinary Tile IR loop can accumulate the
next product directly into the running sum, so the tests compare it with the pipeline for one panel and check its
persistent grid against its ordinary grid for five panels. The generated PTX also runs with every combination of one to
three input slots and one to four result slots.

Each native case explicitly binds its PTX entry to a verified definition. The runner restores the compiled kernel from
its manifest, cubin and binding before launching it. It checks the block dimensions `[192, 1, 1]` to reject an ordinary
Tile IR fallback. Each order records `pipeline_stages`, `block_threads` and the separate restoration cost `restore_ns`.
For the dense gathers the runner also checks the physical grid size. Offline analysis checks `blocks_per_shard`,
`gather_overlap` and, for the persistent grid, `persistent_workers` in both orders. The compiler options describe the
request. In particular, `tma_stores` allows the compiler to select TMA stores without requiring their use.

### Compare Tile IR Schedules

The Tile IR cases use the same logical gather and ordered `F32` additions. The `ordinary` and `static` modes compare
runtime and constant view shapes. The `mixed` mode uses constant shapes and pointer loads for B. The `tuned` mode uses
pointer loads for B with an occupancy hint of two. The `cluster2` and `cluster4` modes use constant shapes and request
cooperating groups of two or four thread blocks. These six modes group two row tiles, use unroll factors one and two,
and run with the full grid and with 148 persistent workers. The `flat2` and `flat4` modes combine two or four output
columns of tiles and their contractions into a single loop. They include the initial zero fill for dynamic stores and
use one block per combined window.

The `group8` and `packed8` modes group eight row tiles that share a weight tile. Both use constant shapes, pointer loads
for gathered A, an occupancy hint of two, an unroll factor of two and the full grid. This leaves B eligible for TMA.
`group8` keeps B in its original layout. `packed8` packs each rank's B into 128-column panels once on the host, then
reuses those panels for both input generations. The resident byte count stays the same. Compare the two modes to isolate
the effect of packing. For weights reused across N calls, add `pack_ns / N` to the per-call time.

The full comparison runs 28 Tile IR programs in both serial and overlapped order. Each pair must use identical cubins.
Replay the results with `summarize.py --provider` as above.

### Check Compilation and Device Storage

The runner overrides inherited `RYFT_COLLECTIVE_TUNED` and `RYFT_COLLECTIVE_REUSE` values. Offline analysis checks
`unroll`, `occupancy`, `tma_stores`, `row_group` and `pointer_loads` in both orders for each cuTile case. A row group of
one preserves the original grid order. An empty pointer load list leaves the load choice to the compiler.

Each cuTile process makes one cold call, validates two generations, warms up six times, measures 36 resident calls and
repeats validation. Compilation includes the kernel definition. Each variant must produce the same cubin in both orders.
Each grid uses one cubin for both copy schedules. Different grids must produce distinct cubins. Direct reads add a
four-byte rank scalar to each device's 256 MiB of logical storage. Staging adds a 32 MiB copy and 4 KiB of publication
flags per device. The local product and the default gathered input each retain 224 MiB per device. The chunked gather
adds 8 KiB of flags. The native dense gathers add two 128-byte tensor maps per device, one for all of A and one for the
local shard of B. Tile IR needs no extra maps. These counts exclude allocation rounding and runtime workspaces.

## Compare the Schedules

Each [gather comparison](compare.py) starts with a resident `BF16` row shard of A and a distinct `BF16` column shard of
B on each GPU. Both shards have shape `[4096, 4096]`. Each rank returns the rank-ordered A and its `F32` column shard of
A × B, both with shape `[8192, 4096]`. Each rank needs 32 MiB from the peer per call. This counts only the logical
payload.

| Case | Schedule |
|------|----------|
| `xla` | One compiled JAX `shard_map` with explicit `lax.all_gather` followed by a matrix product. |
| `xla_split` | Two compiled calls with a host wait between the gather and the product. |
| `pallas` | One compiled call with the Pallas multicast gather followed by the XLA product. |
| `pallas_split` | Two compiled calls with a host wait between the Pallas gather and the XLA product. |
| `whole` | One cuBLAS product after the NCCL receive event. |
| `serial` | Two rank-sized products, local then remote, both after the receive event. |
| `overlap` | The local product can run during the gather. The remote product waits on the receive event. |
| `ryft_serial` | The Ryft provider waits for the gather before starting either product. |
| `ryft_overlap` | The provider can compute the local product during the gather and waits before using remote rows. |
| `ryft_peer` | One cuTile kernel reads the immutable peer shard directly for the gather and the product. |
| `ryft_staged` | The same program reads a local copy when its full window is ready and otherwise reads the peer. |
| `ryft_local` | Each GPU starts with all of A and returns only its product. |
| `ryft_chunked` | The local input occupies its half of A. The peer publishes the other half during the product. |
| `ryft_packed_local` | The resident product reads A in tiles and B in column panels. |
| `ryft_packed_gather` | The stream gather keeps A in row order and reads B in column panels. |
| `ryft_panel_local` | The resident product pipelines copies, independent tile products and ordered additions. |
| `ryft_panel_serial` | The product waits for the peer copy before computing either shard. |
| `ryft_panel_gather` | The product waits for the peer copy only before computing the remote shard. |
| `ryft_persistent_serial` | 148 workers per GPU compute the two products after the peer copy. |
| `ryft_persistent_gather` | 148 workers per GPU can compute the local product during the peer copy. |
| `ryft_pipeline_serial` | The generated pipeline waits for the peer copy before computing either product. |
| `ryft_pipeline_gather` | The generated pipeline can compute the local product during the peer copy. |
| `ryft_gather` | Each GPU copies the missing half of A on the launch stream and runs the product on local data. |

All cuTile cases use 128-row, 128-column tiles and a reduction depth of 128. With direct reads, each of the 32 product
column tiles needs the complete peer shard. Counting the gather, each rank requests 1,056 MiB of remote loads per call.
The logical payload remains 32 MiB.

With staging, 1,024 additional blocks in the same kernel each copy 16,384 `BF16` elements to the other device and
publish one flag. A consumer checks all 32 flags for its 128 rows once. If any flag is missing, it reads the original
immutable peer input without waiting. Timings include the flag reset on every submission. Use fabric counters to measure
actual traffic, which depends on how many consumers take the fallback.

With `#[input(gather = left)]`, the two halves of A form one rank-ordered input and the first result. The program reads
a single window and writes only the product. Adding `chunk_elements` uses the same bounded publication protocol as
staged reads. The local half starts ready. Only the incoming half needs its flags reset.

Use `ryft_local` to time the matrix product through the same paired launcher. Each rank holds all 64 MiB of A, 32 MiB of
B and 128 MiB of output. The peer binding points to the other rank's existing B shard, but the kernel never reads it.
This case omits the gather, its output, the flag resets and the associated cross-device waits. Compare schedules within
each case. Subtracting local latency from staged latency cannot isolate communication time.

Compare `overlap` with `serial` to isolate the position of the stream wait. Both read the immutable local shard
directly, use separate communication and compute streams and write disjoint output tiles. Compare with `whole` to
include the cost of splitting the product. The native cases reuse explicit buffers. XLA manages its own storage.
Comparisons across runtimes include their different allocation and dispatch costs.

Two generations change A on both ranks. Signed integers of magnitude at most three keep all partial sums exact in `F32`.
Each right shard repeats a distinct 251-column pattern to reduce host reference work. Before and after timing, each
variant checks both generations and every product element against independent NumPy results. The gather comparisons also
check both gathered arrays. The XLA and native controls verify that the inputs remain unchanged. Native validation first
fills destinations with NaNs.

## Interpret Saved Results

[Offline analysis](summarize.py) and the [tests](test_collective.py) use only the Python standard library. From the
repository root, set `tools` as shown below and point `out` at a directory with the process JSON files. For a profiled
run, keep the matching SQLite exports. Omit `--profile` below if you skipped profiling.

```sh
tools=crates/ryft-kernels/tools/benchmarks/collective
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

## Check a Peer Read Across Linux Processes

Use the same two NVLink-connected B200 GPUs, Python environment, C++ compiler and CUDA 13.5 toolchain. This check needs
the CUDA driver and `tileiras`. It does not use NCCL or cuBLAS. The first command tests the control messages using only
Python's standard library. The second builds in a temporary workspace.

```sh
python3 -B "$tools/test_rendezvous.py"
timeout 600 python3 -B "$tools/rendezvous.py" > "$out/rendezvous.json"
```

[The probe](rendezvous.py) starts two trusted children with an inherited Unix socket pair. Each child owns one device,
uploads an `F32` vector and maps the other child's input read-only using a [CUDA allocation descriptor][cuda-memory].
Both uploads finish before either rank runs the [compiled subtraction](rendezvous.rs). Both kernels drain before reusing
inputs. The children check generations 1 and 3 against the host interpreter and jointly cancel generation 2.

Expect exit codes `[0, 0]` for the initial and replacement groups. In between, rank 1 exits after draining its kernel,
without confirming completion. Rank 0 discards the result and leaves its mappings intact until process exit. Expect
`[43, 42]` for this case. The parent checks both exit codes before accepting the run. The check qualifies one local
program and its teardown protocol. The production CUDA peer launcher still owns every rank in one process.

[cuda-memory]:
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html
