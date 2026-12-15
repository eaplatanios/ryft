**Ryft Experimental**

---

_Integration Tests and Benchmarks for GPU Kernels_

---

This unpublished crate tests how Ryft compiles and runs [portable kernels](#portable-kernels). It exposes no
supported runtime APIs. Start with the [GPU checks](#checking-gpu-results) to compare results with the interpreter.
The [decode experiments](#comparing-single-gpu-decode-regions) compare implementations. The
[request benchmarks](#selecting-warmed-kernels-under-changing-load) measure how they handle changing workloads.

## GPU Integration Tests

The cuTile CUDA probe exports a cubin and a JSON metadata record with `tools/cutile/export_vector_add.py`. The test
consumes both `RYFT_CUTILE_CUBIN` and `RYFT_CUTILE_METADATA`, validates the artifact checksum, ELF architecture, and
launch contract, launches it through `ryft-cuda` using its production XLA FFI adapter in `ryft_cuda::xla`, and
re-executes it after serializing and reloading the enclosing executable. It runs when
`RYFT_PJRT_RUN_CUTILE_SEAM_PROBE=1` and the `cuda-13` feature are set.

The [Mosaic GPU probes](src/jax/mosaic_gpu.rs) build a vector-add and a tiled-matmul kernel through typed `ryft-mlir`
constructors following the pinned JAX host ABI, serialize them with the `mosaic_gpu-serde` pass, and embed the
bytecode in a StableHLO `custom_call @mosaic_gpu_v2`. Module construction, serialization, binary round trips, and
program construction are tested portably; compilation, execution, AOT reload, PTX dump evidence
(`MOSAIC_GPU_DUMP_TO` and `MOSAIC_GPU_DUMP_PTX`), and exact runtime diagnostics run when
`RYFT_PJRT_RUN_MOSAIC_GPU_SEAM_PROBE=1` and a `cuda-12` or `cuda-13` feature are set. The
`pallas_gpu_seam_probes.yaml` workflow runs both slices on Linux x86_64 NVIDIA runners. CI has no aarch64 GPU runner;
the DGX Spark provides manual aarch64 CUDA 13 execution qualification. Neither substitutes for the other platform
builds. The remaining platform matrix is deferred during kernel development under the approved local qualification
exception in `plan-pallas.md`.

The workflow builds the CUDA plugin from the current source and uses the same plugin for probes and an ordinary
PJRT compilation control. CUDA memcheck with full leak checking retains complete logs; `tools/compare_sanitizer_leaks.py`
requires identical cuDNN initialization allocations in the control and probe, with no other sanitizer errors. Matching
retained allocations do not establish a leak-free process. Racecheck, synccheck, and initcheck run separately, and the
generic CUDA launcher suite covers its concurrent cache contract. These CUDA tools do not establish host ASan/TSan
coverage. PTX evidence must identify each slice's entry and device architecture together.

The cuTile exporter requires `cuda-tile[tileiras]==1.5.0` for the `cutile_python_v2` calling convention. Verification
executes the exported cubin directly through the Ryft probe; recompiling its Python source through JAX would not
verify that artifact. Worker failures and timeouts retain diagnostics without replacing previously exported files.

## Portable Kernels

The [shared kernels](src/kernels/mod.rs) use `#[kernel]` to express vector addition, reductions, tiled matrix
multiplication and a copy through aligned scratch, among other operations. The reference interpreter checks the
definitions against independent calculations. A native test stages the kernel in an XLA trace and selects a
compiler explicitly. If the selected compiler fails, the test fails. The handwritten ABI probes above use a
different source path and separate environment variables.

The [additional cases](src/kernels/qualification.rs) cover a loop independent of private scratch, the same loop
with a disabled branch or empty unroll, two 67-element copies in one batch, `argmax`, a dynamic cache update,
[paged attention](../ryft/examples/paged_decode/kernels.rs) and a bounded `while` loop. The eight source cases
have six distinct semantic keys. The attention tests compare the three `F32` outputs and the final `BF16` merge
with a scalar calculation. They exercise 16, 32 and 64 tokens per page, indirect and repeated pages, empty splits
and NaNs outside the live tokens. For the remaining cases, every output bit must match.

Run the host checks from the repository root. The last command also checks lowering by each compiler for compute
capability 12.1. No CUDA device is required.

```sh
timeout 600 cargo test -p ryft-experimental --lib kernels::test_macro_kernels_interpretation
timeout 600 cargo test -p ryft-experimental --lib kernels::qualification::
timeout 600 cargo test -p ryft-experimental --lib --features triton,cutile,mosaic-gpu \
  test_compiler_admission -- --nocapture
```

The admission probes verify and serialize Mosaic GPU modules. They deliberately use a missing `tileiras` to
test cuTile lowering without running the assembler. On CPU archives a missing Triton target is reported after
module verification. A missing TritonGPU barrier prevents lowering `extract_negatives` altogether. These probes
cover 18 original definitions and eight additional source cases on each adapter. Keep the reported stages
separate when [checking GPU results](#checking-gpu-results).

### Checking GPU Results

Use a CUDA 13 build of the native archive with a matching plugin and set `RYFT_CUTILE_TILEIRAS` to the real
[assembler][tileiras]. Set the environment variable for the adapter you want to exercise. For example, run the
Triton tests with the following command.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 timeout 600 cargo test -p ryft-experimental --lib \
  --features cuda-13,cutile,triton,mosaic-gpu kernels::qualification:: -- --nocapture --test-threads=1
```

Repeat with `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` and `RYFT_PJRT_RUN_CUTILE_KERNELS=1` separately. Check the
logs for actual launches and numerical comparisons. A passing test that returned before launching because its
device flag was absent provides no device evidence.

For the original 18 definitions, set `RYFT_KERNEL_MATRIX=1` and enable all three adapter switches.
Run the following command to count lowering separately from execution of reloaded programs. Each matrix row
must reproduce the interpreter's complete results twice and preserve its inputs. A second group of eight
sources uses independent scalar oracles.

```sh
RYFT_KERNEL_MATRIX=1 RYFT_RUN_TRITON_COMPILER_TESTS=1 timeout 600 cargo test --locked --release \
  -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu --lib -- --nocapture --test-threads=1 \
  kernels::compilers::test_compiler_admission kernels::qualification:: kernels::precision::test_f16_on_cuda \
  kernels::precision::test_f16_compiler kernels::gpu::test_native_products_on_cuda
```

The [precision fixtures](src/kernels/precision.rs) compile masked `F16` products and reductions for CUDA and `gfx942`.
The ROCm XLA adapter currently accepts `F32` buffers. On an AMD host, set `XLA_FLAGS=--xla_gpu_enable_command_buffer=`
and `RYFT_PJRT_RUN_ROCM_KERNELS=1` before running `kernels::precision::test_f32_on_rocm` with features `triton,rocm-10`
to execute a masked vector addition after reloading the executable in a fresh session. Only a real launch counts
as device qualification.

The Mosaic native product test uses the live device capability. It requires WGMMA on Hopper and tensor memory on a
supported datacenter target. On GB10 it checks both rejections before submitting either operation.

The [runner](src/kernels/execution.rs) stages the kernel and its merge, if present, into one program. It reloads
the serialized executable in a fresh session before comparing results. The first three sources reuse one program
when their semantic keys and compiler configurations match. Each input in the eight cases runs twice with fresh
buffers. The runner checks the original inputs after reading back all results, including the complete cache in
the update test.

The attention fixture uses `BF16` queries of shape `[1, 32, 128]`, keys and values of shape `[8, 3, 16, 128]`, a `U32`
page table of shape `[1, 2, 2]` and lengths of shape `[1, 2]`. The relative error limits are 0.00002 for `F32` and
0.0078125 for `BF16`. Zero and `f32::MIN` must match exactly. Additional runs vary the loop form and page size.
Count a call to the executable separately from the individual kernels it launches. On the DGX Spark, the
[attention check](src/kernels/qualification.rs) reported the largest absolute error for each output across
37 attention calls per adapter.

A separate set of variations checks observable predicate effects, `argmax` on the first axis and a singleton
axis, interior and nested batch axes, copies from a shared input, updates to two independent caches and attention
with 19 tokens in one split. These checks and the separate merge kernels fall outside the eight source cases used
for the admission count.

### Selecting and Reloading an Implementation

Run the [attention comparison](src/kernels/selection.rs) with the three adapter switches above and the
[projection comparison](../ryft-experiments/src/inkling2_decode/benchmark.rs) with cuTile. Build the test
executables once. Start each command in a fresh process, with an empty directory for the first search.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_KERNEL_SELECTION_CACHE="$(mktemp -d)"
for mode in prepare reload; do
  RYFT_KERNEL_SELECTION=$mode timeout 600 cargo test --locked --release -p ryft-experimental \
    --features cuda-13,cutile,mosaic-gpu,triton --lib kernels::selection::test_attention_on_cuda \
    -- --exact --nocapture --test-threads=1
  RYFT_KERNEL_SELECTION=$mode timeout 600 cargo test --locked --release -p ryft-experiments \
    --features cuda-13,cutile --lib inkling2_decode::benchmark::test_selection_on_cuda \
    -- --exact --nocapture --test-threads=1
done
```

Check the selected implementation, exclusions, ordinary result, samples, executable cache statistics and
measurement cache hit. The first workload compares a split and merge region with a fused worker. Both expose
the normalized result. The second uses synthetic `BF16` weights at reduced and Mini shapes. The down projection
stays on the ordinary path. A reload rechecks live eligibility and results. Once published, the same selection
can serve repeated requests without going through preparation again.

### Comparing Independently Written Kernels

Use [the Rust fixture test](src/kernels/comparison.rs) to freeze all seven workloads. The interpreter checks
the scalar references before export. Inputs include partially occupied product tiles, repeated routes, empty
pages with NaN padding, skewed lengths and a physically permuted page pool. Each trial checks the complete
output and all original inputs. The mutable cache and rejected writes are checked separately by the
[page workload](#measuring-prepared-dispatch). These are small operator comparisons.

Set `test_binary` to the executable printed by `timeout 600 cargo test --locked --release -p ryft-experimental
--features cuda-13,cutile,mosaic-gpu,triton --lib --no-run`. Enable all three adapter switches. Run Python
in separate [pinned environments](tools/kernel_comparison_requirements.txt) with CUDA and Python development
headers. Set `jax_python` and `torch_python` to their interpreters. Use a fresh working directory for the results
and keep the command paths relative to the repository root.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TRITON_CACHE_DIR="$(mktemp -d)"
compare=crates/experimental/tools/kernel_comparison.py
RYFT_KERNEL_FIXTURES=inputs.json timeout 600 "$test_binary" --exact kernels::comparison::test_fixtures
RYFT_KERNEL_COMPARISON=run timeout 600 "$test_binary" --exact kernels::comparison::test_comparison_on_cuda \
  --nocapture --test-threads=1 > ryft.log 2>&1
timeout 600 "$jax_python" "$compare" inputs.json --run pallas > pallas.log
timeout 600 "$torch_python" "$compare" inputs.json --run triton > triton.log
timeout 600 "$torch_python" "$compare" inputs.json --run autotune
for name in ryft pallas triton; do
  python3 "$compare" inputs.json --log "$name.log" > "$name.csv"
done
```

Repeat with `timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node --cuda-memory-usage=true
--sample=none --cpuctxsw=none --export=sqlite -o NAME` in place of `timeout 600`. Use
`RYFT_KERNEL_COMPARISON=trace` for Rust and append `--profile` for Python. Redirect each second run to
`NAME-profile.log`, including stderr, then append `--trace NAME-profile.log NAME.sqlite` to the matching
analysis command. A 1,324-byte device readback precedes each resident call. The next result copy closes the
window. The device span includes gaps between kernels. The process memory peak in those windows includes
previously allocated pools. It cannot be attributed exclusively to one kernel.

- The [Pallas](tools/kernel_pallas.py) and [Triton](tools/kernel_triton.py) kernels both try four and eight
  warps at one stage. The Ryft variants use the same alternatives as the [schedule comparison](#comparing-schedules)
  for warp count, cuTile optimization level and Mosaic thread count. Ordinary XLA and PyTorch matrix multiplication
  use their library defaults. `F32` products use exact dyadic inputs. Attention uses `F32` accumulation and rescales
  every page, rounding the weights for the value product and the final answer to `BF16`.
- Each candidate must pass before three warmups. The first five synchronized resident samples select between
  variants. The remaining ten report median and tail latency. Each sample also measures a separate call from
  fresh host input copies to fully materialized host output. First-result time includes setup and validation
  after fixture construction and framework initialization. Compilation measures preparation of one specialization.
  Repeated signatures report preparation time separately. Triton reports cubin and shared memory bytes. XLA and
  Pallas report serialized executable and temporary bytes. Missing metrics are left blank.
- The separate [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
  run keys the two launch configurations by product dimensions. It checks both shapes twice. The timed
  comparison enumerates both configurations so each has identical checks and a held-out series. Ryft's
  selection API also compares different definitions and multi-launch regions and validates their output
  and state contracts.

### Checking Finite Tile Pipelines

The [tile comparison](src/kernels/tiles.rs) checks direct loads, one scratch slot, two slots with a drain
before each new issue and two slots allowing two pending groups. Both two-slot forms can issue the next copy
before computing on the current tile. The second permits partial waits. Compare them separately to isolate
the effect of the wait policy. Use the same binary and Mosaic switch as above.

```sh
for order in 1 reverse; do
  RYFT_KERNEL_TILES=$order timeout 600 "$test_binary" --exact kernels::tiles::test_tiles_on_cuda \
    --nocapture --test-threads=1 > "tiles-$order.log" 2>&1
done
```

Use a separate Nsight Systems run to inspect kernel durations, registers and shared memory. Set
`MOSAIC_GPU_DUMP_PTX=1` and `MOSAIC_GPU_DUMP_TO` to an empty directory for that run. Check the eight issues,
seven waits with one group remaining, the final drain and the assembler's spill counts. These prove the
schedule was emitted. They do not measure the number of cycles during which a transfer overlapped arithmetic.

### Scaling a Matrix Reduction

The [matrix experiment](src/kernels/matrix.rs) holds the grid at 1,024 independent products of shape
`[8, K] × [K, 16]`. The `BF16` inputs have 2, 4, 8, 16, 24 or 32 contracting tiles of width 16. `F32` accumulation
uses ordinary dot products. Only the left operand is prefetched. The scalar oracle uses small integers so that
all sums are exact. A second sample changes both inputs and pads five contracting positions with zeros.

Use the release test binary built with `cuda-13,cutile,mosaic-gpu,triton`. Run both orders without profiling
for host latency and compilation, then with Nsight Systems for GPU timings. Start in the repository root and
use fresh output paths. The separate tail test covers shorter final windows and an `F32` weighted sum
with 7 and 1,025 rows.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
timeout 600 "$test_binary" --exact kernels::matrix::test_product_tail_on_cuda --nocapture
for order in forward reverse; do
  export RYFT_KERNEL_MATRIX_SCALE=$order
  timeout 600 "$test_binary" --exact kernels::matrix::test_scaling_on_cuda --nocapture > "$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_matrix.py "$order.log" > "$order.csv"
  mkdir "$order-ptx"
  MOSAIC_GPU_DUMP_PTX=1 MOSAIC_GPU_DUMP_TO="$PWD/$order-ptx" timeout 600 nsys profile --trace=cuda \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite -o "$order" \
    "$test_binary" --exact kernels::matrix::test_scaling_on_cuda --nocapture > "$order-trace.log" 2>&1
  python3 crates/experimental/tools/megakernel_matrix.py "$order-trace.log" --trace "$order.sqlite" \
    --export "$order-reduced.sqlite" > "$order-trace.csv"
done
```

Compare the fully unrolled schedules to `window` and `window_pair`, which use four and two tiles per
sequential grid step and store the running result between steps. The `loop` variants carry the accumulator
inside the program. Compare `loop_pair` with `loop_pair_drained` for the effect of partial waits and with
`loop_single` for the effect of a second buffer. Compare `loop_unit` with `loop_direct` to isolate the cost of
copying one tile through scratch per iteration. The [analyzer](tools/megakernel_matrix.py) checks
launch counts, resource use and the rotating order of calls. It excludes three validation calls and four
warmups from the median and nearest-rank p95 of 32 calls per variant. An explicit `matrix_limit` records the
first allocation that exceeded the target's shared memory budget. Rejected variants have no timing rows.

Run the other matrix tests with the same device settings. They check the final index of an empty or clipped
loop, simultaneous updates, cancellation between large products, partial windows and the shared memory limit.

```bash
timeout 600 "$test_binary" kernels::matrix::test_ --skip kernels::matrix::test_scaling_on_cuda \
  --skip kernels::matrix::test_completion_on_cuda --test-threads=1
```

### Comparing Completion Waits

With the same device settings, compare waits for the ordinary loop at two and 24 tiles. Each process rotates
through all six orders of three policies on one reloaded executable per size. The `matrix_completion` records
use `poll_ns` to distinguish the ordinary call (`null`), asynchronous submission followed by an immediate
blocking wait (`0`) and a one-millisecond [polling budget](../ryft-kernels/README.md#waiting-for-a-short-kernel).
All three wait for the output buffers before returning.

```sh
for order in forward reverse; do
  RYFT_KERNEL_MATRIX_COMPLETION=$order timeout 600 "$test_binary" --exact kernels::matrix::test_completion_on_cuda \
    --nocapture --test-threads=1 > "completion-$order.log" 2>&1
done
```

After 12 warmups, `resident_ns` records 384 synchronized calls per policy with resident inputs. Cross each wait
with two upload orders. The `serial` control waits after each input. The `together` path calls
[`PreparedKernel::upload`](../ryft-xla/README.md#uploading-inputs-for-a-prepared-kernel) to submit both first.
Before timing fresh requests, the benchmark prepares an ordinary XLA matrix product with the loop's input
contract and device mesh and checks it against the oracle. Only its upload method runs in the comparison.
Both paths wait for all uploads and launch the same reloaded loop.

In each group of six rounds, each combination occupies each position once and follows each other combination
once within a round. After six warmups, each `total_ns` records 48 requests including fresh uploads, execution
and readback. Calculate percentiles from those totals. The individual phase samples describe the same requests.
Comparisons with the oracle and copies to check that inputs survived take place outside the measured interval.

For a separate process per policy, repeat the [scaling experiment](#scaling-a-matrix-reduction) with
`RYFT_KERNEL_MATRIX_POLL_US=1000` or `0`. Unset it for ordinary calls. Repeat with and without CPU affinity
and keep the profiled runs separate from host timings.

### Comparing Schedules

Set `RYFT_KERNEL_COMPARE_SCHEDULES=1` together with at least one adapter flag. For example, use the following
command on a CUDA 13 system with the Triton compiler.

```sh
RYFT_KERNEL_COMPARE_SCHEDULES=1 RYFT_PJRT_RUN_TRITON_KERNELS=1 \
  timeout 600 cargo test -p ryft-experimental --features cuda-13,cutile,triton,mosaic-gpu \
  --lib kernels::benchmarks:: -- --nocapture --test-threads=1
```

The [comparison](src/kernels/benchmarks.rs) measures the following five workloads.

- Multiply `F32` matrices of shapes `[33, 35]` and `[35, 34]`, including nonzero contributions from the partial tiles.
- Copy two distinct `F32` vectors of length 67 through private scratch.
- Update row 1 in an `I32` cache of shape `[3, 6]`.
- Run paged attention twice, once with guarded loads and once with a bounded predicate. Both use 16 tokens per
  page, lengths `[19, 0]` and the same final merge.

Each comparison starts with the default schedule. The alternatives change one setting at a time. They request
one, two or three pipeline stages, a buffering depth of two, or a scratch budget of zero or 49,152 bytes. One
more candidate changes the compiler settings to eight warps for Triton, optimization level two for cuTile or
64 threads per block for Mosaic GPU. The runner reports rejected configurations and skips duplicate keys.

Each accepted configuration runs twice before timing. The runner checks the outputs again in each of 11 rounds,
reversing candidate order on alternate rounds. Both attention loops run in the same rounds, paired for each
schedule. The runner reports the median, minimum and maximum time for upload, synchronized execution, readback
and the whole call. Execution includes host dispatch and waiting for all results.
The whole call includes fresh buffer allocation and transfers. Output comparisons and checks on the original
inputs happen outside the measured intervals. The runner separately times staging, lowering, compilation and the
combined serialization and reload step. The lowest observed median refers to synchronized execution for these
inputs on this device. The DGX Spark comparison reported the observed ranges for both attention loops.

## Comparing Single-GPU Decode Regions

The [megakernel experiment](src/kernels/megakernel.rs) compares [ordinary XLA](src/kernels/attention_xla.rs)
with three explicit implementations of paged attention for one decode token. Each takes the same five inputs
and returns one `BF16` array of shape `[1, 32, 128]`. Four queries share each of eight key/value heads. The
row has two splits with two page slots each.

| Program      | Who processes each split                              | Where the splits are combined  |
|--------------|-------------------------------------------------------|--------------------------------|
| `xla`        | Ordinary array operations over all heads and splits   | XLA chooses the fusions        |
| `parallel`   | One program per key/value head and split              | A second kernel                |
| `sequential` | One program per key/value head visits both splits     | The same second kernel         |
| `fused`      | One program per key/value head visits both splits     | Inside the worker before store |

The three explicit implementations use bounded page loops. The [example](../ryft/examples/paged_decode/main.rs)
retains its guarded split implementation by default. Run its fused variant on the host or on one CUDA device.

```sh
timeout 600 cargo run -p ryft --no-default-features --example paged_decode -- --fused
timeout 600 cargo run --release -p ryft --features cutile,cuda-13 --example paged_decode -- --fused
timeout 600 cargo test -p ryft-experimental --lib kernels::megakernel::test_implementations
```

For the timed comparison, use the CUDA 13 configuration and real assembler described under
[Checking GPU Results](#checking-gpu-results). Each enabled adapter runs in turn. The comparison fails if
none launches. Omit `RYFT_KERNEL_COMPARE_MEGAKERNELS` to run the numerical checks without timing.

```sh
XLA_FLAGS=--xla_gpu_enable_command_buffer= RYFT_KERNEL_COMPARE_MEGAKERNELS=1 \
  RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 \
  timeout 600 cargo test --locked --release -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu \
  --lib kernels::megakernel::test_decode_on_cuda -- --exact --nocapture --test-threads=1
```

For each adapter and page size, the runner compiles and reloads each program once. It then changes the split
lengths between cases. Before and after timing each case, it compares every output element with an independent
scalar calculation and checks that every input is unchanged. After four warmups per program, it records 64
paired rounds. Each program occupies each position once per cycle of four rounds. The `decode_ns` lines preserve
the paired samples in round order. The median and 95th percentile include host dispatch, result allocation and
synchronization. Inputs stay on the device and readback occurs outside the timer. The runner reports staging,
lowering, compilation and the combined serialization and reload step separately.

### Sweeping Static Workers and Page Schedules

The [worker test](src/kernels/workers.rs) assigns task `worker + workers * step` to each program and masks
the final group. It compares a direct launch with three worker counts. A separate two-stream control changes
whether the second tile is loaded before or after the first store. The source order is explicit. A backend
can still reschedule independent instructions.

The [attention sweep](src/kernels/sweep.rs) varies rows, KV groups, splits, slots per split and tokens per page.
For example, `r4g8s4n4p32` has four rows, eight groups, four splits, four slots per split and 32 tokens per page.
Each compiled program sees full, empty, skewed, physically permuted and numerically challenging inputs. The
[scalar reference](src/kernels/workloads.rs) checks padded storage, rescaling and `BF16` rounding. The `single`
control flattens the table and lengths. Its maximum resets only once, so it has its own rounding reference.
Use the split programs for comparisons that must preserve all rounding points.

Use the same CUDA installation and `RYFT_CUTILE_TILEIRAS` as above. Run the following from the repository root.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
RYFT_KERNEL_WORKERS=1 timeout 600 cargo test --locked --release -p ryft-experimental \
  --features cuda-13,triton,cutile,mosaic-gpu --lib kernels::workers:: -- --nocapture --test-threads=1
for direction in forward reverse; do
  RYFT_KERNEL_SWEEP=$direction timeout 600 cargo test --locked --release -p ryft-experimental \
    --features cuda-13,triton,cutile,mosaic-gpu --lib kernels::sweep::test_sweep_on_cuda \
    -- --exact --nocapture --test-threads=1 > "$direction.log" 2>&1 || exit 1
  python3 crates/experimental/tools/megakernel_sweep.py "$direction.log" \
    --samples "$direction-samples.csv" > "$direction.csv" || exit 1
done
```

Set `RYFT_KERNEL_SWEEP_SHAPE` and `RYFT_KERNEL_SWEEP_PATTERN` to isolate one case. The log records admissions,
compiler settings, split lengths, warmups, balanced invocation order and raw resident-call times. Two uniquely
sized readbacks bracket each series. To capture device execution, set `RYFT_KERNEL_SWEEP=forward` and run the
compiled test binary directly under `nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite`
with the same filter and test arguments. Pass its matching log and `--trace trace.sqlite --resources resources.csv`
to the [analyzer](tools/megakernel_sweep.py). It checks launch counts, grids and explicit kernel names
before reporting kernel intervals, gaps and resources. If an ordinary XLA launch carries another adapter's
name, the analyzer preserves the label and warns only after an independent adapter confirms the entire
sequence of launch geometries and allocations. Otherwise it rejects the trace. Keep profiled samples
separate from ordinary host timings.

### Projecting the Attention Output

The [projection comparison](src/kernels/projections.rs) adds the same resident
`BF16[hidden, groups × 512]` weight to each attention workload. Ordinary XLA and three smaller attention
programs use an XLA dot after rounding the context to `BF16`. The projected kernel repeats attention for
each 16-column output tile, rounds the context at the same boundary and computes an `F32` partial for
each row and KV group. A second launch sums across groups and rounds to `BF16`. Each group has four query
heads. At width 2,304 the six-group case matches Mini's context width and the eight-group case matches
its KV head count. Mini uses three query heads per group and a different attention calculation.

Use the adapter variables and CUDA setup above. The small shapes exercise tails. Each shape runs all
five length and page patterns with fixed resident operands. Select a single shape or pattern with
`RYFT_KERNEL_PROJECTIONS_SHAPE` or `RYFT_KERNEL_PROJECTIONS_PATTERN`.

```sh
for direction in forward reverse; do
  RYFT_KERNEL_PROJECTIONS=$direction timeout 600 cargo test --locked --release -p ryft-experimental \
    --features cuda-13,triton,cutile,mosaic-gpu --lib kernels::projections::test_projections_on_cuda \
    -- --exact --nocapture --test-threads=1 > "projection-$direction.log" 2>&1 || exit 1
  python3 crates/experimental/tools/megakernel_projections.py "projection-$direction.log" \
    --samples "projection-$direction-samples.csv" > "projection-$direction.csv" || exit 1
done
```

For a separate Nsight Systems run, use the compiled binary as in the attention sweep. Supply its log and
`--trace trace.sqlite --resources resources.csv` to the [analyzer](tools/megakernel_projections.py).
Four marker copies delimit validation, the resident calls and a second validation. The analyzer checks
the repeated launch sequences before reporting intervals and per-launch resources. `partial_bytes` counts
the `F32` projection partials. `temporary_bytes` comes from the entire executable. The two can overlap.

### Comparing Independent Task Schedulers

The [Rust model](src/kernels/queue.rs) enumerates finite claim and completion orders. The standalone
[CUDA experiment](tools/megakernel_queue.cu) compares scheduling costs on a weighted `BF16` value reduction
with independent `F32` outputs. Run it on a GB10 with CUDA 13. Select a matching architecture on other devices.

```sh
directory=$(mktemp -d)
timeout 600 nvcc -std=c++17 -O3 -arch=sm_121 -Xptxas=-v crates/experimental/tools/megakernel_queue.cu \
  -o "$directory/queue"
timeout 600 "$directory/queue" forward > queue-forward.log
timeout 600 "$directory/queue" reverse > queue-reverse.log
for tool in memcheck synccheck racecheck; do
  timeout 600 compute-sanitizer --tool "$tool" --error-exitcode 54 "$directory/queue" smoke || exit 1
done
```

Require a final `verified` line in both measurement logs. Each `sample` gives profile, task count, worker
budget, policy, round, position and mean nanoseconds per invocation in a batch of eight. The timed queue
includes reset and block synchronization. Static plans can be reused. Each `audit` appends actual blocks,
total tokens, blocks without tasks, blocks without live tokens, maximum tokens per block, logical ticket
operations and one-time bucket preparation plus upload time in nanoseconds to the same first four fields.
The audit runs separately because its visit counters can affect assignment. Every task owns one output.
The ticket grants ownership only. Results become available after successful stream completion.

The [bounded worker tests](src/kernels/persistent.rs) use `#[kernel(grid(task = cyclic(...)))]`.
One kernel stages a row in private scratch, waits for the copy, updates state in place and returns the
squared input. The other consumes packed sequences of 0–64 rows and returns the new state and its
difference from the previous state. Each row has 128 `F32` channels. The oracle computes each channel
independently. The flat copy kernel also exercises serial and sampled host orders and replays a failure.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
timeout 600 cargo test --locked --release -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu \
  --lib kernels::persistent:: kernels::queue:: -- --nocapture --test-threads=1
```

Run the [matching sequence experiment](tools/megakernel_workers.py) on an idle GPU with NumPy, PyTorch
and Triton installed. It uses the grid-stride pattern from the
[Triton persistent matrix tutorial](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html).
Every policy runs the same arithmetic. The queue uses a private, aligned global `U32` with a relaxed
device-scope fetch-add and one terminal claim per worker. No participant spins on another block.

```sh
timeout 600 python3 crates/experimental/tools/megakernel_workers.py smoke
timeout 600 python3 crates/experimental/tools/megakernel_workers.py forward > workers-forward.log
timeout 600 python3 crates/experimental/tools/megakernel_workers.py reverse > workers-reverse.log
python3 crates/experimental/tools/megakernel_workers_report.py workers-forward.log workers-reverse.log > workers.csv
```

The audit checks ownership, visit counts, read-only inputs, the terminal counter and both results on two
requests with poisoned storage. The timed kernel omits the ownership counters. After ten warmups, each
record holds 40 synchronized calls per policy, with the order rotated and reversed. All calls check results
outside the timer. Resident calls include queue reset and completion. Fresh calls alternate inputs and add
planning, pinned host uploads, any bucket ordering and readback of both outputs. Input generation, compilation
and allocation of the reusable buffers precede the measurements. The [report](tools/megakernel_workers_report.py)
selects the fastest static median independently in each process and gives p95 for that policy and the queue.
A positive gain means the queue was faster. Compare policies within this harness because the runtimes and
buffer ownership differ from Ryft's.

### Timing Submission and Completion

The [timeline test](src/kernels/timeline.rs) adds a fifth program, doubling the query tensor. The control
produces the same number of output bytes as the attention programs. Run the following with the three adapter
switches and uncaptured CUDA configuration above. Repeat in a fresh process with `RYFT_KERNEL_TIMELINE=reverse`
to reverse adapter order. Keep the first log separate from profiler runs.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
export RYFT_KERNEL_TIMELINE=forward
timeout 600 cargo test --locked --release -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu \
  --lib kernels::timeline::test_timeline_on_cuda -- --exact --nocapture --test-threads=1 > timeline.log 2>&1
python3 crates/experimental/tools/megakernel_trace.py timeline.log > samples.csv
```

The [analysis script](tools/megakernel_trace.py) removes the first ten rounds per case, leaving 60 observations
per program. Each program appears equally often in each position and after each other program. The host clock
measures handle cloning, submission, callback registration, fence waiting, array readiness and release.
The callback and waiter race, so their timestamp difference is signed. Waiting for the observer to finish
is outside the timer. For GPU activity, run the compiled test binary with the same environment and arguments
under `nsys profile --trace=cuda,osrt --osrt-threshold=5000 --sample=none --cpuctxsw=none --export=sqlite`.
Pass that run's log and `--trace <export.sqlite>` to the script. It checks the five validation readbacks on
each side, the caller thread, kernel counts and custom launch grids. It rejects a changed launch pattern.
Driver duration, time from launch API entry to GPU start, GPU activity and host blocking can overlap.

### Appending and Reading a Paged Cache

Run the [cache comparison](src/kernels/cache.rs) with the same adapter switches and disabled graph capture.

```sh
timeout 600 cargo test --locked --release -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu \
  --lib -- kernels::cache:: kernels::leases:: --nocapture --test-threads=1
```

Two requests share one read-only page. The host derives an exclusive append map, validates the physical
indices and reserves the required generations before dispatch. The staged append has one worker per physical
page and KV head. Each worker stores one token or masks its stores. The dependent attention reads the updated
buffers. Each call checks the complete `BF16` state and output against a separate scalar calculation. The test
compares input and result addresses, retains input handles on the second invocation to force a replacement,
and reports compiled memory and cumulative allocator counters. Address reuse alone cannot rule out internal
copies. The [page ledger](src/kernels/leases.rs) drains cancelled work and quarantines uncertain generations.
Dropping the only donated results retires the allocation. Overlapping submissions use separate KV allocations.

The [Inkling 2 benchmark][inkling] measures the corresponding dense cache update
inside a complete decoder step. It keeps immutable prefixes for timing and does not use this paged pool.

See the [megakernel plan](../../plan-megakernels.md) for the measured envelope, limitations and next experiments.

## Selecting Warmed Kernels Under Changing Load

The [traffic test](src/kernels/traffic.rs) compares ordinary XLA, two explicit kernels and a catalog that selects
the kernels for a full batch with stable membership. Use the [GPU switches](#checking-gpu-results) for the
adapters to test. Run both orders in fresh processes.

```sh
for order in forward reverse; do
  RYFT_KERNEL_TRAFFIC=$order XLA_FLAGS=--xla_gpu_enable_command_buffer= \
    timeout 600 cargo test --locked --release -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu \
    --lib kernels::traffic::test_traffic_on_cuda -- --exact --nocapture --test-threads=1
done
```

Each trial replays 39 steps across three sets of weights and two physical rows. One-token prefill chunks
share a step with decode. The trace includes prefix replacement, masked slots, speculative rejection,
cancellation, a retry and a paused stream. A separate validation pass checks all cache bytes against a scalar
reference. The measured pass includes selection, uploads, waits, publication and delivery to a local sink.
Each `traffic` JSON record reports which calls used the kernels, actual work, local session deadlines, group
consumption, queueing, fairness, drain times, scratch and allocator readings. The arrivals are step-relative.
The sink and group consumer stand in for a client and learner.

Run `python3 crates/experimental/tools/megakernel_traffic.py traffic.log` on the combined standard output
and error of one run. To check the recorded selections against actual CUDA launches, collect a separate trace
as below with the traffic test and capture disabled. Supply `--trace traffic.sqlite` to the traffic analyzer.
It verifies the input transfers, weight replacements, output readbacks and explicit kernels of each step.
The reported uncovered interval includes host stalls. It cannot attribute their cause.

### Batching Inputs and Replacing Pages

The [page test](src/kernels/pages.rs) repeats the same 39 ticks with three storage and submission policies.
`Direct` uploads seven inputs separately. `Batched` uses one [input batch](../ryft-kernels/src/inputs.rs)
with the same two kernels and whole-pool results. `Paged` selects active rows on the host, packs four inputs
through the [kernel binder](src/kernels/page_kernel.rs) and binds independent prefix and tail pairs through
the [page pool](../ryft-kernels/src/pages.rs). It fuses append and attention per active row. Only the touched
tails have replacement outputs. This comparison includes both the change in ownership and the kernel fusion.

Use the [GPU switches](#checking-gpu-results) above. Build the release test binary with
`--features cuda-13,triton,cutile,mosaic-gpu` and set `test_binary` to its path. Run from the repository root.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
for order in forward reverse; do
  RYFT_KERNEL_PAGES=$order timeout 600 "$test_binary" --exact kernels::pages::test_pages_on_cuda \
    --nocapture --test-threads=1 > "pages-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_pages.py "pages-$order.log" --samples "steps-$order.csv"
done

RYFT_KERNEL_PAGES=forward timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node \
  --cuda-memory-usage=true --sample=none --cpuctxsw=none --export=sqlite -o pages \
  "$test_binary" --exact kernels::pages::test_pages_on_cuda --nocapture --test-threads=1 > pages.log 2>&1
python3 crates/experimental/tools/megakernel_pages.py pages.log --trace pages.sqlite --samples steps.csv
```

Each policy warms its executables before validation and timing. Validation checks the original pages, every
published byte and generation, replacement tails, attention results and unchanged addresses on rejected steps.
Step times include selection, packing, upload, dispatch, waiting, output readback and publication. The wait
interval includes the two policy changes while earlier calls are outstanding. Use the separate profiled process
to count explicit transfers and launches. The [analyzer](tools/megakernel_pages.py) checks their order, byte
sizes and grids and rejects a whole-pool copy on the paged path. Kernel memory accesses are outside those counts.

### Reusing Host Buffers for Asynchronous Transfers

Run the [transfer test](src/kernels/pages.rs) with the same binary and adapter switches as the
[page comparison](#batching-inputs-and-replacing-pages). All policies share the three warmed row masks.

- `Paged` allocates and uploads one packet, waits for it, launches the kernel and reads back after completion.
- `Upload` packs into two alternating [host slots](../ryft-kernels/src/inputs.rs). PJRT retains the packet
  until it finishes reading. Dispatch can consume the pending device array immediately.
- `Readback` also [queues the copy](src/kernels/readback.rs) into one reusable host vector before awaiting
  the kernel. The [submission](../ryft-kernels/src/contracts.rs) waits for both operations before publication.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
for order in forward reverse; do
  RYFT_KERNEL_TRANSFERS=$order timeout 600 "$test_binary" --exact kernels::pages::test_transfers_on_cuda \
    --nocapture --test-threads=1 > "transfers-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_pages.py "transfers-$order.log" --samples "transfer-steps-$order.csv"
done

RYFT_KERNEL_TRANSFERS=forward timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node \
  --cuda-memory-usage=true --sample=none --cpuctxsw=none --export=sqlite -o transfers \
  "$test_binary" --exact kernels::pages::test_transfers_on_cuda --nocapture --test-threads=1 > transfers.log 2>&1
python3 crates/experimental/tools/megakernel_pages.py transfers.log --trace transfers.sqlite --samples steps.csv
```

Each tick consumes the previous publication. The three known cancellations skip readback, while three speculative
rejections discard the result after copying it. The two weight changes still use blocking uploads. The validation
pass checks the host addresses and counts pending observations immediately after submission. Omit those probes
from timing. Queued readback moves the cost of submitting the copy into dispatch and waiting for it into the wait
interval. Compare entire steps. The CUDA trace measures actual overlap separately from the gap between the last
kernel and the readback. A negative gap alone can also indicate a copy between kernels.

### Overlapping Independent Requests

Use the same binary and adapter switches as the [page comparison](#batching-inputs-and-replacing-pages).
The [overlap test](src/kernels/overlap.rs) runs each warmed program with a
[`KernelPipeline`](../ryft-kernels/src/pipeline.rs) of depth one and four. Reverse the depth order in a fresh
process. Both depths use the generated batch binder, reusable host storage and the same completion path.

- `Pages` runs four [independent traces](src/kernels/pages.rs) with shared read-only prefixes and private
  writable pages. All four requests arrive together at each of 39 ticks. Each tick drains before the next.
  Each request uploads a single 24,592-byte packet through `Array::from_host_shards`. Validation compares
  attention to the host reference and checks identical bytes across depths, including speculative results.
  It also checks page contents, retained snapshots and delivery.
  Timing includes two policy changes, 12 cancellations without readback and 12 speculative rejections.
- `Vector` starts 24 independent requests at time zero. Each uploads four MiB, launches one kernel with 8,192
  dependent arithmetic steps and reads back four MiB. The [PJRT transfer manager](src/kernels/execution.rs)
  reserves a group of device inputs at the trial depth. Each accepts one packet. The trial includes allocation,
  draining transfer events and checking every output bit against a precomputed integer reference before
  returning the host buffer. This gives the copy engines longer intervals in which to overlap a kernel than
  the short attention calls.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
for order in forward reverse; do
  RYFT_KERNEL_OVERLAP=$order timeout 600 "$test_binary" --exact kernels::overlap::test_overlap_on_cuda \
    --nocapture --test-threads=1 > "overlap-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_overlap.py "overlap-$order.log" --samples "requests-$order.csv"
done

RYFT_KERNEL_OVERLAP=forward timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node \
  --cuda-memory-usage=true --sample=none --cpuctxsw=none --export=sqlite -o overlap \
  "$test_binary" --exact kernels::overlap::test_overlap_on_cuda --nocapture --test-threads=1 > overlap.log 2>&1
python3 crates/experimental/tools/megakernel_overlap.py overlap.log --trace overlap.sqlite --samples requests.csv
```

Use unprofiled elapsed time for throughput. Every request counts, including discarded work. Latency begins at
arrival and includes waiting for capacity. Service begins just before packing the accepted request. Both end
after consumption or rejection. The [analyzer](tools/megakernel_overlap.py) checks the queue bound and uses
1,324-byte marker readbacks to isolate each GPU window. It intersects packet and result copies with explicit
kernels and separately with all kernels. Combined fractions count simultaneous copies once and exclude weight
updates. A request's own kernel depends on its upload and precedes its readback, so intersections with explicit
kernels measure overlap across requests. A full host queue alone gives no such guarantee.

### Dispatching Short Kernels Concurrently

Hold the [independent page workload](#overlapping-independent-requests) at depth four. Compare inline
submission with four reusable [scoped workers](../ryft-kernels/src/pipeline.rs). Repeat both policies with
a [raw readback](src/kernels/readback.rs) in place of the typed copy. The raw path requires a single full
static shard in dense row-major order with exactly 16,384 bytes of storage. The helper falls back to a
typed copy on a layout mismatch. The analyzer requires all 144 copies to use the requested path.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
for order in forward reverse; do
  RYFT_KERNEL_SHORT=$order timeout 600 "$test_binary" --exact kernels::overlap::test_short_on_cuda \
    --nocapture --test-threads=1 > "short-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_overlap.py "short-$order.log" --samples "steps-$order.csv"
done

RYFT_KERNEL_SHORT=forward timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node \
  --cuda-memory-usage=true --sample=none --cpuctxsw=none --export=sqlite -o short \
  "$test_binary" --exact kernels::overlap::test_short_on_cuda --nocapture --test-threads=1 > short.log 2>&1
python3 crates/experimental/tools/megakernel_overlap.py short.log --trace short.sqlite --samples requests.csv
```

Use the same binary and adapter switches as above. Reverse the order of all four policies per adapter
and repeat with fixed CPU placement. Worker creation is reported separately. The caller starts the service
clock just before packing and records handoff when `binder.try_dispatch` returns. With zero workers this
includes the callback. With four workers the callback can run after handoff, so pending time can include
host dispatch. Compare arrival through delivery or discard, total elapsed time and the separate device
intersections. Validation compares every readback byte across policies, including rejected speculation.

### Measuring Prepared Dispatch

Keep the four independent request streams and depth four. The
[held-out comparison](src/kernels/pages.rs) changes token values and preserves the masks, shared prefix,
two replacements, cancellation and rejection schedule. It repeats both host dispatch policies and both copy
types, then runs prepared submission with typed and raw copies. Two further policies compare independent
row outputs with a fixed two-row grid. Only active rows already present under one request key can share
a launch. There is no wait for another arrival. Each key owns its own page publication decision.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
for order in forward reverse; do
  RYFT_KERNEL_PHASE2=$order timeout 600 "$test_binary" --exact kernels::overlap::test_phase2_on_cuda \
    --nocapture --test-threads=1 > "dispatch-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_overlap.py "dispatch-$order.log" \
    --samples "requests-$order.csv" --controls "controls-$order.csv" > "dispatch-$order.csv"
done
```

Use the [same profiling command](#dispatching-short-kernels-concurrently) with
`RYFT_KERNEL_PHASE2=forward` and `kernels::overlap::test_phase2_on_cuda`. Add `--trace dispatch.sqlite
--export reduced.sqlite` to the analyzer for that log. Retain unprofiled latency and throughput separately.
Controls keep the inputs on device and vary unpacking and result assembly. The host records allocation
and upload together, then submission, dependent copy, completion, wakeup and publication. Simultaneous
worker intervals contribute only once to wall time. The analyzer links a device event to a unique submitting
thread and callback when possible. PJRT can issue copies on a different thread. Within each four-request
tick, the analyzer uses clock bounds, dependencies and copy counts to enumerate possible owners. It counts
a copy as inferred only when every feasible assignment agrees. Unattributed work stays in the window total.

### Sharing a Submission Across Requests

The [submission test](src/kernels/pages.rs) uses four new streams with the same arrival and cancellation
schedule. It compares four inline calls, four workers and one invocation for all four requests. Each tick
already has four independent requests with the same active rows and weight generation. The group has
no admission delay. It uses one upload, the same explicit calls per active row, a single dense readback
unless cancelled and separate page updates. Each field starts at a multiple of 256 bytes for Mosaic.
This adds 720 bytes to the packet. Validation checks page contents and addresses, speculative results,
generation retirement and exact agreement across policies before timing delivery.

Build the release test binary as above, set `test_binary` to its path and run both orders.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
for order in forward reverse; do
  RYFT_KERNEL_SUBMISSION=$order timeout 600 "$test_binary" --exact kernels::overlap::test_submission_on_cuda \
    --nocapture --test-threads=1 > "submission-$order.log" 2>&1
  python3 crates/experimental/tools/megakernel_submission.py "submission-$order.log" > "submission-$order.csv"
done
```

Repeat with fixed CPU placement. On the Spark, put `taskset -c 5-9,15-19` before `"$test_binary"`.
Use the [profiling command](#dispatching-short-kernels-concurrently) in a separate run with
`RYFT_KERNEL_SUBMISSION=forward` and the test name above. Pass `--trace submission.sqlite --export reduced.sqlite`
to the [analyzer](tools/megakernel_submission.py) for that run. Check launch and transfer counts. Keep its
timings separate from the unprofiled results. The submission timer covers page binding and dispatch, ending
before the dependent copy. The per-request figure divides the median invocation time by the number of
requests in it. Worker submissions can overlap. Compare whole-request latency and throughput independently.

### Checking Partial Groups and Cancellation

The [fixed-width test](src/kernels/service.rs) stages two calls to the same binary recurrence. It packs
one or two active lanes into the same input buffer. Each invocation sends two selected IDs and two scores
back in a single 16-byte transfer. It reuses the destination after consumption. On one invocation the
second lane's result is discarded and the same position is retried. Two weight generations use the same
compiled program. The test checks every page version and compares separate validation snapshots with a
scalar calculation.

With the release test binary and CUDA environment from the preceding section, run the following command.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 timeout 600 "$test_binary" kernels::service:: --nocapture --test-threads=1
```

### Checking Graph Replay

The [replay test](src/kernels/replay.rs) keeps a fixed executable signature while the page map, valid lengths,
weights and buffer addresses change. Build the test binary with the features above, then run it directly so
the profiler only sees the test process. Use the matching adapter switch. The ordinary XLA control uses
`RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for the plain CUDA client. Run each row once with
`XLA_FLAGS=--xla_gpu_enable_command_buffer=` and again with the specified command types.

| `RYFT_KERNEL_REPLAY` | Command types        | Region                                              |
|----------------------|----------------------|-----------------------------------------------------|
| `xla`                | `FUSION`             | Ordinary append, attention and weighting             |
| `triton`, `cutile`   | `FUSION`             | Ordinary work around one uncaptured attention kernel |
| `mosaic`             | `FUSION,CUSTOM_CALL` | Native append and attention with ordinary weighting  |

```sh
export RYFT_KERNEL_REPLAY=mosaic RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
export XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL --xla_gpu_graph_min_graph_size=1"
timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node --cuda-memory-usage=true \
  --sample=none --cpuctxsw=none --export=sqlite -o replay \
  "$test_binary" --exact kernels::replay::test_replay_on_cuda --nocapture --test-threads=1 > replay.log 2>&1
python3 crates/experimental/tools/megakernel_replay.py replay.log --trace replay.sqlite \
  --export reduced.sqlite --kernels kernels.csv --api api.csv > phases.csv
```

Repeat without the profiler to time completion. The [analyzer](tools/megakernel_replay.py) uses readback
markers and associates CUDA graph launches with actual kernel nodes. Check the `observed` and `order` fields.
Uppercase letters mean graph nodes and lowercase letters mean ordinary launches. The letters X and R denote XLA
and explicit Ryft kernels, respectively. Use the same analyzer on the [direct CUDA test][cuda-test].
That test owns private modules and fixed bindings. It does not enable capture in either PJRT launcher.

For physical traffic on an authorized device, first produce `kernels.csv` for the **uncaptured** control.
The [counter checker](tools/megakernel_counters.py) selects one measured invocation after warmup. Use the
same binary, inputs, adapter, device and environment in a separate process. Repeat for each control and retain
the profiler version, launch names, grids, registers, pass counts and raw units.

```bash
counter=crates/experimental/tools/megakernel_counters.py
python3 "$counter" --definitions > metrics.csv
read -ra options <<< "$(python3 "$counter" kernels.csv --options)"
timeout 600 ncu "${options[@]}" --log-file raw.csv "$test_binary" --exact kernels::replay::test_replay_on_cuda \
  --nocapture --test-threads=1
python3 "$counter" kernels.csv --raw raw.csv > counters.csv
```

A permission failure or a missing metric leaves the measurement open. Logical transfer sizes and Nsight
Systems intervals cannot determine DRAM traffic or warp stalls.

## Mosaic GPU

After building the CUDA plugin, run the original native cases with
`RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 cargo test -p ryft-experimental --features mosaic-gpu,cuda-13 kernels::gpu`.
The adapter tests use the generated definition, `context.call_projected_kernel` and an explicit Mosaic compiler binding.
An additional explicit trace exercises asynchronous copies separately from the macro. The handwritten ABI probes
use `RYFT_PJRT_RUN_MOSAIC_GPU_SEAM_PROBE`.

The ignored assertion-failure test intentionally traps the device and must run in a separate process after the positive
cases. It requires successful native compilation followed by a CUDA launch or illegal-instruction failure; the failed
device context is then discarded.

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE=1 cargo test -p ryft-experimental \
  --features mosaic-gpu,cuda-13 kernels::gpu::test_assertion_failure_on_cuda -- --exact --ignored
```

On Hopper, `test_native_products_on_cuda` checks five WGMMA schedules, including explicit and compiler-selected
products, BF16 scale rounding and a partial wait. The attention test also runs a 64 × 16 × 16 tile with WGMMA
enabled. Both compare with independent references and check inputs before and after executable reload.
Set `RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS=1` as well to time 32 cached calls including host readback.

The TMA test issues copies from two different inputs, waits in reverse order and subtracts the results.
Other adapter cases cover dense and pair-wise sparse `NVFP4`, attention, and explicit
two-CTA cluster execution. The `NVFP4` cases require compute capability 12.0 or 12.1 and use packed bytes with
independent scalar decoding; sparse metadata covers all six ordered pair selections. Sparse scales span 32 logical
contraction elements, while dense scales span 16. The cluster case compares one and two CTAs for successive read-write
increments and checks partial-tile vector addition. Targets come from the actual device capability and explicit test
settings.
Unsupported requested features fail rather than selecting another instruction family.

The copy benchmark is separately enabled with `RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS=1` and the native kernel gate. It
compares ordinary asynchronous copies with TMA over 4096 elements, using one warmup and 32 cached invocations. Reported
times exclude compilation and upload but include dispatch and awaited host readback; they are not GPU-only timings.

Sparse invalid-metadata qualification also deliberately traps the device. Run its exact test in a separate process
after positive checks, with the existing `RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE=1` gate:

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE=1 \
  cargo test -p ryft-experimental --features mosaic-gpu,cuda-13 \
  kernels::gpu::test_nvfp4_sparse_invalid_metadata_on_cuda -- --exact --ignored
```

- [ ] For JAX-level support we need to be able to load the MLIR dialects and passes that are listed
  [here](https://github.com/jax-ml/jax/blob/d13a4754e3a8e265008ac3ab23c27d4cb244b8b9/jax/_src/interpreters/mlir.py#L601).
- [ ] We want to be able to instantiate a model (potentially with a sharding config) doing all necessary allocations.
  Then, we also want to be able to run initializers for the model parameters or load from files, making sure that
  only the relevant/appropriate shard is loaded on each device.
- [ ] The CUDA PJRT/JAX plugin does some additional initialization:
  ```python
  if cuda_plugin_extension:
    xla_client.register_custom_call_handler(
        "CUDA",
        functools.partial(
            cuda_plugin_extension.register_custom_call_target, c_api
        ),
    )
    for _name, _value in cuda_plugin_extension.ffi_registrations().items():
      xla_client.register_custom_call_target(
          _name, _value, platform='CUDA', api_version=1
      )
    xla_client.register_custom_type_id_handler(
        "CUDA",
        functools.partial(
            cuda_plugin_extension.register_custom_type_id, c_api
        ),
    )
    triton.register_compilation_handler(
        "CUDA",
        functools.partial(
            cuda_plugin_extension.compile_triton_to_asm, c_api
        ),
    )
  ```

## cuTile

The cuTile adapter experiments reuse the same `vector_add`, `sum`, and partial-tile `matmul` macro definitions and
independent scalar/interpreter oracles as Mosaic. Additional cases exercise two ordered updates through one
read-write parameter, repeated read-only arguments backed by the same device allocation, and canonical batching of
the unchanged vector definition. A separate `shard_map` case builds a kernel from the actual local tracer type on a
single-device manual mesh, retaining its varying-manual-axis metadata through native execution. A fractional matmul case
uses non-`TF32`-representable operands under `DotPrecision::default()` (`Comparison::DefaultDot`, which accepts either
the exact `FP32` product or the `TF32`-rounded `1.0` product permitted by `ct.mma`), while explicit
`DotInputPrecision::Highest` is rejected by `cuTile` admission rather than silently rounded and executes with exact IEEE
`FP32` bits under Triton. They select `ryft_cuda::kernels::cutile` through `CuTileCustomCallAdapter`, validate the
adapter manifest against the verified body and cubin, and serialize/reload the enclosing XLA executable in a fresh
session after setting the compiler's cancellation flag.
The reload and execution path must not invoke the compiler. Existing handwritten cuTile ABI probes remain separate.

Set `RYFT_CUTILE_TILEIRAS` to the pinned `tileiras` executable described in the `ryft-cuda` documentation, then run
`RYFT_PJRT_RUN_CUTILE_KERNELS=1 cargo test -p ryft-experimental --features cutile,cuda-13 kernels::cutile`.
An enabled request requires an actual CUDA13 platform and propagates compiler or device failures. Optionally set
`RYFT_CUTILE_ARTIFACT_DIRECTORY` to retain cubins, validated manifests, and serialized executables; the test log
records SHA256 hashes for all three. Numerical execution through both adapters is distinct from merely passing the
host oracle or parsing generated source. Native qualification results belong in the task evidence ledger.

The cuTile adapter must prove that a checked dimension conversion will succeed. It rejects unproved conversions and
standalone assertions before launching a compiler process because the device cannot reliably report these failures.
Verify the conversion and precision checks with
`cargo test -p ryft-experimental --features cutile kernels::cutile::test_checked_dimension_admission -- --exact` and
`cargo test -p ryft-experimental --features cutile kernels::cutile::test_highest_precision_admission -- --exact`.

[cuda-test]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#verification
[inkling]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md#profiling-a-resident-inkling-2-step
[tileiras]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#installation-and-identity

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
