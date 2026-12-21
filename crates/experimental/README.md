**Ryft Experimental**

---

_Integration Tests and Benchmarks for GPU Kernels_

---

Use the [host checks](#portable-kernels) to compare portable kernels with independent calculations, then run the [GPU
checks](#checking-gpu-results) to see whether the compiled kernels reproduce the interpreter's results. This unpublished
crate tests compilation and execution. It exposes no supported runtime APIs.

The [decode tests](#checking-paged-decode) exercise cache updates, partial batches and cancellation. Use the [kernel
benchmarks](../ryft-kernels/tools/benchmarks/USAGE.md#workloads) to compare performance across revisions. See the
[regression baseline format](tools/kernel_baseline.md) for recording and comparing AOT measurements and the [seeded
stress tests](tools/KERNEL_STRESS.md) for reproducing compiler failures.

Run the commands from the repository root. Commands with a time limit use GNU `timeout`. For host checks, start with the
device test switches unset. The GPU examples below export some of these switches for later commands.

## GPU Integration Tests

The cuTile CUDA probe checks that Ryft can run a particular exported cubin, including after reloading its enclosing XLA
executable. Recompiling the Python source through JAX would exercise a different artifact.

1. Run [the vector addition exporter](tools/cutile/export_vector_add.py) with `cuda-tile[tileiras]==1.5.0` for the
   `cutile_python_v2` calling convention. Pass the target as `--gpu-code` and choose paths for `--output-cubin` and
   `--output-metadata`. Worker failures and timeouts retain diagnostics without replacing previous exports.
2. Set `RYFT_CUTILE_CUBIN` and `RYFT_CUTILE_METADATA` to the resulting cubin and JSON metadata paths. Enable the
   `cuda-13` feature and set `RYFT_PJRT_RUN_CUTILE_SEAM_PROBE=1`.
3. Run the probe from the checkout root. It checks the checksum, ELF architecture and launch contract before launching
   through the production XLA FFI adapter in `ryft_cuda::xla`. It then serializes the executable, reloads it and runs
   the kernel again.

```sh
RYFT_PJRT_RUN_CUTILE_SEAM_PROBE=1 cargo test -p ryft-experimental --features cuda-13 \
  jax::cutile::test_cutile_cubin_on_xla_ffi_cuda_stream -- --exact
```

The [Mosaic GPU probes](src/jax/mosaic_gpu.rs) compile the shared vector addition and tiled matrix multiplication cases
with [`ryft-mosaic`](../ryft-mosaic/README.md) and its XLA adapter. The host check reparses the StableHLO sent to PJRT
and compares the embedded module and hash byte for byte. With `RYFT_PJRT_RUN_MOSAIC_GPU_SEAM_PROBE=1` and `cuda-12` or
`cuda-13`, PJRT runs both kernels before and after executable reload. The probes also check native diagnostics for
invalid configurations and repeat compilation under Compute Sanitizer. Set `MOSAIC_GPU_DUMP_PTX=1` and point
`MOSAIC_GPU_DUMP_TO` at an empty directory to check the generated entry and device target.

Run [GPU probes (manual)](../../.github/workflows/gpu_probes.yaml) from the Actions tab on a trusted revision. It uses
paid Linux x86_64 H100 runners for Mosaic GPU on CUDA 12 and 13 and for cuTile on CUDA 13. Pull requests do not start
these jobs. The workflow has no aarch64 GPU runner. The DGX Spark provides manual aarch64 CUDA 13 execution
qualification. Neither substitutes for the other platform builds. The remaining platform matrix is deferred during
kernel development.

The workflow builds the CUDA plugin from source and uses it for both probes and an ordinary PJRT compilation control.
CUDA memcheck retains full leak logs. [The comparison script](tools/compare_sanitizer_leaks.py) requires identical cuDNN
initialization allocations in the control and probe, with no other sanitizer errors. Matching retained allocations do
not establish a leak-free process.

Racecheck, synccheck and initcheck run separately. The generic CUDA launcher suite checks its concurrent cache contract.
These CUDA tools do not establish host ASan/TSan coverage. PTX evidence must identify each slice's entry and device
architecture together.

## Portable Kernels

The [shared kernels](src/kernels/mod.rs) use `#[kernel]` to express vector addition, reductions, tiled matrix
multiplication and a copy through aligned scratch, among other operations. The reference interpreter checks the
definitions against independent calculations. A native test stages the kernel in an XLA trace and selects a compiler
explicitly. If the selected compiler fails, the test fails. The [PJRT probes](#gpu-integration-tests) run separately
from the adapter tests.

The [additional cases](src/kernels/qualification.rs) cover a loop independent of private scratch, the same loop with a
disabled branch or empty unroll, two 67-element copies in one batch, `argmax`, a dynamic cache update, [paged
attention](../ryft/examples/kernels/paged_decode/kernels.rs) and a bounded `while` loop. The eight source cases have six
distinct semantic keys. The attention tests compare the three `F32` outputs and the final `BF16` merge with a scalar
calculation. They exercise 16, 32 and 64 tokens per page, indirect and repeated pages, empty splits and NaNs outside the
live tokens. For the remaining cases, every output bit must match.

Run the host checks from the repository root. The last command also checks lowering by each compiler for compute
capability 12.1. No CUDA device is required.

```sh
timeout 600 cargo test -p ryft-experimental --lib kernels::test_macro_kernels_interpretation
timeout 600 cargo test -p ryft-experimental --lib kernels::qualification::
timeout 600 cargo test -p ryft-experimental --lib --features triton,cutile,mosaic-gpu \
  test_compiler_admission -- --nocapture
```

The admission probes verify and serialize Mosaic GPU modules. They deliberately use a missing `tileiras` to test cuTile
lowering without running the assembler. On CPU archives a missing Triton target is reported after module verification. A
missing TritonGPU barrier prevents lowering `extract_negatives` altogether. These probes cover 18 original definitions
and eight additional source cases on each adapter. Keep the reported stages separate when [checking GPU
results](#checking-gpu-results).

### Checking GPU Results

Use a CUDA 13 build of the native archive with a matching plugin and set `RYFT_CUTILE_TILEIRAS` to the real
[assembler][tileiras]. Set the environment variable for the adapter you want to exercise. For example, run the Triton
tests with the following command.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 timeout 600 cargo test -p ryft-experimental --lib \
  --features cuda-13,cutile,triton,mosaic-gpu kernels::qualification:: -- --nocapture --test-threads=1
```

Replace the Triton switch with `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` and then `RYFT_PJRT_RUN_CUTILE_KERNELS=1` for two
more runs. Check the logs for actual launches and numerical comparisons. Without its device switch a test can return
successfully before launching a kernel.

Cargo reports such a test as passed whether or not it reached a device. Without its switch, the test returns before it
creates a client. With the switch, it fails if the build has no CUDA feature or the plugin fails to load, and most tests
also fail if no CUDA client ran the case (e.g., `RYFT_PJRT_RUN_TRITON_KERNELS enabled without a CUDA 13 device`). The
[shared runner](src/kernels/execution.rs) prints `adapter <name>, CUDA 13, compute capability <major>.<minor>` to
standard error before each comparison, with `Triton`, `CuTile` or `Mosaic` as the name. Run with `--nocapture` and look
for that line for every adapter you enabled. A run without it qualifies nothing on the device.

To cover the original 18 definitions, enable all three adapters and set `RYFT_KERNEL_MATRIX=1`. Count lowering
separately from execution of reloaded programs. Each matrix row must reproduce the interpreter's complete results twice
and preserve its inputs. A second group of eight sources uses independent scalar oracles.

```sh
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1
RYFT_KERNEL_MATRIX=1 RYFT_RUN_TRITON_COMPILER_TESTS=1 timeout 600 cargo test --locked --release \
  -p ryft-experimental --features cuda-13,triton,cutile,mosaic-gpu --lib -- --nocapture --test-threads=1 \
  kernels::compilers::test_compiler_admission kernels::qualification:: kernels::precision::test_f16_on_cuda \
  kernels::precision::test_f16_compiler kernels::gpu::test_native_products_on_cuda
```

The [precision fixtures](src/kernels/precision.rs) compile masked `F16` products and reductions for CUDA and `gfx942`.
The ROCm XLA adapter currently accepts `F32` buffers. On an AMD host, set `XLA_FLAGS=--xla_gpu_enable_command_buffer=`
and `RYFT_PJRT_RUN_ROCM_KERNELS=1` before running `kernels::precision::test_f32_on_rocm` with features `triton,rocm-10`
to execute a masked vector addition after reloading the executable in a fresh session. Only a real launch counts as
device qualification.

The Mosaic native product test uses the live device capability. It requires WGMMA on Hopper and tensor memory on a
supported datacenter target. On GB10 it checks both rejections before submitting either operation.

The [runner](src/kernels/execution.rs) stages the kernel and its merge, if present, into one program. It reloads the
serialized executable in a fresh session before comparing results. The first three sources reuse one program when their
semantic keys and compiler configurations match. Each input in the eight cases runs twice with fresh buffers. The runner
checks the original inputs after reading back all results, including the complete cache in the update test.

The attention fixture uses `BF16` queries of shape `[1, 32, 128]`, keys and values of shape `[8, 3, 16, 128]`, a `U32`
page table of shape `[1, 2, 2]` and lengths of shape `[1, 2]`. The relative error limits are 0.00002 for `F32` and
0.0078125 for `BF16`. Zero and `f32::MIN` must match exactly. Additional runs vary the loop form and page size. Count a
call to the executable separately from the individual kernels it launches. On the DGX Spark, the [attention
check](src/kernels/qualification.rs) reported the largest absolute error for each output across 37 attention calls per
adapter.

A separate set of variations checks observable predicate effects, `argmax` on the first axis and a singleton axis,
interior and nested batch axes, copies from a shared input, updates to two independent caches and attention with 19
tokens in one split. These checks and the separate merge kernels fall outside the eight source cases used for the
admission count.

### Selecting and Reloading an Implementation

Run the [attention comparison](src/kernels/selection.rs) with the three adapter switches above and the [projection
comparison](../ryft-experiments/src/inkling_2_decode/benchmark.rs) with cuTile. Build the test executables once. Start
each command in a fresh process, with an empty directory for the first search.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_KERNEL_SELECTION_CACHE="$(mktemp -d)"
for mode in prepare reload; do
  RYFT_KERNEL_SELECTION=$mode timeout 600 cargo test --locked --release -p ryft-experimental \
    --features cuda-13,cutile,mosaic-gpu,triton --lib kernels::selection::test_attention_on_cuda \
    -- --exact --nocapture --test-threads=1
  RYFT_KERNEL_SELECTION=$mode timeout 600 cargo test --locked --release -p ryft-experiments \
    --features cuda-13,cutile --lib inkling_2_decode::benchmark::test_selection_on_cuda \
    -- --exact --nocapture --test-threads=1
done
```

Check the selected implementation, exclusions, ordinary result, samples, executable cache statistics and measurement
cache hit. The first workload compares a split and merge region with a fused worker. Both expose the normalized result.
The second uses synthetic `BF16` weights at reduced and Mini shapes. The down projection stays on the ordinary path. A
reload rechecks live eligibility and results. Once published, the same selection can serve repeated requests without
going through preparation again.

### Comparing Independently Written Kernels

Use [the Rust fixture test](src/kernels/comparison.rs) to freeze all seven workloads. The interpreter checks the scalar
references before export. Inputs include partially occupied product tiles, repeated routes, empty pages with NaN
padding, skewed lengths and a physically permuted page pool. Each trial checks the complete output and all original
inputs. The mutable cache and rejected writes are checked separately by the [paged decode
tests](#checking-paged-decode). These are small operator comparisons.

Build the CUDA test binary from the checkout root.

```sh
timeout 600 cargo test --locked --release -p ryft-experimental \
  --features cuda-13,cutile,mosaic-gpu,triton --lib --no-run
```

Set `test_binary` to the absolute path of the executable Cargo prints. Install JAX and PyTorch in separate [pinned
environments](tools/kernel_comparison_requirements.txt) with CUDA and Python development headers. Set `jax_python` and
`torch_python` to their absolute paths. Enable [all three adapters](#checking-gpu-results).

The commands below print the path to a fresh results directory. Look there for the shared `inputs.json` fixture, one log
per framework and the CSV summaries.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TRITON_CACHE_DIR="$(mktemp -d)"
compare="$PWD/crates/experimental/tools/kernel_comparison.py"
(
  set -e
  results="$(mktemp -d)"
  cd "$results"
  pwd
  RYFT_KERNEL_FIXTURES=inputs.json timeout 600 "$test_binary" --exact kernels::comparison::test_fixtures
  RYFT_KERNEL_COMPARISON=run timeout 600 "$test_binary" --exact kernels::comparison::test_comparison_on_cuda \
    --nocapture --test-threads=1 > ryft.log 2>&1
  timeout 600 "$jax_python" "$compare" inputs.json --run pallas > pallas.log
  timeout 600 "$torch_python" "$compare" inputs.json --run triton > triton.log
  timeout 600 "$torch_python" "$compare" inputs.json --run autotune
  for name in ryft pallas triton; do
    python3 "$compare" inputs.json --log "$name.log" > "$name.csv"
  done
)
```

From the results directory, repeat the runs with `timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node
--cuda-memory-usage=true --sample=none --cpuctxsw=none --export=sqlite -o NAME` in place of `timeout 600`. Use
`RYFT_KERNEL_COMPARISON=trace` for Rust and append `--profile` for Python. Redirect each second run to
`NAME-profile.log`, including stderr, then append `--trace NAME-profile.log NAME.sqlite` to the matching analysis
command. A 1,324-byte device readback precedes each resident call. The next result copy closes the window. The device
span includes gaps between kernels. The process memory peak in those windows includes previously allocated pools. It
cannot be attributed exclusively to one kernel.

- The [Pallas](tools/kernel_pallas.py) and [Triton](tools/kernel_triton.py) kernels both try four and eight warps at one
  stage. The Ryft variants use the same alternatives as the [schedule comparison](#comparing-schedules) for warp count,
  cuTile optimization level and Mosaic thread count. Ordinary XLA and PyTorch matrix multiplication use their library
  defaults. `F32` products use exact dyadic inputs. Attention uses `F32` accumulation and rescales every page, rounding
  the weights for the value product and the final answer to `BF16`.
- Each candidate must pass before three warmups. The first five synchronized resident samples select between variants.
  The remaining ten report median and tail latency. Each sample also measures a separate call from fresh host input
  copies to fully materialized host output. First-result time includes setup and validation after fixture construction
  and framework initialization. Compilation measures preparation of one specialization. Repeated signatures report
  preparation time separately. Triton reports cubin and shared memory bytes. XLA and Pallas report serialized executable
  and temporary bytes. Missing metrics are left blank.
- The separate [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html) run keys the
  two launch configurations by product dimensions. It checks both shapes twice. The timed comparison enumerates both
  configurations so each has identical checks and a held-out series. Ryft's selection API also compares different
  definitions and multi-launch regions and validates their output and state contracts.

### Checking Tile Pipelines and Matrix Products

The [tile tests](src/kernels/tiles.rs) compare direct loads, one scratch slot and two slots with full or partial waits.
The [matrix tests](src/kernels/matrix/mod.rs) use the same kernels and scalar reference as the [matrix
benchmark](../ryft-kernels/tools/benchmarks/kernels/matrix/products.rs). They check serialization, rounding, bounded
storage and padded tails. The completion test alternates resident and freshly uploaded inputs while varying the polling
budget.

Use the release test binary built above with Mosaic GPU enabled.

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 timeout 600 "$test_binary" kernels::tiles:: kernels::matrix:: \
  --nocapture --test-threads=1
```

### Comparing Schedules

Set `RYFT_KERNEL_COMPARE_SCHEDULES=1` together with at least one adapter flag. For example, use the following command on
a CUDA 13 system with the Triton compiler.

```sh
RYFT_KERNEL_COMPARE_SCHEDULES=1 RYFT_PJRT_RUN_TRITON_KERNELS=1 \
  timeout 600 cargo test -p ryft-experimental --features cuda-13,cutile,triton,mosaic-gpu \
  --lib kernels::benchmarks:: -- --nocapture --test-threads=1
```

The [comparison](src/kernels/benchmarks.rs) measures the following five workloads.

- Multiply `F32` matrices of shapes `[33, 35]` and `[35, 34]`, including non-zero contributions from the partial tiles.
- Copy two distinct `F32` vectors of length 67 through private scratch.
- Update row 1 in an `I32` cache of shape `[3, 6]`.
- Run paged attention twice, once with guarded loads and once with a bounded predicate. Both use 16 tokens per page,
  lengths `[19, 0]` and the same final merge.

Each comparison starts with the default schedule. The alternatives change one setting at a time. They request one, two
or three pipeline stages, a buffering depth of two, or a scratch budget of zero or 49,152 bytes. One more candidate
changes the compiler settings to eight warps for Triton, optimization level two for cuTile or 64 threads per block for
Mosaic GPU. The runner reports rejected configurations and skips duplicate keys.

Each accepted configuration runs twice before timing. The runner checks the outputs again in each of 11 rounds,
reversing candidate order on alternate rounds. Both attention loops run in the same rounds, paired for each schedule.
The runner reports the median, minimum and maximum time for upload, synchronized execution, readback and the whole call.
Execution includes host dispatch and waiting for all results. The whole call includes fresh buffer allocation and
transfers. Output comparisons and checks on the original inputs happen outside the measured intervals. The runner
separately times staging, lowering, compilation and the combined serialization and reload step. The lowest observed
median refers to synchronized execution for these inputs on this device. The DGX Spark comparison reported the observed
ranges for both attention loops.

## Checking Paged Decode

The [decode tests](src/kernels/megakernel.rs) compare ordinary XLA and explicit kernels with a scalar reference. The
[attention sweep](src/kernels/sweep.rs) changes lengths, page reuse and page order on the same executable. It uses
separate references for each split layout because changing the reduction order changes where weights are rounded. The
[projection tests](src/kernels/projections.rs) check the projected result as well.

The [cache tests](src/kernels/cache.rs) exercise donated buffers and a shared prefix. The [page
tests](src/kernels/pages.rs) compare page replacements and attention across input layouts and active row masks. The
[pipeline test](src/kernels/overlap.rs) checks each request before reusing its readback buffer. The [worker
tests](src/kernels/workers.rs) encode the logical task number in the output to detect incorrect assignments. The
[persistent workers](src/kernels/persistent.rs) carry state across steps.

Run the host checks with all three compiler features enabled and the device switches unset.

```sh
timeout 600 cargo test --locked -p ryft-experimental --lib --features cutile,triton,mosaic-gpu kernels::
```

For GPU checks, use the [release test binary](#comparing-independently-written-kernels) and the [adapter
switch](#checking-gpu-results) for the backend you want to test. This example uses Triton. Run the larger shape and
projection sweeps separately.

```sh
export RYFT_PJRT_RUN_TRITON_KERNELS=1
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
timeout 600 "$test_binary" kernels::megakernel:: kernels::workers:: kernels::persistent:: kernels::cache:: \
  kernels::pages:: kernels::overlap:: --nocapture --test-threads=1
RYFT_KERNEL_SWEEP=1 timeout 600 "$test_binary" --exact kernels::sweep::test_sweep_on_cuda --nocapture
RYFT_KERNEL_PROJECTIONS=1 timeout 600 "$test_binary" --exact kernels::projections::test_projections_on_cuda --nocapture
```

For timings, use the [matrix, pages and transfers workloads](../ryft-kernels/tools/benchmarks/USAGE.md#workloads), the
[paged attention comparison](../ryft-kernels/tools/benchmarks/USAGE.md#measure-the-paged-attention-boundary) and the
[worker control](../ryft-kernels/tools/benchmarks/USAGE.md#worker-control).

```sh
python3 crates/ryft-kernels/tools/benchmarks/run.py --workloads matrix pages transfers
```

### Checking Partial Groups and Cancellation

The [fixed-width test](src/kernels/service.rs) stages two calls to the same binary recurrence. It packs one or two
active lanes into the same input buffer. Each invocation sends two selected IDs and two scores back in a single 16-byte
transfer. It reuses the destination after consumption. On one invocation the second lane's result is discarded and the
same position is retried. Two weight generations use the same compiled program. The test checks every page version and
compares separate validation snapshots with a scalar calculation.

With the release test binary and CUDA environment from the preceding section, run the following command.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 timeout 600 "$test_binary" kernels::service:: --nocapture --test-threads=1
```

### Checking Graph Replay

The [replay test](src/kernels/replay.rs) keeps a fixed executable signature while the page map, valid lengths, weights
and buffer addresses change. Build the test binary with the features above, then run it directly so the profiler only
sees the test process. Use the matching adapter switch. The ordinary XLA control uses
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
python3 crates/ryft-cuda/tools/benchmarks/replay.py replay.log --trace replay.sqlite \
  --export reduced.sqlite --kernels kernels.csv --api api.csv > phases.csv
```

Repeat without the profiler to time completion. The [analyzer](../ryft-cuda/tools/benchmarks/replay.py) uses readback
markers and associates CUDA graph launches with actual kernel nodes. Check the `observed` and `order` fields. Uppercase
letters mean graph nodes and lowercase letters mean ordinary launches. The letters X and R denote XLA and explicit Ryft
kernels, respectively. Use the same analyzer on the [direct CUDA test][cuda-test]. That test owns private modules and
fixed bindings. It does not enable capture in either PJRT launcher.

## Mosaic GPU

Run the [PJRT probes](#gpu-integration-tests) and the adapter tests separately after building the CUDA plugin.

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_SEAM_PROBE=1 cargo test -p ryft-experimental --features cuda-13 jax::mosaic_gpu::
RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 cargo test -p ryft-experimental --features mosaic-gpu,cuda-13 kernels::gpu::
```

The adapter tests stage kernel definitions with `context.call_kernel` and an explicit Mosaic GPU compiler binding.
Matrix multiplication covers exact cancellation and a non-zero contribution from every partial tile.

The ignored assertion-failure test intentionally traps the device and must run in a separate process after the positive
cases. Native compilation must succeed. The CUDA launch must then fail with a launch or illegal-instruction error.
Discard the failed device context afterward.

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE=1 cargo test -p ryft-experimental \
  --features mosaic-gpu,cuda-13 kernels::gpu::test_assertion_failure_on_cuda -- --exact --ignored
```

On Hopper, `test_native_products_on_cuda` checks five WGMMA schedules, including explicit and compiler-selected
products, `BF16` scale rounding and a partial wait. The attention test also runs a 64 × 16 × 16 tile with WGMMA enabled.
Both compare with independent references and check inputs before and after executable reload. Set
`RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS=1` as well to time 32 cached calls including host readback.

The TMA test issues copies from two different inputs, waits in reverse order and subtracts the results. On compute
capability 12.0 and 12.1, the dense and pairwise sparse `NVFP4` tests decode packed bytes independently and check the
inputs and results before and after executable reload. Sparse metadata uses all six ordered pair selections and
distinguishes the four lanes supplying each fragment. Sparse scales span 32 logical contraction elements and dense
scales span 16. Other targets check that compilation rejects these instructions.

The cluster case compares one and two CTAs for successive read-write increments and checks partial-tile vector addition.
Targets come from the actual device capability and explicit test settings.

The copy benchmark is separately enabled with `RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS=1` and the native kernel gate. It
compares ordinary asynchronous copies with TMA over 4096 elements, using one warmup and 32 cached invocations. Reported
times include dispatch and the wait for host readback. They exclude compilation and upload.

The sparse metadata test deliberately traps the device and requires compute capability 12.0 or 12.1. Run it in a
separate process after the positive checks.

```sh
RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE=1 \
  cargo test -p ryft-experimental --features mosaic-gpu,cuda-13 \
  kernels::gpu::test_nvfp4_sparse_invalid_metadata_on_cuda -- --exact --ignored
```

## cuTile

The cuTile adapter tests reuse Mosaic's `vector_add`, `sum` and partial-tile `matmul` definitions, scalar references and
interpreter checks. They also cover two ordered updates through one read-write parameter, repeated read-only arguments
sharing a device allocation and canonical batching of the unchanged vector definition. A `shard_map` case builds a
kernel from the local tracer type on a single-device manual mesh. The varying manual axes must survive native execution.

### Checking Admission on the Host

The cuTile adapter must prove that a checked dimension conversion will succeed. The device cannot reliably report
conversion failures or failed assertions, so the adapter rejects unproved conversions and standalone assertions before
launching a compiler process.

The fractional matrix product uses operands that `TF32` cannot represent exactly. With `DotPrecision::default()`,
`Comparison::DefaultDot` accepts either the exact `FP32` product or the `TF32`-rounded result of `1.0` permitted by
`ct.mma`. With `DotInputPrecision::Highest`, cuTile must reject the kernel during admission. Triton executes the same
case with exact IEEE `FP32` bits.

```sh
cargo test -p ryft-experimental --features cutile kernels::cutile::test_checked_dimension_admission -- --exact
cargo test -p ryft-experimental --features cutile kernels::cutile::test_highest_precision_admission -- --exact
```

### Checking Execution on CUDA

Set `RYFT_CUTILE_TILEIRAS` to the [pinned assembler][tileiras]. This command requires a CUDA 13 platform and propagates
compiler and device failures. Set `RYFT_CUTILE_ARTIFACT_DIRECTORY` to retain the cubins, validated manifests and
serialized executables. The log records SHA256 hashes for all three.

```sh
RYFT_PJRT_RUN_CUTILE_KERNELS=1 cargo test -p ryft-experimental --features cutile,cuda-13 kernels::cutile
```

The tests select `ryft_cuda::kernels::cutile` through `CuTileCustomCallAdapter` and check the adapter manifest against
the verified body and cubin. They serialize the enclosing XLA executable, set the compiler's cancellation flag and
reload in a fresh session. Reload and execution must succeed without calling the compiler again.

Check numerical results on both adapters separately. Passing the host checks or parsing generated source leaves device
execution untested. The handwritten cuTile ABI probes run separately.

## Open Questions

- [ ] Check which [MLIR dialects and passes used by JAX][jax-mlir] Ryft still needs to load.
- [ ] Check which CUDA plugin registrations Ryft needs for custom calls, FFI handlers, custom type IDs and Triton
  compilation.
- [ ] Support initializing a sharded model or loading only the shards needed on each device.

[cuda-test]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#verification
[jax-mlir]:
  https://github.com/jax-ml/jax/blob/d13a4754e3a8e265008ac3ab23c27d4cb244b8b9/jax/_src/interpreters/mlir.py#L601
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
