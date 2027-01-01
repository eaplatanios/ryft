**Kernel Benchmarks**

---

*Compare two versions of Ryft's kernel authoring and compilation code on the same GPU.*

---

Use the [runner](run.py) to find out whether a change to a kernel or macro affects execution time. It compares two
versions of `crates/ryft-kernels/src` and `crates/ryft-macros/src` while keeping the rest of the workspace fixed.

- **A (baseline)** uses the Git revision selected by `--baseline`, which defaults to `HEAD`.
- **B (working tree)** uses the files in your checkout, including staged and unstaged changes.

With a clean working tree, `--baseline HEAD` measures the same sources twice. Use `--baseline HEAD^` to compare the
previous commit with your current checkout. To analyze existing measurements, skip to [Reading a Run](#reading-a-run).

## Check the Setup Without a GPU

Run the commands in this guide from the repository root with Python 3.11 or newer. Keep `tools` set in the same shell.
The [offline tests](test_analyze.py) check the analyzer without building Rust code. For the build check, you also need
Git, `tar` and the repository's Rust toolchain.

```sh
tools=crates/ryft-kernels/tools/benchmarks
python3 "$tools/test_analyze.py"
python3 "$tools/run.py" --baseline HEAD --check
```

`--check` type-checks both versions with the Triton, cuTile and Mosaic adapters enabled. It skips the CUDA PJRT plugin
and exits before collecting timings. Cargo caches the build under `target/ryft-kernels-benchmarks/build` or the
corresponding path under `CARGO_TARGET_DIR`.

## Measure a Change on One GPU

Choose an idle physical GPU on Linux with CUDA 13 and a compatible PJRT plugin. The runner defaults to the sole visible
GPU. If CUDA can see several devices, pass a physical index or full `GPU-…` UUID from `nvidia-smi -L` to `--gpu`. This
example measures matrix products on physical GPU 4. The optional `--profile` flag also collects a separate pair of
traces and requires Nsight Systems (`nsys`).

```sh
nvidia-smi -L
python3 "$tools/run.py" --gpu 4 --workloads matrix --profile
```

Look for the A/B column in the printed comparison. A ratio above one favors the working tree. Check the A/A spread
before interpreting a small difference. The runner prints the [results directory](#reading-a-run) for each run, so the
example produces one directory for the ordinary comparison and a second for the profiles.

The runner asks the CUDA driver which devices are visible under the inherited [environment
settings](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html). If CUDA exposes
only physical GPU 4 as local device 0, omit `--gpu` or use `--gpu 4`. A hidden GPU or a MIG instance cannot be selected.
The runner records the physical index and UUID in `run.json` and sets `CUDA_VISIBLE_DEVICES` to the full UUID for each
benchmark and Nsight Systems process.

For cuTile, set `RYFT_CUTILE_TILEIRAS` to the absolute path of the [Tile IR assembler][tileiras]. The runner records its
version, sets the adapter switches and disables XLA command buffers for each invocation.

### Choose the Workloads and Baseline

The first command runs all three [default workloads](#workloads). The second limits the comparison to pages and
transfers on two adapters. The third profiles the matrix workload against the previous commit. These examples assume
only one GPU is visible.

```sh
python3 "$tools/run.py" --baseline HEAD
python3 "$tools/run.py" --baseline HEAD --workloads pages transfers --adapters CuTile Triton
python3 "$tools/run.py" --baseline HEAD^ --workloads matrix --profile
```

Choose a trusted baseline compatible with the working manifests, lockfile and other crates. The runner copies the Ryft
packages and adds the [target and development dependencies](benchmark.toml) only to the temporary `ryft-kernels`
manifest. Cargo can drop unused packages and add local edges. New external versions or checksums fail the run. Both
release binaries use the same resolved lockfile. The source checkout, workspace membership and published kernel
dependencies stay unchanged. On a machine without repository history, pass `--baseline-dir PATH` with a source export
containing the same two directories under `PATH/crates`.

## Compare Explicit Blackwell Kernels with cuTile

The [Blackwell runner](blackwell.py) uses the working tree only. It adds the [fixtures](blackwell/mod.rs) to a temporary
CUDA test build so they can reuse the driver context. Run the host checks without an assembler or GPU.

```sh
python3 "$tools/blackwell.py"
```

Set `RYFT_CUTILE_TILEIRAS` to the absolute path of a compatible assembler. Use `--assemble` to compile and restore
attention artifacts for `sm_100`, `sm_120` and `sm_121` without executing them. For device measurements, expose one idle
Blackwell GPU and add `--execute`.

```sh
CUDA_VISIBLE_DEVICES=0 python3 "$tools/blackwell.py" --assemble --execute
```

On the device, the explicit PTX and cuTile kernels use the same verified definition. The runner restores the PTX
artifacts before launching them and checks both implementations against the interpreter. It reverses candidate order on
the second pass. Each pass warms up with five launches and reports five batches of 100 launches, including one stream
synchronization per batch. Pool the ten samples per candidate and compare medians. Times exclude assembly, allocation
and host transfers.

- [Paged attention](blackwell/attention.rs) uses one warp per concurrent split. Candidates 1 through 3 cap the number of
  concurrent splits at one, two or three. Compare candidate 3 across split counts for a fixed policy. Query, key and
  output use one of `BF16` and `F16`. Values and rounded weights can use either independently. Both products accumulate
  in `F32`. The fixtures check exact results, though approximate exponentials can differ on other inputs.
- [Local products](blackwell/matrix/mod.rs) include an optional ReLU. The tensor-memory candidates require `sm_100a`.
  Other targets run only the ordinary Tile IR control for these products. For multi-GPU gathered products, use the
  [collective benchmarks](collective/USAGE.md).

## Check a Routed Kernel on the Host

Before timing pages or transfers, both builds run a [six-call trace](kernels/profile.rs) in the interpreter outside the
measured processes. The trace uses two lanes of `BF16` values. With one active lane, the kernel computes the gate and up
projections directly. With both lanes active, it uses the ordinary gather and dot. Both paths use the ordinary down
projection. The test checks clipped routes, exact projection outputs, cancellation and retry, retained pages and weight
replacement. It does not measure service latency.

To run just this check without XLA or a GPU, use the current kernel sources in a temporary workspace.

```sh
PYTHONPATH="$tools" python3 -B - <<'PY'
from pathlib import Path
import shutil
import tempfile
import run

with tempfile.TemporaryDirectory() as directory:
    workspace = run.copy_workspace(Path(directory))
    package = workspace / "crates/ryft-kernels"
    (package / "tests").mkdir(exist_ok=True)
    shutil.copy(package / "tools/benchmarks/kernels/profile.rs", package / "tests/profile.rs")
    run.resolve_workspace(workspace, "ryft-kernels")
    print(run.command("cargo", "test", "--locked", "-p", "ryft-kernels", "--test", "profile", cwd=workspace))
PY
```

To check device execution, use the [CUDA benchmark build](#check-tensor-memory-on-b200) and set `first` to one GPU's
UUID. The [projection check](kernels/qualification.rs) compiles and reloads the direct kernel and the ordinary XLA
gather and dot separately. Both run on all six packets, including canceled and padded lanes. The test compares every
result and verifies that neither executable changed any input. Page ownership and the down projection stay on the host.

```sh
CUDA_VISIBLE_DEVICES="$first" RYFT_PJRT_RUN_TRITON_KERNELS=1 XLA_FLAGS=--xla_gpu_enable_command_buffer= \
    timeout 600 "$build/test-A" --ignored --exact --nocapture kernels::qualification::test_routed_profile_on_cuda
```

For cuTile, replace `RYFT_PJRT_RUN_TRITON_KERNELS=1` with `RYFT_PJRT_RUN_CUTILE_KERNELS=1` and set
`RYFT_CUTILE_TILEIRAS` to the assembler executable.

## Workloads

The default run includes pages, transfers and matrix. Use `--adapters Triton CuTile Mosaic` to select adapters for the
page and transfer tests. Matrix and tensor memory use Mosaic. The [workload definitions](workloads.py) specify the
expected cases, order, reference policy, environment and sample counts.

The [shared runner](kernels/execution.rs) times host dispatch and waits for the execution fence on all participating
devices. Timings on resident inputs exclude uploads and result readback.

- [Pages](kernels/pages.rs) compares separate uploads, a packed input and replacement of only active pages. The last
  policy also fuses append and attention.
- [Transfers](kernels/readback.rs) compares blocking transfers, asynchronous uploads and queued readback using the same
  three warmed page programs. If every restored executable reports a dense row-major attention result, the benchmark
  can read the single static BF16 shard directly after checking its physical size. Otherwise, PJRT converts the result
  to row-major order. Both paths retain the destination until completion and wait for the producer and the copy. Both
  workloads use 39 ticks with 66 active rows. Validation checks the published cache, retained inputs, replacements and
  generations, cancellation and attention. Cache bytes and zero results must match exactly. The `BF16` attention
  relative error limit is 1/128. Both workloads request `Mma::Warp` for Mosaic. The decoder multiplies four query rows
  at a time with `F32` accumulation. Mosaic infers the block size from the number of independent output fragments.
- [Matrix](kernels/matrix/mod.rs) runs 1,024 `BF16` products per launch on Mosaic GPU for six contraction lengths. The
  scalar `F32` oracle must agree exactly on the original inputs and a second sample with a padded tail. Four warmups
  precede 32 synchronized calls per schedule. Each round rotates the first schedule. A finite schedule that exceeds
  shared memory at 32 tiles must report its required bytes and the device limit. Such a case is unsupported and receives
  no ratio. The [matrix fixtures](kernels/matrix/products.rs) supply the inputs, scalar reference and kernels.

### Compare Tensor Memory with XLA

Selecting the [tensor memory workload](kernels/tensor_memory.rs) enables `benchmark-tensor-memory` in both builds.
Both revisions must support producer warps, optional padding in `KernelContextExtension::tile_load` and the optional
pipeline depth in `KernelContextExtension::while_loop`. Other workloads can still compare earlier revisions. The
first command checks the build without a GPU. The second needs a GPU with tensor memory and Nsight Systems.

```sh
python3 "$tools/run.py" --workloads tensor_memory --check
python3 "$tools/run.py" --gpu 4 --workloads tensor_memory --profile
```

The workload compares a native Mosaic tensor-memory kernel (`tmem`) with ordinary array operations (`xla`) for a
`[128, 16] × [16, 32]` `BF16` product and the sum of two distinct products. The sum also tests three schedules of a
kernel that reads the next input pair while accumulating. The `default` schedule leaves the choice to the compiler,
which issues both products together. The other two request two buffers. They start two asynchronous copy groups
before allocating the accumulator. Each group copies one pair of operands directly into the layout the matrix
instructions read. The allocation barrier publishes the four inputs, so both products can share a single commit.
The `shared` schedule shares the work across warps and `specialized` assigns three producer warps. Every reloaded
executable must match an independent integer reference exactly in `F32` and preserve both input sets. Four warmups
precede 32 synchronized calls per variant, rotating which variant runs first.

Before timing, both builds check seven-product series in `F16` and `BF16` under a 16 KiB shared memory budget. The test
uses a two-by-three grid to exercise non-zero row and column offsets. It changes the inputs across repeated calls and
checks the default schedule, two buffers without producer warps and all three producer warp counts. The separate
[Pallas control](pallas/USAGE.md) uses the timed shapes and the same exact samples.

For tensor-memory profiles, the analyzer groups launches by the completion callbacks on the thread submitting the Mosaic
kernels. It checks the validation readbacks, input replacements and rotating kernel sequence. This separates the
measured calls from XLA autotuning, which can launch the same kernels on compiler threads. `device_median_ns` and
`device_p95_ns` measure the span from the first kernel start through the last kernel end of each call, including any gap
between kernels. Inspect the `kernels` list for launch shapes and resources.

### Check Tensor Memory on B200

Run these checks separately from the timed comparisons. Build the benchmark target once from the working tree in a
private directory. Keep `build` set for later commands that use the CUDA benchmark binary `$build/test-A`. Here A uses
the working source tree because the snapshot takes `run.ROOT` as its baseline. Set `first` and, for the gather, `second`
to the full UUIDs of the assigned GPUs. When running tests with `--exact`, check that one test passed. A stale name can
match zero tests and still return success.

```sh
build=$(mktemp -d)
PYTHONPATH="$tools" python3 -B - "$build" <<'PY'
import sys
from pathlib import Path
import run

build = Path(sys.argv[1])
run.snapshot(build, None, run.ROOT)
run.build(build, "A", False, run.workloads.features(["tensor_memory"]))
PY
export RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
```

The [shared memory test](kernels/tensor_memory.rs) transposes a 192 × 150 `F32` matrix. The two shared arrays require
exactly 225 KiB per block. The test checks the compiler's byte count and compares the reloaded executable's output with
the host transpose.

```sh
CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::tensor_memory::test_dynamic_shared_memory_on_cuda
```

The [accumulator test](kernels/tensor_memory.rs) adds a product to an initial matrix stored in tensor memory. The `I8`
products start at the limits of `I32` and must wrap on overflow. An `F16` product accumulates in `F16`, and all four
pairs of `F8E4M3FN` and `F8E5M2` matrices accumulate in both `F16` and `F32`. The 8-bit products read the left matrix
from shared memory or from tensor memory after a store or copy. Every result, including host interpretation, must match
the integer reference exactly.

```sh
CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::tensor_memory::test_tensor_memory_accumulation_type_on_cuda
```

The [loop test](kernels/tensor_memory.rs) keeps the left matrix and accumulator in tensor memory. Each iteration reads
two different tiles and doubles the accumulator between products. The test compares one and three pipeline stages with
the same host reference for runtime limits −1, 0, 1, 3, 7 and 8. The negative limit skips the loop. Seven iterations
reuse every slot. The last limit exceeds the bound and must still execute only seven iterations. Each reloaded
executable must preserve all five inputs.

```sh
CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::tensor_memory::test_tensor_memory_loop_on_cuda
```

The [attention products](kernels/tensor_memory.rs) compare 128 threads with 192 threads per block for a small value
gradient. Both use one and three pipeline stages. The test varies the runtime limit from zero to eight, including
repeated launches after all three slots have wrapped. It also checks 64-token tiles with 256 channels packed in 8 × 8
cells, using two stages for values and three for transposed keys. With 512 output channels, the packed sum assigns 256
channels to each of two blocks. A final product computes both groups in one block. Every output must match the integer
reference exactly and every input must remain unchanged.

```sh
CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::tensor_memory::test_tensor_memory_attention_on_cuda
```

Each `tensor_memory_attention` record gives the shape, thread count, stage count and 32 synchronized `host_ns` timings
for seven iterations after four warmups. Timings include dispatch and exclude compilation, reload and input transfer.
For the complete forward and backward passes on local and global layers, see the
[prompt tree attention benchmark](prompt_tree/USAGE.md).

On one GPU, the [two-block products](kernels/tensor_memory.rs) use `MXFP8` at K=64 and `NVFP4` at K=128. The first input
set doubles the left scale at row 128. The second varies both operands and scales, including signed `NVFP4` scales. Each
reloaded executable must preserve all inputs and match every `F32` result computed from the values before packing.

```sh
CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::tensor_memory::test_tensor_memory_block_scaled_on_cuda
```

Use the same build on one B200 for the compiler-managed [block-scaled products](kernels/tensor_memory.rs) and the
[grouped projection](kernels/grouped.rs). Leave command buffers disabled when checking which instructions ran.

```sh
for case in tensor_memory::test_tensor_memory_scaled_product_on_cuda \
            tensor_memory::test_tensor_memory_scaled_loop_on_cuda \
            grouped::test_grouped_projection_on_cuda; do
    CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture "kernels::$case" || exit 1
done
```

The product test compares prepacked `MXFP8` and `NVFP4` inputs across compiler-managed tensor memory, explicit tensor
memory and XLA. Check the `cudnn` field before attributing a time to cuDNN. The two backends receive the same logical
values in their respective physical layouts. The `samples_sha256` digests cover the physical bytes and can differ
between backends. The timed products use positive scales because cuDNN can ignore scale signs. Both Mosaic paths also
check signed `NVFP4` scales and a 512-channel split. The loop test changes both scale tiles every iteration and compares
one stage with three at runtime limits of zero, one, seven and eight. The semantic bound is seven.

The projection test uses 16 experts, each with 128 tokens, 128 input channels and 128 output channels. Both inputs
use four-over-six `NVFP4` block scales, with one global scale per activation row and one per expert for weights.
Mosaic launches 192 threads per block. Each forward block computes 32 output channels for all tokens of one expert.

The `inference` pass runs a standalone product on prepacked inputs. The test checks that the output matches the
model's forward pass bit for bit. Both packing passes return only the operands saved by `Nvfp4ExpertProjector` for
its backward pass, so lowering drops the unused product. The `packing` pass packs four activation rows per block
and assigns one block to each expert's weights. The `parallel_packing` pass first finds the maximum absolute weight
of each expert, then packs four weight rows per block with that maximum. Its timings include the reduction and the
selection of one outer scale per expert.

All training calls pack the inputs, compute the forward product and accumulate both `BF16` gradient products in `F32`.
The `training` pass decodes each tile in the gradient kernel that consumes it. The `batched` pass uses the pullback
of `MosaicNvfp4ExpertKernel`, which decodes rows in parallel before two XLA matrix products batched across experts.
The `parallel_batched` pass uses the same products with the parallel weight packer. The test checks packed bytes
and scales exactly. Relative L2 limits against independently reconstructed inputs are 0.001 for the output and
0.0001 for each gradient. Integers must match exactly.

Each `grouped` record contains 11 samples after three warmups for each measurement. The original and reloaded programs
take turns running first. Use `host_ns` for synchronized latency. For every pass, each `batch_ns` sample measures the
time to submit 16 independent calls on the same resident inputs and wait for all of them. Divide by `batch_size` for the
amortized time per call. The test checks every output of the final batch after timing. The compiler reports peak device
storage in `peak_bytes` and temporary storage in `temporary_bytes` for a single call.

To measure submission with XLA's default command buffer policy, run the projection test alone with empty `XLA_FLAGS`.
XLA may capture several launches in a single graph, reducing dispatch time without changing the precision or the
numerical checks. The `command_buffers` field records the requested policy (`default` or `disabled`). Check a trace
to confirm which calls used a graph.

```sh
XLA_FLAGS='' CUDA_VISIBLE_DEVICES="$first" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::grouped::test_grouped_projection_on_cuda
```

On two GPUs, the [gather test](kernels/gather.rs) stages a portable peer kernel through XLA and Mosaic. Compare its
rank-ordered gather and local product with the explicit all-gather followed by a tensor memory product or an XLA dot. A
separate exchange routes a remote input before the call and a remote result after it. That case has different outputs
and serves as a correctness check. Each case checks both logical device orders against the peer interpreter.

```sh
CUDA_VISIBLE_DEVICES="$first,$second" timeout 600 "$build/test-A" --ignored --exact --nocapture \
    kernels::gather::test_mosaic_gather_on_cuda
```

### Check Matrix Artifacts on Hopper and AMD

The [artifact checks](kernels/artifacts.rs) compile a `BF16` product with `F32` accumulation, serialize it and load it
in a fresh session on the same client. One loaded executable processes three distinct input pairs and then the first
pair again. Each call checks every result against an independent integer calculation and every input against its
original bytes. These are correctness checks. Run each hardware test in its own process with one visible device, graph
capture disabled and no other work using that GPU in the process.

For Hopper, reuse the [CUDA build](#check-tensor-memory-on-b200). The first test checks the interpreter and the two
WGMMA instructions emitted for a 64 × 64 tile with contraction depth 32. It runs without a GPU. The second requires
compute capability 9.0 and executes that tile on the device. The third exercises Triton on a supported CUDA GPU using
the selection comparison's 32-row tile.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
timeout 600 "$build/test-A" --exact kernels::artifacts::test_wgmma_product
CUDA_VISIBLE_DEVICES="$first" RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 \
    timeout 600 "$build/test-A" --ignored --exact kernels::artifacts::test_wgmma_product_on_cuda
CUDA_VISIBLE_DEVICES="$first" RYFT_PJRT_RUN_TRITON_KERNELS=1 \
    timeout 600 "$build/test-A" --ignored --exact kernels::artifacts::test_triton_product_on_cuda
```

For AMD, build the private target with the ROCm 10 PJRT plugin on a supported Linux host. Use a single HIP runtime for
the plugin and launcher. Set `device` to the assigned device ordinal. The test reads the architecture from PJRT and
requires a supported Triton target (`gfx90a` or `gfx942`). The ordinary CUDA benchmark build omits this test. Check that
the test runner reports one passing test for each command.

```sh
build=$(mktemp -d)
PYTHONPATH="$tools" python3 -B - "$build" <<'PY'
import sys
from pathlib import Path
import run

build = Path(sys.argv[1])
run.snapshot(build, None, run.ROOT)
run.build(build, "A", False, "benchmark-rocm")
PY
ROCR_VISIBLE_DEVICES="$device" XLA_FLAGS=--xla_gpu_enable_command_buffer= \
    timeout 600 "$build/test-A" --ignored --exact kernels::artifacts::test_triton_product_on_rocm
```

## Check Kernels Across Compilers

The [conformance check](kernels/conformance.rs) runs the same small kernels through Triton, cuTile and Mosaic. The cases
cover tiles, scratch storage, bounded loops, reductions, `argmax`, cache updates and batching. Each case has expected
outputs computed without a kernel. Run it after changing portable kernels or a lowering.

The host tests need no GPU. `test_cases` compares the interpreter with the expected outputs and `test_admission` lowers
every kernel with all three compilers for compute capability 12.1.

```sh
timeout 600 "$build/test-A" kernels::conformance
```

The device test compiles each kernel, reloads the serialized executable and calls it twice on the same inputs. Every
output byte must match. Use the [CUDA benchmark build](#check-tensor-memory-on-b200) and enable one adapter for each
process. For cuTile, also set `RYFT_CUTILE_TILEIRAS`. The log names every kernel that matched.

```sh
for adapter in TRITON CUTILE MOSAIC_GPU; do
    env -u RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS "RYFT_PJRT_RUN_${adapter}_KERNELS=1" CUDA_VISIBLE_DEVICES="$first" \
        XLA_FLAGS=--xla_gpu_enable_command_buffer= timeout 600 "$build/test-A" --ignored --exact --nocapture \
        kernels::conformance::test_conformance_on_cuda
done
```

## Check Command Buffer Replay

The [replay check](kernels/replay.rs) shows whether XLA replays command buffers around kernel calls while the cache,
page map, valid lengths, weights and buffer addresses change. Select the region with `RYFT_KERNEL_REPLAY` and enable
the matching adapter. The ordinary XLA region uses `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for its client. The test rejects
any `XLA_FLAGS` other than `--xla_gpu_enable_command_buffer=` for the control and the command types below for the replay.

| `RYFT_KERNEL_REPLAY` | Command types        | Region                                               | `observed`  |
|----------------------|----------------------|------------------------------------------------------|-------------|
| `xla`                | `FUSION`             | Ordinary append, attention and weighting             | `whole`     |
| `triton`, `cutile`   | `FUSION`             | Ordinary work around one uncaptured attention kernel | `segmented` |
| `mosaic`             | `FUSION,CUSTOM_CALL` | Native append and attention with ordinary weighting  | `whole`     |

Profile the test with NVIDIA Nsight Systems (`nsys`) and pass its log and trace to the
[analyzer](../../../ryft-cuda/tools/benchmarks/replay.py).

```sh
RYFT_KERNEL_REPLAY=mosaic RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 CUDA_VISIBLE_DEVICES="$first" \
    XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL --xla_gpu_graph_min_graph_size=1" \
    timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
    --cpuctxsw=none --export=sqlite -o replay "$build/test-A" --ignored --exact --nocapture --test-threads=1 \
    kernels::replay::test_replay_on_cuda > replay.log 2>&1
python3 crates/ryft-cuda/tools/benchmarks/replay.py replay.log --trace replay.sqlite > phases.csv
```

In `phases.csv`, `observed` should match the table for the `validation`, `warmup` and `measured` phases. A control run
reports `uncaptured`. In `order`, uppercase letters are graph nodes and lowercase letters are ordinary launches. X and R
stand for XLA and explicit kernels. Repeat without the profiler for completion times.

## Compare Explicit Kernels with Ordinary XLA

Use the [CUDA benchmark build](#check-tensor-memory-on-b200) and one GPU. The [selection test](kernels/selection.rs)
compares ordinary XLA with an explicit tiled kernel for a matrix product and for scaled attention scores. Enable Triton
as shown below. To include cuTile, also set `RYFT_PJRT_RUN_CUTILE_KERNELS=1` and `RYFT_CUTILE_TILEIRAS` as described
above.

```sh
results=$(mktemp -d)
CUDA_VISIBLE_DEVICES="$first" RYFT_PJRT_RUN_TRITON_KERNELS=1 XLA_FLAGS=--xla_gpu_enable_command_buffer= \
    RYFT_SELECTION_CACHE="$(mktemp -d)" \
    timeout 600 "$build/test-A" --ignored --exact --nocapture kernels::selection::test_selection_on_cuda \
    2>"$results/selection.log"
tr -d '\000' < "$results/selection.log" | sed -n 's/^selection //p' > "$results/selection.jsonl"
```

Each enabled adapter emits four JSON records. Each `workload` uses `BF16` matrices and square `F32` results of size 256
or 1024. The contraction depth defaults to 64. Set `RYFT_SELECTION_DEPTH` to 16, 32, 64 or 128 to choose a depth. An
integer seed and a fractional seed have exact host references. After eight warmups, 96 calls measure submission through
completion on resident inputs. Compare `median_ns` and `p95_ns` for both candidates and record the winner of each
search.

`prepare_ns` covers region construction and selection, including compilation, qualification and timed calls. `reload_ns`
covers repeating the search with a fresh session and the same private disk cache. Within these totals,
`backend_compile_ns` counts the two executable compilations and `persistent_lookup_ns` measures lookup and
deserialization on reload. The test checks reuse of the selection and executable artifacts, submits a held-out sample to
the deployed winner, then checks both executables on that sample in a separate search. These checks run outside the
reported durations.

## Measure Resident Kernel Resubmission

Set `RYFT_RESUBMISSION` to a workload name to compare fresh submission and binding on the **same reloaded winner**. For
[paged attention](#measure-the-paged-attention-boundary) this selects just one of `scores`, `fused` or `unrolled`. Use
the [CUDA benchmark build](#check-tensor-memory-on-b200), an idle GPU and a fresh cache for each process. The example
assumes `first` is the GPU UUID, `cpu` is a nearby CPU and `RYFT_CUTILE_TILEIRAS` points to the assembler.

```sh
results=$(mktemp -d)
for order in forward reverse; do
    CUDA_VISIBLE_DEVICES="$first" XLA_FLAGS=--xla_gpu_enable_command_buffer= \
        RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_PJRT_RUN_TRITON_KERNELS=0 RYFT_SELECTION_CACHE="$(mktemp -d)" \
        RYFT_RESUBMISSION=fused RYFT_BOUNDARY_ORDER="$order" \
        timeout 600 taskset -c "$cpu" "$build/test-A" --ignored --exact --nocapture \
        kernels::boundary::test_boundary_on_cuda 2>"$results/$order.log"
    tr -d '\000' < "$results/$order.log" | sed -n 's/^resubmission //p' > "$results/$order.jsonl"
done
```

Each process runs both paths at queue depths 1, 2 and 4. For bound calls at depths 1 and 2 it also tries polling for up
to 25 µs before blocking. Reverse order reverses the eight cases. The timer starts after 32 warmups and covers 512 calls
alternating between two independent snapshots. Check `winner` before pooling runs. Each case checks all snapshots,
including the held-out sample, against the host answers outside timing.

Divide `elapsed_ns` by 512 for elapsed time per result, including the final drain. Each `calls_ns` row records
submission, collection, output release and total time from submission start to release, in completion order. The last
column measures individual request latency. Collection may wait for another request. `binding_ns` records the one-time
cost for all three snapshots together and excludes upload. The same value appears in every row.

## Measure Single-Request Completion

To compare the same standalone cuTile program through PJRT and on a private CUDA stream, use the [CUDA benchmark
build](#check-tensor-memory-on-b200) and the variables from the [resubmission
experiment](#measure-resident-kernel-resubmission). The test fixes the bounded fused attention kernel, target and
schedule. Both paths use the same resident XLA inputs and return independent XLA arrays. This comparison does not run
candidate selection.

```sh
results=$(mktemp -d)
for i in 1 2 3 4 5 6; do
    order=forward
    if [ "$((i % 2))" = 0 ]; then order=reverse; fi
    CUDA_VISIBLE_DEVICES="$first" XLA_FLAGS=--xla_gpu_enable_command_buffer= \
        RYFT_PJRT_RUN_CUTILE_KERNELS=1 RYFT_BOUNDARY_ORDER="$order" \
        timeout 600 taskset -c "$cpu" "$build/test-A" --ignored --exact --nocapture \
        kernels::boundary::test_single_completion_on_cuda 2>"$results/$i.log" || exit 1
    tr -d '\000' < "$results/$i.log" | sed -n 's/^completion //p' > "$results/$i.jsonl"
done
```

Each process emits one row for `pjrt` and one for `direct`. Each path warms up 32 times, then times 512 calls
alternating between two snapshots. Each call ends before the next submission starts. The timed loop releases each
result, allowing the direct binding to reuse its allocation once PJRT releases the view. Keeping a result alive can
require another allocation. Outside timing, the test compares all three snapshots, including the held-out one, with the
host reference and requires byte equality between the two paths after direct binding shutdown.

Each `calls_ns` entry contains submission, waiting through publication, release and total latency in nanoseconds.
Compare `elapsed_ns / 512` within each process. Report the median paired reduction and the distribution of total latency
separately. `binding_ns` covers all three bindings, including loading the private modules and allocating initial outputs
for `direct`. Upload and compilation are outside both timers. Keep CPU affinity fixed within a comparison because it
also affects PJRT worker threads. For changes to XLA or CUDA runtime sources, build the entire private target from each
checkout separately. The ordinary A/B runner shares those sources. Alternate which binary runs first and keep
`RYFT_BOUNDARY_ORDER` the same within each pair.

## Measure the Paged Attention Boundary

Start with the [CUDA benchmark build](#check-tensor-memory-on-b200). The [Rust comparison](kernels/boundary.rs) uses the
same two-way search as the matrix controls. It compares ordinary XLA separately with a scores-only call, fused paged
attention and the same fused kernel with both visits unrolled. Each adapter uses its default schedule. Inspect
`compiler_reports` for requested and effective settings. The ordinary reference always runs first within a search.
Reversing the order reverses both adapters and explicit cases.

The caller reads two post-append snapshots. Queries are `BF16[2,32,128]`, and each `BF16[8,4,16,128]` pool stores a
head, physical page, token and feature in that order. A `U32[2,1,2]` page table and `U32[2,1]` lengths describe one
split per row. The output has the query type. Both slots have valid indices, including masked slots. Only the query
result escapes the call. Append, publication, transfer and readback stay outside the timed interval.

The first two seeds share a prefix and alternate lengths `[17,32]` and `[31,21]`. The third changes membership to
`[0,25]` and is reserved for qualification. Padding contains NaNs. A scalar host calculation accumulates in `F32`,
rounds unnormalized weights to `BF16` for the value dot, then rounds the normalized result to `BF16`. Validate every
caller against this reference with relative tolerance 1/128 and exact zeros on the inactive row. The unrolled schedule
can read both pages even for an inactive row. Use it only with addressable slots.

The optional [provider process](attention.py) needs JAX with GPU support and cuDNN. It measures both implementations of
`jax.nn.dot_product_attention` with the page gather and masking inside the compiled call. Export the Rust inputs and
answers once. Select an idle GPU and a fixed set of nearby CPUs for **both** processes. In Bash, with `first` set to the
GPU UUID, `cpu` to an available CPU number and `RYFT_CUTILE_TILEIRAS` set, run

```bash
set -eu

results=$(mktemp -d)

export CUDA_VISIBLE_DEVICES="$first" XLA_FLAGS=--xla_gpu_enable_command_buffer=
export RYFT_PJRT_RUN_TRITON_KERNELS=1 RYFT_PJRT_RUN_CUTILE_KERNELS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false OPENBLAS_NUM_THREADS=1
export RYFT_BOUNDARY_INPUTS="$results/inputs"

timeout 600 "$build/test-A" --ignored --exact kernels::boundary::test_export_boundary_samples

for trial in bs-0f jax-0f jax-1r bs-1r jax-2f bs-2f bs-3r jax-3r bs-4f jax-4f jax-5r bs-5r; do
    export RYFT_SELECTION_CACHE="$(mktemp -d "$results/cache-XXXXXX")"
    export CUDA_CACHE_PATH="$RYFT_SELECTION_CACHE/cuda"
    export RYFT_BOUNDARY_ORDER=forward
    if [[ $trial == *r ]]; then export RYFT_BOUNDARY_ORDER=reverse; fi
    if [[ $trial == bs-* ]]; then
        cmd=("$build/test-A" --ignored --exact --nocapture kernels::boundary::test_boundary_on_cuda)
    else
        cmd=(python3 "$tools/attention.py")
    fi
    taskset -c "$cpu" timeout 600 "${cmd[@]}" >"$results/$trial" 2>&1
done

python3 "$tools/analyze_boundary.py" "$results"
```

The [offline comparison](analyze_boundary.py) checks the process order within each log, sample digests, cache reports
and recorded quantiles. A provider with any failed comparison or unsupported call is ineligible. Each process
contributes one median and p95 per case. The ordinary control uses the median of the repeated ordinary measurements in
that process. The fastest eligible control is fixed across all six pairs. Gains are fractions of its latency saved in
each pair. The interval is the observed range of those six gains. `break_even_calls` charges the entire cold search
against the median paired time saved per call, rounded up. A null value means there was no positive saving. Compare this
estimate with the expected number of calls per prepared executable. Use `against_bounded_loop` to isolate unrolling from
the gain of fusing the caller.

Profile separately. For a fresh Rust process set `RYFT_BENCHMARK_HLO` to an empty absolute directory without spaces,
append ` --xla_dump_to=$RYFT_BENCHMARK_HLO` to `XLA_FLAGS` and use a new cache. Run the same Rust test under
`nsys profile -t cuda --sample=none --cpuctxsw=none`. Inspect the optimized entry computations, CUDA launches, memory
copies and host callbacks. The trace includes compilation, qualification and reload. Isolate the repeated calls before
interpreting device timings. PJRT temporary bytes exclude on-chip shared memory and registers.

## Worker Control

Use this standalone CUDA [control](workers.cu) to test whether a more complex worker assignment or longer copy window
merits an implementation in Ryft. It requires CUDA 13 and a GPU with compute capability 8.0 or newer. Choose one idle
device, set `first` to its full UUID and compile for that architecture. For example, on B200 run

```sh
results=$(mktemp -d)
nvcc -std=c++17 -O3 -arch=sm_100 -Xptxas=-v "$tools/workers.cu" -o "$results/workers"
for order in forward reverse reverse2 forward2; do
    CUDA_VISIBLE_DEVICES="$first" timeout 600 "$results/workers" "${order%2}" > "$results/workers-$order.csv" || break
done
python3 "$tools/workers.py" "$results"
```

Each task computes the sum and sum of squares of 128 channels over 0–255 rows. Both statistics must match the CPU
exactly after every call. Separate instrumented launches check unique visits and one terminal ticket per worker,
including empty work. With four workers per SM, the two case sizes are the worker count plus 13 and 16 times the worker
count plus 13. Each process rotates all eight policies for eight warmups and 40 timed rounds, alternating two sets of
values and segment boundaries. Resident timings include any ticket reset, launch and synchronization. Fresh timings also
include sorting when needed, upload and readback. Both start with prepared host inputs.

The [offline comparison](workers.py) prints per-process medians and nearest-rank p95s in nanoseconds. The
`tickets_improved` flag requires a median at least 1% below the fastest direct, cyclic, two-task chunk or sorted cyclic
assignment in all four processes. With one block per task, the `pair`, `eight` and `continuous` controls use two private
slots per channel and drain every two rows, every eight rows or only at the end. The `continuous_improved` flag requires
the same margin against both shorter windows and ordinary direct loads. These comparisons measure synchronized host
time. They do not count concurrent copy and arithmetic cycles.

For a physical overlap measurement, identify the actual copy and arithmetic instructions in each build. Require a
counter that observes both active on the same cycle in the same execution unit. Compare the pipelined kernel with a
serialized control doing the same work, record the counter definition and scope, and report joint and total cycles.
Separate byte counts, active-cycle totals, pending copies and intersections of stream timelines cannot establish that
joint count.

The corresponding [authored kernel](kernels/workers.rs) checks the cyclic and two-task assignments with masked tails.
Reuse the [benchmark build](#check-tensor-memory-on-b200) for a small host interpretation and a reloaded Triton
executable with the B200 control's 592 workers. The Triton test checks both full input sets and both outputs.

```sh
timeout 600 "$build/test-A" --exact kernels::workers::test_statistics
CUDA_VISIBLE_DEVICES="$first" RYFT_PJRT_RUN_TRITON_KERNELS=1 XLA_FLAGS=--xla_gpu_enable_command_buffer= \
    timeout 600 "$build/test-A" --ignored --exact --nocapture kernels::workers::test_statistics_on_triton
```

## Reading a Run

Each workload runs in twelve fresh processes, one pair at a time. Each order (A/B, B/A and A/A) runs once with the
fixture policies in forward order and once in reverse. For pages and transfers, compare elapsed time for the complete
trace. For matrix and tensor-memory products, compare the median synchronized host call.

- **A/B** is the median of four ratios. In each pair, divide the baseline time by the working time regardless of which
  ran first. For example, 12 ms for A and 10 ms for B give a ratio of 1.2. Values above one favor B.
- **A/A spread** is the largest slower-to-faster ratio across the two baseline pairs. It shows how much the time can
  vary with identical code. Inspect individual pairs and repeat a run before drawing conclusions from a small change.

Each tensor-memory ratio compares builds of the same variant. To compare `tmem` with `xla`, inspect their
`host_median_ns` values for the same product count and build in `report.json`.

### Inspect the Output

The runner prints a directory under `target/ryft-kernels-benchmarks` or the corresponding `CARGO_TARGET_DIR`. Keep
`run.json`, `run.sha256`, the numbered logs and any reduced SQLite traces together. The manifest records the device,
compiler, builds, source and fixture hashes, requested cases, order and raw file hashes. Each successful Rust case emits
a digest of its ordered inputs and independent reference outputs after validation. If a trial fails, start with
`failed.json` and the corresponding `.partial` or `.log` file. The manifest stays at `pending.json` until validation
succeeds. Incomplete runs cannot produce a comparison.

`report.json` contains the individual trials and the paired comparisons. Page records separate startup, host packing,
upload, dispatch, wait and publication from total step and trace times. Matrix records separate compilation and reload
from synchronized calls. Add `--profile` with Nsight Systems installed to collect a separate forward pair for GPU
timings and transfer activity. The analyzer checks the actual launches against the workload. Profiled host timings never
enter a ratio. The reduced traces retain the fields needed to recompute device costs.

### Replay a Saved Run

Replay requires only Python 3.11 or newer and this tools directory. Set `tools=crates/ryft-kernels/tools/benchmarks`
from the repository root and substitute the printed results directory for `RUN`. The analyzer reconstructs the report
from the raw evidence and checks the requested cases, hashes and trial order. When the tool sources have changed, replay
also requires the results to match the saved `report.json`. Use a new path for `--output`. If `cmp` exits successfully
without printing anything, the two reports agree byte for byte.

```sh
python3 "$tools/analyze.py" RUN --output replay.json
cmp RUN/report.json replay.json
```

Add new native fixtures and independent checks in [kernels](kernels). Register the test and expected cases in
[workloads.py](workloads.py). Keep offline decoding independent of Cargo and GPU libraries. Test both complete and
malformed logs before using the results for comparisons.

[tileiras]: ../../../ryft-cuda/README.md#installation-and-identity
