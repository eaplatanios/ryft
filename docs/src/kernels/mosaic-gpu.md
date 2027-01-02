# Mosaic GPU

**The Mosaic GPU path is experimental.** `ryft-mosaic` compiles to the input format of the Mosaic GPU compiler in JAX,
whose upstream interface remains experimental. Ryft pins the XLA and JAX revisions and checks the format version, so the
supported operations and their behavior can change when Ryft moves to newer revisions.

This chapter compiles the `square_samples` kernel from [The Kernel Language](kernel-language.md) with Mosaic GPU for
NVIDIA GPUs of compute capabilities 9.0 through 12.9, inspects what the compiler produces and shows which targets reject
a kernel that uses GPU instructions directly. It assumes The Kernel Language, and its GPU program selects the compiler
with the binding from [Using Kernels in Programs](using-kernels-in-programs.md#compiling-the-call).

Mosaic GPU splits the work between Ryft and the CUDA PJRT plugin:

| Phase       | What Happens                                           | What it Needs                         |
|-------------|--------------------------------------------------------|---------------------------------------|
| Admission   | Ryft checks the kernel against the target              | The `mosaic` feature on any host      |
| Lowering    | Ryft builds an MLIR module and serializes it           | The `mosaic` feature on any host      |
| Compilation | The plugin compiles the MLIR bytecode to device code   | The Linux CUDA 12 or CUDA 13 plugin   |
| Execution   | The plugin launches the kernel as an XLA custom call   | A supported NVIDIA GPU                |

Only the Linux CUDA PJRT plugin contains the Mosaic GPU runtime. The CPU archive, the Metal and MPS plugins and every
build on macOS can lower a kernel but cannot compile or run it. The Mosaic TPU dialect bindings in `ryft-xla-sys` give
Ryft no TPU compiler path. The first program below ran on an Apple silicon Mac. The second needs a GPU and ran on a
DGX Spark.

## Example

The first program lowers `square_samples` to MLIR bytecode for a Hopper GPU. It checks a Blackwell matrix instruction
against two targets, then compares [three ways to schedule](#choosing-a-loop-schedule) a loop of portable products. All
three checks run without a GPU.

```toml
{{#include ../../generated/mosaic-gpu-targets.toml}}
```

```rust
{{#include ../../examples/mosaic/targets.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/mosaic/targets.rs:product}}

{{#include ../../examples/mosaic/targets.rs:main}}
```

Look for `module verified: true` for the portable kernel on `9.0`. The last two lines compare the tensor memory
instruction on `10.0` and `12.1`. The rejection names `tcgen05` and the compute capabilities that support it.

```text
{{#include ../../examples/mosaic/targets_output.txt}}
```

## How Mosaic GPU Compilation Works

### Target Constraints

[`Target::new`](../api/ryft_mosaic/kernels/gpu/struct.Target.html#method.new) accepts an exact compute capability with a
major version from 9 through 12 and rejects everything older, as the first line shows for Ampere `8.0`. The target also
describes the available shared memory per block, which defaults to 48 KiB, and the PTX version if known. Each
instruction family checks its own requirements during admission.

For a device mesh, derive the target with `Target::try_from(&facts)` using `KernelExecutionFacts::from_target`. The
devices must agree on the compute capability. The smallest shared memory capacity limits the whole mesh. When planning a
launch, the compiler caps larger declarations at 227 KiB on `9.0` and `10.0` and at 99 KiB on `12.0` and `12.1`. A lower
scratch limit in the schedule still applies.

A [`Launch`][launch] specifies how many threads run in each block and how many blocks cooperate in each cluster. Leave
both dimensions to the compiler or pass an exact launch to `Options::with_launch`. For example, `Launch::new(128)?`
requests one block per cluster with 128 threads. Add `.with_blocks_per_cluster(2)?` to have two blocks cooperate on one
program. With 4, 6 or 8 blocks, each consecutive pair runs a separate program. Increasing the cluster size to six
triples the number of programs in a cluster while keeping the tile size per program unchanged. Schedules with fixed
participant counts still require their exact launch. Inspect `compiled.launch()` for the selected dimensions.

Two blocks can also run one program each. Append `.with_blocks_per_program(1)?` to a launch with two blocks per cluster.
The compiler then finds the tiles that both programs load in a loop with at least two pipeline stages. Each block loads
one half of such a tile from global memory and sends it to both blocks. Refer to
[`with_blocks_per_program`][blocks-per-program] for an example and the requirements.

### Lowering

[`Compiler::module`](../api/ryft_mosaic/kernels/gpu/struct.Compiler.html#method.module) admits the verified kernel and
builds the typed MLIR module that Mosaic consumes. `module.verify()` checks it with MLIR's own verifier. Add
`println!("{module}");` after that line and the program prints the whole module. In it, a `gpu.launch` starts 3 blocks
of 32 threads, one block per grid point of `square_samples`, and the module carries the attributes
`mosaic_gpu.arch_major = 9` and `mosaic_gpu.arch_minor = 0`.

`kernel.compile` repeats the admission, lowers the kernel again, verifies the module and serializes it to MLIR bytecode.
The resulting [`CompiledKernel`](../api/ryft_mosaic/kernels/gpu/struct.CompiledKernel.html) holds that bytecode, its
SHA-256 hash and the buffer ABI. `buffer_types` lists the input buffers and then the output buffers, here the `f32[5]`
samples and the `f32[5]` squares. `parameter_slots` maps each kernel parameter to its slot in the native array of buffer
pointers, so `samples` uses slot 0 and `squares` slot 1.

This is the last step that a host without a GPU can check. The Mosaic GPU
[`Compiler`](../api/ryft_mosaic/kernels/gpu/struct.Compiler.html) starts no external tool and checks no installed
version, so it never reports an unavailable compiler. Turning the bytecode into device code happens later, inside the
CUDA PJRT plugin.

### GPU Extensions and a Rejected Kernel

`product` is declared with `#[kernel(extension = GpuOperation)]`, which lets its body use
[`GpuOperation`](../api/ryft_mosaic/kernels/gpu/operations/enum.GpuOperation.html) instructions next to the portable
ones. [`tmem_matmul`](../api/ryft_mosaic/kernels/gpu/authoring/fn.tmem_matmul.html) multiplies two `BF16` matrices with
an `F32` accumulator in Blackwell tensor memory. Such a kernel is tied to Mosaic GPU, and the macro generates only its
definition, not a function you can call on host arrays.

The table shows example configurations for explicit matrix instructions.
[`GpuOperation::Wgmma`](../api/ryft_mosaic/kernels/gpu/operations/enum.GpuOperation.html#variant.Wgmma) also accepts
mixed FP8 inputs, integer products with an `I32` sum and selected products with an `F16` sum.

| Family           | Compute capability           | Threads per block | Inputs                              |
|------------------|------------------------------|-------------------|-------------------------------------|
| Warp MMA         | 9.x through 12.x             | Multiple of 32    | `F16` or `BF16`, `F32` accumulation |
| WGMMA            | 9.0                          | 128               | `F16` or `BF16`, `F32` accumulation |
| `NVFP4` Warp MMA | 12.0, 12.1                   | 32                | Packed `E2M1` with `E4M3` scales    |
| `tmem_matmul`    | 10.0, 10.1, 10.3, 10.7, 11.0 | 128 or 192        | `F16` or `BF16`, `F32` accumulation |

For the `[128, 16]` and `[16, 32]` matrices in `product`, the compiler infers 128 threads per block. Compute capability
`10.0` admits the kernel. The GB10 of the DGX Spark, compute capability `12.1`, is also a Blackwell GPU, but the pinned
compiler rejects `tcgen05` on that target. The rejection names the operation, the requirement and the location of the
`tmem_matmul` call in `src/main.rs`. Verification succeeds independently of the target.

To see what else would prevent the launch, inspect `Compiler.report(&kernel, &target, &options, &schedule).settings()`
in the target loop. For a larger product, the report might list both `blocker[compute_capability]` and
`blocker[shared_memory]` on a GB10. Reducing the tile size alone still leaves the missing instruction. If the compiler
finds no configuration that admits the kernel after relaxing constraints, `blocker[kernel]` gives the first error.

Keep the extension and run it on a device that supports `tcgen05`, or express the product with the portable `dot`,
which the host interpreter can run and Mosaic GPU lowers with scalar accumulation by default. The
[`ryft-mosaic` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md#staging-gpu-operations)
shows how to call an extension kernel from a traced program, where its definition is all you have.

### Keeping Products in Registers

To run a portable `left.dot::<f32>(right)` on the GB10, try `Options::default().with_mma(Mma::Warp)`. Use two `F16` or
two `BF16` inputs with a contraction divisible by 16 and an output width divisible by 8. Each warp computes 16 rows at a
time. A portable product with fewer rows repeats them internally and stores only the requested rows. Larger products and
the explicit `GpuOperation::WarpMma` require complete groups of 16 rows.

On `12.0` and `12.1`, try `#[pipeline(stages = 2)]` on a loop with products of 16 to 256 rows in groups of 16. With at
least two [pipeline stages](#prefetching-tiles-across-iterations), each computation warp can keep its products and sums
in registers while another warp copies later tiles. A projection can feed pointwise operations, a reduction along each
row or the left-hand side of the next product. Transposing the projection would move elements between threads and
prevent this schedule. Look for `mma.sync` under `product_pipeline` and check `thread_roles` to find the copy warp.

For example, the score gradients of prompt tree attention with two stages and 32 by 32 tiles need 102,760 bytes per
block with whole tiles. That exceeds 99 KiB. When ordinary lowering also exceeds the limit, the compiler can copy the
largest eligible tile in two halves along the contraction. The same kernel then fits in 86,512 bytes. Inspect
`schedule_fallback` for the skipped choices and `product_order` for the split. If no choice fits, reduce the tile size
or request fewer stages.

On Hopper `9.0`, use `Mma::Wgmma` for a positive multiple of 64 rows. With 64 or 128 rows and at least two stages, a
kernel whose only loop projects tiles and updates a running sum can keep the sum in registers. Start with 64 rows. One
warpgroup computes and one warp copies, for 160 threads. At 128 rows two warpgroups compute, bringing the block to 288
threads and lowering the register limit per thread from 255 to 168. Look for `wgmma` under `product_pipeline`. This
schedule has passed compilation checks and still needs device testing.

Check `product_registers` for the estimated register count. The compiler can select the schedule even when the estimate
exceeds the limit. To measure spills, set `MOSAIC_GPU_DUMP_TO` to an existing directory before running the program with
the CUDA plugin. Use a separate directory per kernel because the logs share a function name. Read the resulting `.ptxas`
file into a string and call [`Compiler.report_assembly(report, &log)?`][report-assembly]. On the returned report,
`require_applied("assembled_registers")?` checks that the assembler measured no spills.

### Comparing Native Products

To compare tile sizes and instruction families together, pass named definitions to
[`Compiler::native_regions`][native-regions] and give the resulting regions to
[`KernelTuner::prepare_contract`][tuning]. For example, try contraction depths 4 and 32 for a tiled `BF16` product of
shapes `[256, 128]` and `[128, 256]`. Name the definitions `k4` and `k32`. With default options, each gets three
candidates, one each for `Tmem`, `Warp` and `Wgmma`. Budget at least seven candidates, including the reference. A
rejected candidate still counts. On `10.0`, check the rejection for `k4 (Tmem)` to see the contraction limit and for
`k32 (Wgmma)` to see the target requirement.

The search opts into native rounding, so choose the tolerance against the reference accordingly. Pin a family with
`with_mma` to compare only tile sizes. Each candidate keeps the launch, stage count and scratch limit you supply. An
admission failure excludes just that candidate. A failure during lowering, compilation or execution ends the search.

### Selecting Tensor Memory for a Portable Product

On a GPU with tensor memory, keep the portable `left.dot::<f32>(right)` and pass
`Options::default().with_mma(Mma::Tmem)` to the compiler. Both matrices must use the same element type, either `F16` or
`BF16`. Use default precision and shapes `[128, K]` and `[K, N]`, with a positive multiple of 16 below 16,384 for `K`
and a power of two from 32 through 512 for `N`. Native accumulation can change floating-point rounding.

On compute capability `10.3`, tensor memory products have passed native compilation checks with the CUDA 13 plugin.
Execution on that device remains unverified.

Inspect `Compiler::report` for each product. For example, `tcgen05, left in tensor memory, 4 × 128 output channels`
means that the compiler packed the left matrix into tensor memory and computed all 512 channels in four parts. Reducing
the shared memory budget can require smaller parts. If even the smallest choice exceeds the budget, admission reports
the required and available sizes.

For a zero-initialized loop sum, the compiler can also split channels across blocks. The report then includes the number
of blocks per logical program. Each block repeats the loop for its own columns. The loop can rescale each row before
adding the next product. After the loop, the first block also writes any independent row statistics. A second consumer
of the sum or a predicate that reads it prevents this split.

To compare two single-block implementations, pin the launch with `options.with_launch(Launch::new(192)?)` and repeat
with 128 threads. With 192 threads, the first four warps handle the computation, one warp issues asynchronous copies and
one issues matrix instructions.

### Block-Scaled Products

Use `left.scaled_dot(right, left_scales, right_scales)` in a portable `#[kernel]` body. The macro pairs each
logical element tile with its scales and calls `ScaledDot::scaled_dot`. For a `[M, K]` by `[K, N]` product,
the scales have shapes `[M, L]` and `[R, N]`. Their block sizes are `K / L` and `K / R`. The interpreter multiplies
each element by its block scale in `BF16` and accumulates in `F32` by default.

For native rounding, import `tmem_scaled_matmul` and `GpuOperation` from `ryft::mosaic::kernels::gpu`, declare
`#[kernel(extension = GpuOperation)]` and select `Mma::Tmem`. Pass the same four inputs in the following layouts.
The right-hand side scales always have one row per output channel.

| Format  | Left elements | Right elements | Left scales   | Right scales  | Block scale type |
| ------- | ------------- | -------------- | ------------- | ------------- | ---------------- |
| `NVFP4` | `[M, K / 2]`  | `[N, K / 2]`   | `[M, K / 16]` | `[N, K / 16]` | `F8E4M3FN`       |
| `MXFP8` | `[M, K]`      | `[K, N]`       | `[M, K / 32]` | `[N, K / 32]` | `F8E8M0FNU`      |

For `NVFP4`, pack each pair of `F4E2M1FN` elements into one `U8`, earlier element in the low nibble. Mosaic preserves
the signs of the block scales. Each instruction consumes 64 elements along `K`. For `MXFP8`, each instruction consumes
32 `F8E4M3FN` elements. Use complete groups, up to 128 scales per row and a power of two from 32 through 512 for `N`.
Each block computes 128 rows. Use two blocks per cluster for 256 rows.

Pass [`Nvfp4GlobalScaling`][global-scaling] and [`Nvfp4ScaleSelection`][scale-selection] to `nvfp4_quantize` to choose
the outer scales and block targets while tracing. For example, use one outer scale per token and a shared scale for a
complete expert weight matrix.

```rust
{{#include ../../examples/mosaic/scaled_product.rs:kernel}}
```

`Six` targets a maximum magnitude of six in every block and skips reconstruction error calculations. `FourOverSix`
also tries four and selects it only when it gives a smaller sum of absolute reconstruction errors than six. Either
choice works with both kinds of outer scale.

To sum products across tiles with the same outer scales, multiply the completed sum once. Use `nvfp4_dequantize` or
`mxfp8_dequantize` to reconstruct a tile for a `BF16` product in the same kernel. For independent activation rows, try
several small tiles per expert.

When one tile holds all the weights of an expert, the compute warps can reduce its largest magnitude together. To pack
several weight tiles in parallel, compute the largest magnitude across the expert first. Pass this finite, non-negative
maximum as an `F32` window of shape `[1, 1]` to
`nvfp4_quantize_with_maximum(weights.load(), maximum.load(), Nvfp4ScaleSelection::Six)`. This uses `PerGroup` and
returns the same outer scale for each tile. Passing the unscaled maximum preserves rounding.

When the outer scales come from separate read-only parameters, write
`output.store(product * tokens.load() * expert.load())`. For a product with 128 rows, use complete `F32` windows of
shape `[128, 1]` and `[1, 1]`. If each intermediate result has only one consumer, the compiler can apply both factors
to each vector as it leaves tensor memory. Each multiplication rounds separately in the order written.

The compiler reserves both sets of scales and the accumulator within the 512 tensor memory columns. Splitting the output
splits the right-hand side scales with it. In a loop, the compiler can copy invariant scales once and prefetch changing
tiles alongside their elements. When both the packed `NVFP4` elements and their scales are invariant, the compiler can
fold the scale signs into the left input once before entering the loop.

If the outer factors vary across iterations, compute `sum += product * rows * columns` with `F32` factors of shapes
`[128, 1]` and `[1, N]` available before the product. Start with a zero `F32` sum of shape `[128, N]` and store the
complete result after the loop. When the sum fits in tensor memory alongside one output interval and both sets of
scales, the computation warps can update each interval directly. This lets a wide product reuse one encoding of its
left input across all output columns. Check the report for the native instruction, channel split and resident sum.

### Reusing Tensor Memory in a Loop

With `Mma::Tmem`, the compiler can keep a portable loop's unscaled sum and an invariant left-hand side input in tensor
memory. This also works when another product computes the weights for the sum, provided both products have room for
their live inputs and results. A predicate that reads the sum requires the compiler to publish it each iteration.

The `project` kernel in the first program multiplies a fixed `[128, 64]` matrix by the transpose of a `[32, 64]` tile,
rounds the result to `BF16` and multiplies it by another `[32, 64]` tile. It adds each contribution to an `F32` sum. The
compiler can start the next projection while the computation warps round the current rows. The row computation can also
subtract the mean of each row before rounding, or multiply the previous sum by one factor per row before adding the next
product.

The row computation can combine two independent products of the same shape and contraction size. For example, multiply
one result by the difference between the other result and a read-only column of row offsets. The compiler keeps one
fixed input in tensor memory and packs the other in shared memory once before the loops. A tile used transposed in a
projection can also supply the final product in its original orientation.

The block alternates between two sets of tensor memory columns for the projections. Each thread reduces its row in the
original order. A reduction across rows or a second reader of the old sum prevents pairing. Under automatic scheduling,
the compiler then considers ordinary placements, including splitting the output channels across blocks.

The same pipeline can stage rows for a single `F16` or `BF16` product. For example, load a tile and subtract a row
mean before multiplying it, or reduce the rows of a product directly. Several tables can select the inputs for a
single iteration. The compiler can also write complete, aligned tiles inside the loop when the destination has no
other users and the writes preserve iteration order.

You can reshape the final matrix before storing it. For example, a product with 128 rows and 32 columns can fill
a contiguous output tile of shape `[64, 64]`. The compiler keeps the product in tensor memory if consecutive rows
of the destination have no gaps. A tile covering only half of each destination row needs the ordinary store path.

A call to `tmem_matmul` in a bounded loop starts a fresh product each iteration. To control the allocations yourself,
use [`KernelDefinition::trace`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.trace) and stage the
[tensor memory operations](../api/ryft_mosaic/kernels/gpu/tmem/enum.TmemOperation.html) explicitly.

For example, suppose the left matrix stays fixed and each iteration adds a product to an initial sum. A `BF16` left
matrix of shape `[128, 64]` occupies 32 physical columns because each column holds two elements per row. An `F32`
accumulator of shape `[128, 32]` also occupies 32 columns. The compiler normally rounds each allocation up to a power
of two of at least 32 columns, so an accumulator of shape `[128, 96]` occupies 128 of the 512 available columns.

Compute capability `10.7` adds an exclusive allocation of 544 or 576 columns with 128 rows per block. Use it for a
single accumulator, slice the columns for individual products and release the whole allocation. It cannot share tensor
memory with other live allocations or compiler-managed products.

Allocate the left input with `AllocateInput` and the accumulator with `Allocate`. Initialize each with `Store` and pass
both references to [`while_loop`][while-loop]. In the body, pass the left reference, a `BF16` array of shape `[64, 32]`
and the accumulator reference to `Mma` with `accumulate: Accumulation::Constant(true)` and `left_in_tmem: true`. Commit
and wait for the product, then return both references unchanged. After the loop, load the accumulator, write it to the
output and release both allocations. A false initial predicate leaves the initial sum intact.

If the loop starts at zero and has a known positive trip count, you can omit the initial accumulator store. Use
`Accumulation::Runtime` and pass the scalar Boolean `step > 0` immediately after the destination. The first product
replaces the accumulator, and the others add to it. When the product is the only user of that comparison, the compiler
can pipeline eligible dense products just as it can if you issue the first product before the loop. Other predicates can
restart the sum in the middle of the loop and require ordered issue.

`MmaSparse`, `MmaBlockScaled` and `MmaNvfp4` have the same `left_in_tmem` field to read the left input of a sparse or
block-scaled product from this kind of allocation. `MmaNvfp4` then ignores the signs of the left block scales, so apply
them to the packed elements before you store the input.

A kernel that computes several tiles can alternate between two accumulators. Commit the first product of the next tile
into one accumulator, then load the finished tile from the other one and write it to the output before you wait. Array
operations, complete writes, tile stores and loads of initialized columns outside the pending write can run between the
commit and the wait. For example, a product can write columns `0..64` while a load reads columns `64..128` of the same
accumulator. Wait before reading any column the product writes or releasing the allocation.

### Prefetching Tiles Across Iterations

Suppose the right-hand side input contains seven `BF16` tiles of shape `[64, 32]`, stacked along the first axis. Load
tile `[index, 0]` from this read-only input in the loop above. Start `index` at zero, advance it by one and stop at a
runtime limit with an iteration bound of seven. Pass `NonZeroUsize::new(3).unwrap()` to
`KernelSchedule::with_pipeline_stages` to request three stages. The three shared tiles occupy 12 KiB.

The compiler issues copies for the first two tiles before entering the loop. In each iteration, the block issues a copy
two iterations ahead, waits for the current tile and computes the product. All readers finish before the next copy can
reuse that slot. Each copy checks the actual trip count before computing its source address. A limit of one reads just
the first tile, and a limit of zero reads none.

Inspect `Compiler::report` to see which loads use `cp.async` or `cp.async.bulk`. For large contiguous tiles the compiler
can reserve a completion barrier per stage and issue each copy from one thread. If a tile depends on the accumulator,
the compiler reports the source location and loads it in its original iteration.

To override the default, use [`#[pipeline(stages = 3)]`](kernel-language.md#prefetching-tiles-in-a-bounded-loop)
or pass `Some(3)` after the bound in [`while_loop`][while-loop]. A request for multiple stages on the loop requires
every tile load to run ahead. The compiler rejects a dependent load at its source location. One stage disables
lookahead for that loop.

The report gives each loop's effective depth, local shared bytes before alignment and live tensor memory columns.
Sequential loops can reuse storage after all copies and products complete. A nested loop needs its own slots while its
parent's tiles are still live. If two loops reuse a packed matrix input, each loop reports the bytes it uses. The
block reserves the buffer once. Use `CompiledKernel::shared_memory_bytes` to check the block budget.

Use `shared_scope[scope]` to see the address range occupied by buffers with the same lifetime. Check `shared_bytes` for
the peak per block. Adding individual buffer sizes counts reused space twice and misses alignment gaps.

An explicit tensor memory product can also overlap copies with computation. Enable `Options::with_tma(true)` and use
`for_loop` over a constant range to add one product to the accumulator per iteration. The rest of the body can contain
only index arithmetic. The compiler copies later tiles while earlier products run and replaces the wait in each
iteration with one wait after the loop.

With no stage hint, `LoopSchedule::Auto` tries up to three stages. It considers up to six for longer contractions if
each slot gets at least two turns. Two `F16` tiles of shape `[128, 128]` take 64 KiB per stage. Halving the contraction
depth halves this storage and can allow twice as many stages. If two stages cannot fit, products run in order. Request
one stage to disable overlap. Selecting just the dynamic grid leaves the stage count automatic. With `Ordinary` or other
explicit schedules, request at least two stages to enable overlap. Check `product_loop[region,instruction]` in the
report for the applied depth or the reason a requested overlap could not apply.

On a persistent or dynamic grid, a block can start computing the next tile while a second warpgroup stores the previous
one. This requires disjoint output windows and space for both accumulators in tensor memory. For example, two results of
192 columns each occupy all 512 physical columns after rounding. Look for 256 threads per block and the second warpgroup
in `product_store[region,instruction]`. Pin 128 threads to compare with an immediate store.

One or two blocks can overlap more of this work if you pin `Launch::new(192)?`, with `with_blocks_per_cluster(2)?` for
two blocks. One warp per block then issues the copies, one warp of the first block issues the products, and the first
four warps of each block store the results. Each group runs through the tiles on its own. If the kernel does not
qualify, a pin of two blocks fails with the reason. A pin of one block still compiles, runs the programs one after the
other and gives the reason under `schedule_fallback`. Without a launch or worker constraint, `Auto` or a schedule that
only selects a dynamic grid replaces a second warpgroup that stores results with such a stream for at least 256 programs
on compute capability 10.0. The stream must keep the number of stages and the asynchronous store. With `Auto`, pinning
the launch of the stream makes the same choice. Pinning 256 threads per block keeps the second warpgroup.

The products of a stream must all run in overlapping loops that copy tiles of the same shapes from the same parameters.
They must add to a single `F32` accumulator with up to 256 columns, and one load after each loop must write the whole
result to an output tile. Look for `product_stream` in the report. These streams have only run on compute capability
10.0.

For output tiles already in shared memory, a single block can issue a bulk transfer to global memory. The compiler
uses this path for a complete, contiguous tile of at least 32 KiB when the store is the only use of a write-only
parameter. The block waits for completion before reusing the tile. Products that write directly from tensor memory
keep their direct stores.

### Batching Products Without Enumerating the Grid

The [batched product example][batched-example] compiles six shapes from attention and its pullback. Run it from the
Ryft checkout with or without a GPU. Each line gives the batch size, the two matrix shapes and the shared memory per
block for compute capability `10.0`.

```sh
cargo run -p ryft --no-default-features --features mosaic \
  --example kernels_mosaic_batched
```

In the first case, 4,096 batches each multiply a `[256, 256]` matrix by a `[256, 1024]` matrix. Stack the batches along
the first axis of each operand. Each program owns 128 rows and 128 columns of the output. For grid point `[row, col]`,
the left window starts at row `128 * row`. The right window starts at row `256 * (row / 2)` and column `128 * col`.
Integer division lets two consecutive row blocks share one right matrix. Both windows remain two-dimensional.

`verify_with_limit(0)` requires a proof of the window bounds without visiting individual grid points. The loop reads
64 contracting elements per step. Its first product initializes the `F32` accumulator and the next three add to it.
The example requires an applied `product_loop` setting before compiling with three stages and 192 threads per block.

### Choosing a Loop Schedule

The final part of the first program schedules `project` three ways on the same target. Start with
`Options::default().with_mma(Mma::Tmem)` to allow native accumulation. The default [`LoopSchedule::Auto`][loop-schedule]
selects a compatible implementation without timing the kernel. Here, `report.require_applied("product_pipeline")?`
checks that it paired the projections with the updates. The report gives `single_block` for `loop_schedule`, 192 for
`threads_per_block` and 1 for `blocks_per_cluster`.

The compiler infers two stages for this pipeline. Try `schedule.with_pipeline_stages(std::num::NonZeroUsize::MIN)` to
request one stage instead. This rules out the single-block pipeline. Inspect `report.settings()` before the call to
`require_applied` to see the reason. A [loop's own stage count](#prefetching-tiles-across-iterations) takes precedence
over this kernel default.

Use [`Options::with_loop_schedule`][with-loop-schedule] with `LoopSchedule::Products(ProductSchedule::SingleBlock)` to
require the pipeline and leave the dimensions to the compiler. The last call instead pins the compiled dimensions with
`options.with_launch(compiled.launch())` and leaves the schedule automatic. A launch pin constrains every choice. An
incompatible required schedule fails admission.

For a loop with two projections, two running sums and a tile reduction, the compiler tries two other
[`ProductSchedule`][product-schedule] choices first. `SplitProducts` divides each product between cooperating blocks and
requires both sums to start at zero. `WholeProducts` assigns complete products to different blocks. If a candidate
exceeds the device limit or the schedule's tighter scratch budget, automatic selection can try another. Pass
`LoopSchedule::Ordinary` to skip all three specializations while retaining local matrix instructions and copy pipelines.

For individual choices, build a [`Schedule`][schedule] from the verified kernel. [`LoopWork::new`][loop-work] indexes
its loops, loads and products. Start from `Schedule::ordinary` and add choices such as the depth of one copy pipeline,
the warps that compute a row or an L2 prefetch. A schedule records instruction positions and a digest of the kernel,
so the compiler rejects it for any other definition. `KernelDefinition::scheduled` verifies a definition and calls
the function that builds its schedule in one step. The [scheduling module][scheduling] lists every choice, and the
[schedule example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/mosaic_schedule.rs) stages
two loads of one loop.

### Scheduling Attention and Its Pullback

The [guided attention example][guided-example] computes causal attention with 32 query heads sharing eight key and
value heads. Run it from the checkout to compare a handwritten pullback with one derived from the tile operations.
Each version prints the output and three gradients for two tokens in the host interpreter, then compiles for 2,048,
8,192 and 32,768 tokens on compute capability `10.0`. The launches and shared memory sizes describe those larger
programs. Checking their numerical results requires a separate device run.

```sh
cargo run -p ryft --features mosaic --example kernels_guided_attention
```

Follow the two functions in [the example's schedule][attention-schedule].

- `forward_schedule` uses `Schedule::single_block` with three stages. Calling `publish_prefix` with 96 lets the value
  product start while the block packs the last 32 weights. The store warp releases each output panel as soon as the
  transfer has read it. Check `independent_progress` in the compiler report to see whether the warps can advance
  independently.
- `backward_schedule` uses `Schedule::split_products` with two stages. A pair of blocks owns 256 keys. `MatrixOrder`
  starts the next score projection after the value gradient product and the next probability gradient projection
  after the key gradient product. The query gradient waits for both halves of the score derivative. Build the
  schedule against each verified pullback so its instruction positions match.

On `10.0`, a warp can test once per iteration whether every column of its rows passes the causal mask. In the forward
schedule this lets the warp publish both parts of the weights before adding reassociated row sums. At the diagonal,
where the bounds cannot rule out masked entries, the warp still applies the mask and computes the sums before
publication. Keep both interior and boundary tiles in numerical checks.

Use `Options::with_warp_layout` to assign physical warps to the work that each schedule requires. To change which
programs are neighbors, use `with_grid_order`. For example, `[0, 2, 1]` advances axis zero first and axis one last.
This order gives no guarantee about which program finishes first. `with_native_grid` sets the physical block counts
along X, Y and Z. Include cluster padding in the total and fit each cluster along X.

### Choosing the Arithmetic for Attention

Keep the schedule fixed while checking the effect of rounding. `Options::with_exponential` selects a policy for
default-accuracy `F32` exponentials. The compiler uses [`Exponential::Default`][exponential] unless you opt in. The
example starts with `Approximate`, which multiplies by `log₂(e)` and uses the hardware `ex2.approx.ftz.f32` instruction.
It flushes subnormal inputs and outputs to signed zero. The interpreter keeps the original exponentials.

Append one of these choices to the command above. The example checks the report before compilation. To inspect all
the settings, print `report.settings()` in [the example][guided-example].

- `-- --fused` selects `FusedDifferences` for both passes. For paired rows of `exp(x - y)`, the compiler scales `y`
  first and fuses the scaling of `x` with the subtraction. Check `fused_differences`. Both scaled operands must stay
  finite, and even equal operands can give a non-zero exponent.
- `-- --fused --base-two` selects `BaseTwoDifferences` for the pullback. Supply the saved log normalizer in base two
  to the device kernel. Check `base_two_shift` to confirm that the compiler skipped the round trip through natural
  units for the masked projection.
- `-- --mixed` uses [`CubicExp2`][cubic] for eight pairs of columns per 128 in the forward pass. Check `mixed_exp2`
  and `fused_log_add`. Keep unmasked base-two differences within `[-126, 126]` with room for rounding and the row
  sums positive and normal. The constructor checks the polynomial's endpoints and monotonicity. Test its error
  across your input range, including its effect on the saved output and gradients.

For a single-block pipeline, `Options::with_row_reduction` chooses the order of `F32` row sums and maxima separately.
The default folds columns in order. `RowReduction::Four` needs complete rows. The forward example uses eight partial
accumulators, which can start reducing a prefix before the rest arrives. Check `reassociated_rows` in the report.

## Running on a GPU

The second program compiles `square_samples` for the first CUDA device and runs it. It needs Linux, a supported NVIDIA
GPU and the CUDA 13 PJRT plugin, which `mosaic,cuda-13` selects. Use `mosaic,cuda-12` for the CUDA 12 plugin. Compute
capability `10.1` requires CUDA 12.9. Compute capabilities `10.7` and `11.0` require CUDA 13.4. For this guide the
program ran on a DGX Spark with one NVIDIA GB10 (compute capability 12.1), the CUDA 13 PJRT plugin and the CUDA 13.4
runtime libraries, and printed `squares: [4.0, 1.0, 9.0, 16.0, 25.0]`.

```toml
{{#include ../../generated/mosaic-gpu-run.toml}}
```

```rust
{{#include ../../examples/mosaic/run.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/mosaic/run.rs:main}}
```

[`MosaicGpuCustomCallAdapter`](../api/ryft_mosaic/xla/struct.MosaicGpuCustomCallAdapter.html) embeds the bytecode in a
`mosaic_gpu_v2` custom call. The CUDA PJRT plugin registers the handler for that call, so the session needs no
additional launcher and the program contains no `unsafe` code. Ryft's XLA integration checks the device, the kernel
identity and the native buffer layout. The plugin then compiles the bytecode to device code and launches it. In the run
on the DGX Spark, the result of the program that XLA executed was a `mosaic_gpu_v2` custom call, so the squares that the
assertion compares with the interpreter came from the GPU.

For kernels that need more than 48 KiB per block, check the PJRT device attribute `shared_memory_per_block_optin` and
pass the available bytes to `Target::with_maximum_shared_memory_bytes`. XLA checks that every selected device reports at
least that much memory. Devices without a reported capacity retain the 48 KiB limit. The launch requests only the
storage required by the kernel, including alignment gaps and barriers.

### Sharing Inputs Within a Process

For a [peer protocol][peer-example] on more than two devices with multicast memory,
`MosaicGpuCustomCallAdapter::bind_multimem_peers` can avoid exchanging addresses on every call. If the only shared
buffers outside collective memory are inputs totaling at most 32 MiB per device, XLA places them in collective memory
too. Budget an extra copy for each such input that the whole program receives.

If you implement a native adapter, the unsafe constructor [`PeerKernelBinding::new`][peer-binding] takes two lists after
the counter count. Supply the indices of the ordinary call inputs that need collective memory, then the indices of the
collective outputs. Each list must be strictly increasing. Pass `&[]` for the first list if only outputs need collective
memory. The index just past the last ordinary output selects the counters and their aliased input.

### Exchanging Data Across Processes

When processes share a machine with direct GPU memory access over NVLink, `MosaicGpuCustomCallAdapter::bind_peers` and
`bind_multimem_peers` can bind a peer protocol across processes. A remote device can access only outputs. XLA allocates
the outputs and synchronization counters in collective memory, so even `bind_peers` needs multicast memory in this case.
To share an input, publish it to an output first. When the devices lack direct access, use
`KernelStagingContext::stage_peer_protocol` to exchange data through XLA collectives.

## Further Examples

- The [`ryft-mosaic` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md) explains how
  the compiler schedules work across threads, synchronizes asynchronous copies and accounts for shared memory.
- The [native contract](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#mosaic-gpu-contract)
  of `ryft-xla-sys` records the format versions and the plugin requirements of the Mosaic GPU runtime.
- [CUDA](cuda.md) and [Triton](triton.md) compile the same kernel with the other two GPU compilers.

[attention-schedule]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/guided_attention/schedule.rs
[batched-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/mosaic_batched.rs
[blocks-per-program]: ../api/ryft_mosaic/kernels/gpu/struct.Launch.html#method.with_blocks_per_program
[cubic]: ../api/ryft_mosaic/kernels/gpu/struct.CubicExp2.html
[exponential]: ../api/ryft_mosaic/kernels/gpu/enum.Exponential.html
[global-scaling]: ../api/ryft_core/operations/quantization/enum.Nvfp4GlobalScaling.html
[guided-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/guided_attention/main.rs
[launch]: ../api/ryft_mosaic/kernels/gpu/struct.Launch.html
[loop-schedule]: ../api/ryft_mosaic/kernels/gpu/scheduling/enum.LoopSchedule.html
[loop-work]: ../api/ryft_mosaic/kernels/gpu/scheduling/struct.LoopWork.html#method.new
[native-regions]: ../api/ryft_mosaic/kernels/gpu/struct.Compiler.html#method.native_regions
[peer-binding]: ../api/ryft_xla/kernels/staging/struct.PeerKernelBinding.html#method.new
[peer-example]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md#exchanging-data-between-devices
[product-schedule]: ../api/ryft_mosaic/kernels/gpu/scheduling/enum.ProductSchedule.html
[report-assembly]: ../api/ryft_mosaic/kernels/gpu/struct.Compiler.html#method.report_assembly
[scale-selection]: ../api/ryft_core/operations/quantization/enum.Nvfp4ScaleSelection.html
[schedule]: ../api/ryft_mosaic/kernels/gpu/scheduling/struct.Schedule.html
[scheduling]: ../api/ryft_mosaic/kernels/gpu/scheduling/index.html
[tuning]: tuning-and-ahead-of-time-bundles.md#filtering-and-measuring-the-candidates
[while-loop]: ../api/ryft_kernels/authoring/trait.KernelContextExtension.html#method.while_loop
[with-loop-schedule]: ../api/ryft_mosaic/kernels/gpu/struct.Options.html#method.with_loop_schedule
