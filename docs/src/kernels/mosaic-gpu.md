# Mosaic GPU

**The Mosaic GPU path is experimental.** `ryft-mosaic` compiles to the input format of the Mosaic GPU compiler in JAX,
whose upstream interface remains experimental. Ryft pins the XLA and JAX revisions and checks the format version, so the
supported operations and their behavior can change when Ryft moves to newer revisions.

This chapter compiles the `square_samples` kernel from [The Kernel Language](kernel-language.md) for NVIDIA Hopper and
Blackwell GPUs with Mosaic GPU, inspects what the compiler produces and shows which targets reject a kernel that uses
GPU instructions directly. It assumes The Kernel Language, and its GPU program selects the compiler with the binding
from [Using Kernels in Programs](using-kernels-in-programs.md#compiling-the-call).

Mosaic GPU splits the work between Ryft and the CUDA PJRT plugin:

| Phase       | What happens                                           | What it needs                         |
|-------------|--------------------------------------------------------|---------------------------------------|
| Admission   | Ryft checks the kernel against the target              | The `mosaic` feature on any host      |
| Lowering    | Ryft builds an MLIR module and serializes it           | The `mosaic` feature on any host      |
| Compilation | The plugin compiles the MLIR bytecode to device code   | The Linux CUDA 12 or CUDA 13 plugin   |
| Execution   | The plugin launches the kernel as an XLA custom call   | A Hopper or Blackwell GPU             |

Only the Linux CUDA PJRT plugin contains the Mosaic GPU runtime. The CPU archive, the Metal and MPS plugins and every
build on macOS can lower a kernel but cannot compile or run it. The Mosaic TPU dialect bindings in `ryft-xla-sys` give
Ryft no TPU compiler path. The first program below ran on an Apple silicon Mac. The second needs a GPU and ran on a
DGX Spark.

## Example

The first program lowers `square_samples` to MLIR bytecode for a Hopper GPU. It then checks a matrix product that uses a
Blackwell instruction against two targets. Neither step needs a GPU or produces device code.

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
major version from 9 (Hopper) through 12 (Blackwell) and rejects everything older, as the first line shows for the
Ampere `8.0`. A target also fixes how every logical program launches: 32 threads per block, one block per cluster and at
most 48 KiB of shared memory, unless you change them with `with_threads_per_block`, `with_blocks_per_cluster` and
`with_maximum_shared_memory_bytes`. Accepting a target does not mean that every instruction is available on it. Each
instruction family checks its own requirements during admission.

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

Each family of native instructions has its own requirements:

| Family           | Compute capability     | Threads per block | Inputs                              |
|------------------|------------------------|-------------------|-------------------------------------|
| WGMMA            | `9.0`                  | 128               | `F16` or `BF16`, `F32` accumulation |
| `NVFP4` Warp MMA | `12.0`, `12.1`         | 32                | Packed `E2M1` with `E4M3` scales    |
| Tensor Memory    | `10.0`, `10.1`, `11.0` | 128 or 192        | `F16` or `BF16`, `F32` accumulation |

The program checks admission of `product` for `[128, 16]` and `[16, 32]` matrices on two Blackwell targets with 128
threads per block. Compute capability `10.0` admits it. `12.1`, the GB10 of the DGX Spark, is also a Blackwell GPU, but
the pinned compiler supports the `tcgen05` tensor memory instructions only on `10.0`, `10.1` and `11.0`, so admission
fails. The error names the operation, the requirement and the location of the `tmem_matmul` call in `src/main.rs`.
Verification does not depend on the target and succeeded. Only admission for `12.1` failed.

The remedy depends on what you need. Keep the extension and run it on a `10.0`, `10.1` or `11.0` device, or express the
product with the portable `dot`, which the host interpreter can run and Mosaic GPU lowers with scalar accumulation by
default. The [`ryft-mosaic`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md#staging-gpu-operations) shows how to
call an extension kernel from a traced program, where its definition is all you have.

### Selecting Tensor Memory for a Portable Product

On a compatible Blackwell GPU, keep the portable `left.dot::<f32>(right)` and pass
`Options::default().with_mma(Mma::Tmem)` to the compiler. Both matrices must use the same element type, either `F16` or
`BF16`. Use default precision and shapes `[128, K]` and `[K, N]`, with a positive multiple of 16 below 16,384 for `K`
and a power of two from 32 through 512 for `N`. Native accumulation can change floating-point rounding.

Inspect `Compiler::report` for each product. For example, `tcgen05, left in tensor memory, 4 × 128 output channels`
means that the compiler packed the left matrix into tensor memory and computed all 512 channels in four parts. Reducing
the shared memory budget can require smaller parts. If even the smallest choice exceeds the budget, admission reports
the required and available sizes.

For a zero-initialized loop sum, the compiler can also split channels across blocks. The report then includes the number
of blocks per logical program. Each block repeats the loop for its own columns. The loop can rescale each row before
adding the next product. After the loop, the first block also writes any independent row statistics. A second consumer
of the sum or a predicate that reads it prevents this split.

For a single block, try `target.with_threads_per_block(192)?` to dedicate one warp to asynchronous copies and one to
matrix instructions. The first four warps handle the other computation. Compare this schedule with 128 threads on your
own workload. Two-block clusters require 128 threads per block.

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

```rust,ignore
let (left, left_scales, tokens) = nvfp4_quantize(
    input.load(),
    Nvfp4GlobalScaling::PerSlice,
    Nvfp4ScaleSelection::FourOverSix,
);
let (right, right_scales, expert) = nvfp4_quantize(
    weights.load(),
    Nvfp4GlobalScaling::PerGroup,
    Nvfp4ScaleSelection::Six,
);
let product = tmem_scaled_matmul(left, right, left_scales, right_scales);
output.store(product * tokens * expert);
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

To overlap two dependent products, use 192 threads per block and request at least two pipeline stages. For example,
multiply a fixed matrix by a tile, subtract the mean of each row, convert to `BF16` and multiply by another tile. Add
the second product to a running sum. Each row can also multiply its previous sum by a scalar before the addition. Both
tiles must have a layout that the matrix instructions can read directly from shared memory.

The row computation can combine two independent products of the same shape and contraction size. For example, multiply
one result by the difference between the other result and a read-only column of row offsets. The compiler keeps one
fixed input in tensor memory and packs the other in shared memory once before the loops. A tile used transposed in a
projection can also supply the final product in its original orientation.

Call `report.require_applied("product_pipeline")?` on the result of `Compiler::report` to check the schedule. The block
alternates between two sets of tensor memory columns for the projections. This lets the next iteration start while the
computation warps finish the current rows. Each thread reduces its row in the original order. A reduction across rows or
a second reader of the old sum prevents pairing. The compiler then considers the usual placements, including splitting
the output channels across blocks.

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
accumulator of shape `[128, 32]` also occupies 32 columns. The compiler rounds each allocation up to a power of two of
at least 32 columns, so an accumulator of shape `[128, 96]` occupies 128 of the 512 available columns.

Allocate the left input with `AllocateInput` and the accumulator with `Allocate`. Initialize each with `Store` and pass
both references to [`while_loop`][while-loop]. In the body, pass the left reference, a `BF16` array of shape `[64, 32]`
and the accumulator reference to `Mma` with `accumulate` and `left_in_tmem` set to `true`. Commit and wait for the
product, then return both references unchanged. After the loop, load the accumulator, write it to the output and release
both allocations. A false initial predicate leaves the initial sum intact.

`MmaSparse`, `MmaBlockScaled` and `MmaNvfp4` have the same `left_in_tmem` field to read the left input of a sparse or
block-scaled product from this kind of allocation. `MmaNvfp4` then ignores the signs of the left block scales, so apply
them to the packed elements before you store the input.

A kernel that computes several tiles can alternate between two accumulators. Commit the first product of the next tile
into one accumulator, then load the finished tile from the other one and write it to the output before you wait. Array
operations, complete writes, tile stores and loads of any allocation that the pending product does not write can run
between the commit and the wait. Wait before any other work that needs a block barrier. Kernel verification rejects a
load of the accumulator that the pending product writes.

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

A loop that adds one explicit tensor memory product to an accumulator in each iteration can also overlap its copies
with its products. Write it with `for_loop` over a constant range, enable `Options::with_tma` and request at least two
stages. The rest of the body can contain only index arithmetic. The compiler copies the tiles of later iterations while
earlier products run and replaces the wait of each iteration with one wait after the loop. Each stage holds both tiles,
so two `F16` tiles of shape `[128, 128]` take 64 KiB per stage. The report has one `product_loop[region,instruction]`
entry per such loop, which gives the stages or the reason why the loop runs in order.

For output tiles already in shared memory, a single block can issue a bulk transfer to global memory. The compiler
uses this path for a complete, contiguous tile of at least 32 KiB when the store is the only use of a write-only
parameter. The block waits for completion before reusing the tile. Products that write directly from tensor memory
keep their direct stores.

### Choosing a Loop Schedule

The compiler chooses how the threads of a block share the work of a loop. To require one family, pass a
[`LoopSchedule`][loop-schedule] to [`Options::with_loop_schedule`][with-loop-schedule]. `Ordinary` keeps the matrix
instructions and copy pipelines described above. `ProductPipeline`, `Independent` and `Collective` name the three
product schedules for tensor memory, and each requires its own number of blocks per cluster and threads per block.
A request changes neither the launch nor the arithmetic of the kernel. A kernel that does not match a required family
fails to compile, and the `loop_schedule` setting of the report gives the reason.

For individual choices, build a [`Schedule`][schedule] from the verified kernel. [`LoopWork::new`][loop-work] indexes
its loops, loads and products. Start from `Schedule::ordinary` and add choices such as the depth of one copy pipeline,
the warps that compute a row or an L2 prefetch. A schedule records instruction positions and a digest of the kernel,
so the compiler rejects it for any other definition. `KernelDefinition::scheduled` verifies a definition and calls
the function that builds its schedule in one step. The [scheduling module][scheduling] lists every choice, and the
[schedule example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/mosaic_schedule.rs)
stages two loads of one loop,

## Running on a GPU

The second program compiles `square_samples` for the first CUDA device and runs it. It needs Linux, a Hopper or
Blackwell GPU and the CUDA 13 PJRT plugin, which `mosaic,cuda-13` selects. Use `mosaic,cuda-12` for the CUDA 12 plugin.
Compute capability `10.1` requires the CUDA 12.9 runtime of the CUDA 12 plugin, and `11.0` requires CUDA 13.4. For
this guide it ran on a DGX Spark with one NVIDIA GB10 (compute capability 12.1), the CUDA 13 PJRT plugin and the CUDA
13.4 runtime libraries, and printed `squares: [4.0, 1.0, 9.0, 16.0, 25.0]`.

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

For kernels that need more than 48 KiB per block, raise the target limit with `with_maximum_shared_memory_bytes`. For
example, pass `225 * 1024` for a 225 KiB budget on a B200. XLA checks that every selected device reports at least that
much opt-in shared memory. Devices without a reported capacity retain the 48 KiB limit. The launch requests only the
storage required by the kernel, including alignment gaps and barriers.

## Further Examples

- The [`ryft-mosaic` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md) explains how
  the compiler schedules work across threads, synchronizes asynchronous copies and accounts for shared memory.
- The [native contract](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#mosaic-gpu-contract)
  of `ryft-xla-sys` records the format versions and the plugin requirements of the Mosaic GPU runtime.
- [CUDA](cuda.md) and [Triton](triton.md) compile the same kernel with the other two GPU compilers.

[global-scaling]: ../api/ryft_core/operations/quantization/enum.Nvfp4GlobalScaling.html
[loop-schedule]: ../api/ryft_mosaic/kernels/gpu/scheduling/enum.LoopSchedule.html
[loop-work]: ../api/ryft_mosaic/kernels/gpu/scheduling/struct.LoopWork.html#method.new
[scale-selection]: ../api/ryft_core/operations/quantization/enum.Nvfp4ScaleSelection.html
[schedule]: ../api/ryft_mosaic/kernels/gpu/scheduling/struct.Schedule.html
[scheduling]: ../api/ryft_mosaic/kernels/gpu/scheduling/index.html
[while-loop]: ../api/ryft_kernels/authoring/trait.KernelContextExtension.html#method.while_loop
[with-loop-schedule]: ../api/ryft_mosaic/kernels/gpu/struct.Options.html#method.with_loop_schedule
