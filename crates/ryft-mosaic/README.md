<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic-wordmark.svg"
    alt="ryft-mosaic" width="467">
</p>

---

<p align="center">
  Compiling and Running Ryft Kernels with Mosaic GPU
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-mosaic"><img
    src="https://img.shields.io/crates/v/ryft-mosaic.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-mosaic"><img
    src="https://docs.rs/ryft-mosaic/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-mosaic` lets you run a [Ryft kernel][ryft-kernels] on an NVIDIA GPU. You can use the same portable kernel you
tested on the CPU or write a kernel that uses GPU instructions directly. The design draws on [JAX Pallas][pallas].

Ryft first checks that the target supports the verified kernel. The compiler distributes array operations across
threads, simulates communication between threads and blocks, and emits MLIR bytecode. The Linux CUDA PJRT plugin uses
the [Mosaic GPU runtime][xla-sys-mosaic] to compile that bytecode to device code and launch the kernel. TPU execution
is unavailable.

Mosaic GPU support is experimental. Without a GPU, you can [stage and compile a matrix product](#staging-gpu-operations)
or [reuse tensor memory](#reusing-tensor-memory) to sum several products. With a GPU,
[run a portable kernel](#running-a-kernel-on-cuda) and compare the results with the reference interpreter.
The [compilation guide](#compiling-for-mosaic-gpu) explains how the compiler schedules work, synchronizes
transfers and checks resource limits.

For a step-by-step introduction, read [Mosaic GPU][guide-mosaic-gpu] in the [Ryft guide][guide].

## Staging GPU Operations

Run `cargo add ryft --features mosaic` to stage this example without a GPU. The `extension = GpuOperation` attribute
lets the kernel use Mosaic GPU operations. Here, the inline helper `multiply` wraps `tmem_matmul` to multiply two `BF16`
matrices. Staging, verification and compilation do not require the
[hardware needed to execute the product](#reusing-tensor-memory).

```rust
use ryft::kernels::KernelSchedule;
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Options, Target, tmem_matmul};
use ryft::{ArrayType, DataType, kernel};

#[kernel(inline, extension = GpuOperation)]
fn multiply(left: &Array, right: &Array) -> Array {
    tmem_matmul(left, right)
}

#[kernel(extension = GpuOperation)]
fn product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(multiply(left.load(), right.load()));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let left = ArrayType::new_static(DataType::BF16, [128, 16]);
    let right = ArrayType::new_static(DataType::BF16, [16, 32]);
    let definition = product::definition(&left, &right)?;
    let kernel = definition.verify()?;
    let target = Target::new(10, 0)?.with_threads_per_block(128)?;
    let compiled = kernel.compile(&Compiler, &target, &Options::default(), &KernelSchedule::default())?;
    let output = ArrayType::new_static(DataType::F32, [128, 32]);
    assert_eq!(compiled.buffer_types().last(), Some(&output));
    Ok(())
}
```

`product::definition` needs only the types of the two inputs. The 16 columns of the first matrix match the 16 rows of
the second, so the product has shape `[128, 32]` and `F32` elements. Try changing the second shape to `[32, 32]`. Ryft
can detect the mismatch before you supply any matrix values.

The calls in the kernel describe work for the GPU. When the kernel runs, `tmem_matmul` commits the multiplication,
waits for it, loads the result and releases the accumulator.

`kernel.compile` is the last step that runs on the host. Tensor memory needs compute capability 10.0, 10.1 or 11.0. The
example uses four warps with `Target::new(10, 0)?.with_threads_per_block(128)?`. The compiler checks the kernel against
that target, lowers it to Mosaic GPU MLIR, verifies the module and serializes it as bytecode. `buffer_types` lists the
two inputs followed by the output in the order of the native call, so the last entry is the `F32` product of shape
`[128, 32]`. Use `Compiler::module` to inspect the MLIR before serialization. The CUDA PJRT plugin compiles the bytecode
to device code only when a program runs on a compatible GPU.

On the same target, select `Options::default().with_mma(Mma::Tmem)` and use `tmem_scaled_matmul(left, right,
left_scales, right_scales)` for native `MXFP8` and packed `NVFP4` products. Apply any outer scales after the product
or the completed sum. The compiler allocates both sets of block scales and the accumulator. A final store such as
`output.store(product * rows.load() * scale.load())` can multiply each vector by a row factor and a scalar in order
without allocating a shared array for each intermediate result. The [GPU target checks][gpu] allow tensor memory
operations in the entry region and bounded loop bodies. They reject those operations in loop predicates and conditional
branches.

On compute capability 12.0 or 12.1, `nvfp4_matmul` takes two packed `E2M1` inputs, their signed `E4M3` block scales, an
`F32` addend and an `F32` tensor scale, in that order. It multiplies the product by the tensor scale before adding the
addend.

With `extension = GpuOperation` the macro generates a definition only. For XLA, import
`ryft::kernels::KernelCallContext` and use `context.call_kernel(&definition, &inputs)` or
`context.call_projected_kernel(&definition, &inputs)` for projected arrays. Build the binding with
`KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>`. Supply derivative rules or a pure fallback
separately. The [portable form](#running-a-kernel-on-cuda) also generates a callable.

### Reusing Tensor Memory

To compute `a × b + c × d`, use [`tmem_matmul_sum`][authoring] to keep the first product in tensor memory while adding
the second. The helper pairs inputs by position, so pass `[&a, &c]` on the left and `[&b, &d]` on the right. A fixed,
non-empty sequence of products shares one `F32` accumulator.

With the same `mosaic` feature as in the staging example, compile both products into one kernel. Each pair has the same
input types as before. Predict how many buffers the caller will supply and check the answer with `buffer_types`.

```rust
use ryft::kernels::KernelSchedule;
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Options, Target, tmem_matmul_sum};
use ryft::{ArrayType, DataType, kernel};

#[kernel(extension = GpuOperation)]
fn sum_products(
    #[input(data_type = BF16, rank = 2)] a: &Array,
    #[input(data_type = BF16, rank = 2)] b: &Array,
    #[input(data_type = BF16, rank = 2)] c: &Array,
    #[input(data_type = BF16, rank = 2)] d: &Array,
    #[output(data_type = F32, shape = [a.shape()[0], b.shape()[1]])] output: &mut Array,
) {
    output.store(tmem_matmul_sum([&a, &c], [&b, &d]));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Stage four inputs. Reusing the types of the first pair places no restriction on the values of the second.
    let left = ArrayType::new_static(DataType::BF16, [128, 16]);
    let right = ArrayType::new_static(DataType::BF16, [16, 32]);
    let definition = sum_products::definition(&left, &right, &left, &right)?;
    let kernel = definition.verify()?;

    // Compile for one block of four warps and check the order of the input and output buffers.
    let target = Target::new(10, 0)?.with_threads_per_block(128)?;
    let compiled = kernel.compile(&Compiler, &target, &Options::default(), &KernelSchedule::default())?;
    let output = ArrayType::new_static(DataType::F32, [128, 32]);
    assert_eq!(compiled.buffer_types(), &[left.clone(), right.clone(), left, right, output]);

    Ok(())
}
```

Four input matrices and one output matrix cross the call boundary. The accumulator lives in tensor memory inside the
kernel, so the caller supplies no extra buffer for the first product.

The helper loads each subsequent pair after the previous product commits and before it waits for that product. On a
single block of four warps, the compiler can issue asynchronous copies for complete `F16` or `BF16` windows of read-only
parameters when each row starts on a four-byte boundary. A buffering depth of two keeps both groups in flight until the
matrix wait. All warps share the copies by default. Request one to three producer warps with
`KernelSchedule::with_producer_warps` to reserve the last warps for copies while warp zero issues the matrix
instructions. Check the compiler report before relying on a choice.

With `Target::with_threads_per_block(192)`, the first four warps compute and transfer tensor memory rows. The fifth warp
issues matrix instructions and the sixth issues asynchronous copies. This configuration fixes the number of producer
warps at one. All six warps participate in block barriers.

A longer series increases the staged program size. Consecutive, equally shaped products using these reads alternate
between two pairs of input buffers and reuse the storage for the packed matrices and the completion barrier after each
wait. Changes of shape can require more storage.

For a grid of products, map the row coordinate to the left-hand side input and the column coordinate to the right-hand
side input. With complete tiles, the compiler can pack a single-use read directly from the input buffer and write the
final product directly to the output buffer. The physical row length must be a multiple of the tile width. The compiler
keeps a separate buffer for a clipped output so it can mask the final store.

For custom work between products, call [`with_tmem_accumulator`][authoring] from an ordinary Rust helper. The following
standalone helper stages the same sum using four matrices the caller has already loaded.

```rust
use ryft::kernels::KernelOperation;
use ryft::mosaic::kernels::gpu::{GpuOperation, with_tmem_accumulator};
use ryft::{ArrayIrType, ArrayType, ProgramError, ProjectedValue, StagingContext, Tracer};

type Matrix<C> = ProjectedValue<ArrayType, Tracer<C>>;

fn sum_products<C>(a: &Matrix<C>, b: &Matrix<C>, c: &Matrix<C>, d: &Matrix<C>) -> Result<Matrix<C>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    with_tmem_accumulator(a, b, |accumulator| accumulator.accumulate(c, d))
}
```

The first product initializes the accumulator. The closure borrows a `TmemAccumulator` after the commit. It can stage
independent work before `accumulate` waits for the previous product, adds the next product and commits it. For example,
you can transpose a previously loaded matrix between the commit and the wait. On one or two blocks the wait publishes
the result of that single array operation. You can reuse prefetched inputs in later products. Call `accumulator.wait()?`
before staging work that needs its own block barrier, including loads that cannot be prefetched. Repeated waits are
harmless. The helper waits for the final product, loads the result once and releases the allocation. Propagate errors to
abort the trace. A failed accumulation still invalidates the result if the callback catches the error.

Each product takes two `F16` matrices or two `BF16` matrices of shapes `[M, K]` and `[K, N]`. Products can use different
element types and values of `K`, but must produce the same `F32` shape `[M, N]`. The row count is 128 or 256, `K` is a
positive multiple of 16 and `N` is a power of two from 32 through 256. Native lowering requires compute capability 10.0,
10.1 or 11.0 and one block per 128 rows in the cluster. For these explicit operations a two-block cluster uses 128
threads per block. The GB10 at compute capability 12.1 rejects this protocol.

A call to `tmem_matmul` inside a loop creates a fresh accumulator each iteration. To keep one sum across iterations, use
`KernelDefinition::trace` and pass the initialized accumulator reference to `KernelContextExtension::while_loop`. Return
the same reference in the same slot each time. Commit and wait for each product in the body, then load the result and
release the allocation after the loop. If the loop runs zero times, the load returns the initial sum.

Use [`TmemOperation::Store`][tmem] to initialize the accumulator from an `F32` array or to write back a rescaled sum.
To reuse a left input, create it with `AllocateInput`, store an `F16` or `BF16` array into it and pass the reference
to `MmaFromTmem`. See the [GPU module][gpu] for allocation order, scale placement and the rules governing two-block
clusters.

## Running a Kernel on CUDA

On Linux with a Hopper or Blackwell GPU, run `cargo add ryft --features mosaic,cuda-13`. Put this example in
`src/main.rs` and run `cargo run`. For CUDA 12, use `mosaic,cuda-12`. Compute capability 10.1 requires the pinned CUDA
12.9 runtime and 11.0 requires CUDA 13.4. See the [native runtime requirements][xla-sys-mosaic] for the supported
plugins.

The kernel squares 1,003 samples in tiles of 256. Three full tiles cover 768 samples, leaving 235 for the fourth.
The load pads the remaining 21 positions with zeros and the masked store writes only the valid results.

```rust,no_run
use ryft::cuda::xla::DeviceExtension;
use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule};
use ryft::mosaic::kernels::gpu::{Compiler, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session};
use ryft::{Array, Device, kernel};

#[kernel]
fn square(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]], tile = [256], boundary = masked)] squares: &mut Array,
) {
    let [i] = squares.tile_index();
    let tiles = samples.tiles([256]).pad(0.0);
    let tile = tiles.load([i]);
    squares.store(tile * tile);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Platform::Cuda.client(None)?;
    let device = client.addressable_devices()?.into_iter().next().ok_or("no CUDA device available")?;
    let capability = device.cuda_compute_capability()?;
    let binding = KernelCompilerBinding::new(
        Compiler,
        Target::new(capability.major(), capability.minor())?,
        Options::default(),
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    let session = Session::builder().client(client).kernel_compiler(binding).build()?;

    let samples = Array::vector((0..1003).map(|i| i as f32).collect())?;
    let expected = square(&samples)?;
    let input = session.place(samples, PlacementOptions::to(Device::from_pjrt(&device)?))?;
    let output = square(&input)?;
    assert_eq!(output.copy_to_host()?, expected);
    Ok(())
}
```

Calling `square(&samples)` on a host `Array` runs the reference interpreter. The example selects the first available
CUDA device and uses its compute capability to construct the Mosaic GPU target. After `session.place` copies the samples
to that device, `square(&input)` runs the compiled kernel. The assertion checks all 1,003 results against the host
computation.

Change `0..1003` to `0..1025` and run the example again. Four full tiles now cover the first 1,024 samples. The fifth
tile loads one sample, pads the other 255 positions with zeros and writes only the final square.

`Session::builder().kernel_compiler(binding)` selects Mosaic for the session. Use
`CompilationOptions::with_kernel_compiler_binding` to select it for a single compilation. `MosaicGpuCustomCallAdapter`
embeds the source in a `mosaic_gpu_v2` call. The CUDA PJRT plugin provides this handler, so the session needs no
additional launcher.

The `mosaic` feature of `ryft` enables XLA integration. When depending on `ryft-mosaic` directly, enable its `xla`
feature for the adapter. The default build supports verification and lowering without a PJRT client.

### Exchanging Data Between Devices

For a portable kernel with `#[input(peer = local)]`, `#[input(gather = local)]` or `#[output(peer, ...)]`, use
`KernelStagingContext::stage_peer_kernel` from `ryft::xla` inside a `shard_map`. Pass the peer definition, the matching
manual mesh axis and only the local inputs. Select the Mosaic compiler with `KernelCompilerBinding::new` and
`MosaicGpuCustomCallAdapter`.

XLA moves inputs to each receiving device before Mosaic runs and routes peer outputs after the local call. For a gather,
the first output contains every rank's rows. The remaining outputs are the ones the kernel declares. The kernel sees
only local device buffers. The runtime never passes it a remote pointer, so the same compiler checks apply as for a
kernel on one device.

## Compiling for Mosaic GPU

The GPU compiler normally maps each parallel logical grid point to one CUDA thread block or a two-block cluster and
traverses sequential grid axes within it. Threads share the work for each array result and synchronize before consuming
one another's values.

### Accumulating Into Global Tiles

For an initialized `F32` or `U32` read-write parameter, use `output.tiles([ROWS, COLUMNS])` and call
`tiles.atomic_accumulate([row, column], update)` on the resulting view. The tile indices can vary on each iteration of
a bounded loop. The parameter must have only atomic accesses in the kernel. Different programs can update overlapping
tiles. Each valid element receives one addition per call, and the additions to different elements of a tile can
interleave. Use separate partial sums and a fixed reduction order when floating-point reproducibility matters.

Mosaic can use an asynchronous bulk reduction when each program issues a single atomic addition to an entire `U32`
parameter of at least 8 KiB. The grid must be parallel with one block per program. The update must occupy an aligned
shared buffer, and the destination must support a TMA transfer with zero tile indices. The kernel cannot observe
intermediate sums, and wrapping integer addition gives the same result in any order. Mosaic waits for completion before
reusing the buffer. Other `atomic_accumulate` updates preserve device-scoped sequential consistency for each element.
Mosaic can omit the fences for an `F32` update when it is the only atomic operation, the entry region executes it
directly and the grid is fully parallel. On compute capability 9.0 or newer, set `Target::with_ptx_version(9, 4)` when
both the compiler and the assembler support it. Mosaic can then use a native `F32` addition that preserves subnormals.
The default uses compare-and-swap.

Use `tiles.reduce_sum([row, column], update)` for an initialized `F32` parameter whose sum is only needed after the
kernel completes. Every access to that parameter must be a reduction. The additions can occur in any order, carry no
ordering guarantees for other addresses and may flush subnormals to signed zero. Mosaic can transfer complete, aligned
matrices with a bulk reduction. Other tiles use relaxed element-wise additions, including at clipped edges.

### Selecting Warp Matrix Products

Use `Options::default().with_mma(Mma::Warp)` for an ordinary `BF16` matrix product with `F32` accumulation. Choose
a whole number of warps per block, positive multiples of 16 for the row and contraction dimensions, and a positive
multiple of 8 for the column count. Each warp reads its operands into registers without reserving shared packing
buffers. A product consumed only by an adjacent addition can write the sum directly after the contraction.

### Selecting Tensor Memory for Portable Products

For matrices of shapes `[128, K]` and `[K, N]`, pass `Options::default().with_mma(Mma::Tmem)` to compile a portable
`left.dot::<f32>(right)`. Use default precision and a positive `K` below 16,384. For two `BF16` or two `F16` inputs,
choose a multiple of 16 for `K`. The schedules below also support `F8E4M3FN` products with `K` a multiple of 32. Choose
a power of two from 32 through 512 for `N`. Two `BF16` projections feeding the same accumulating product can each use
`N = 16` if the compiler can pipeline them together. They share a 32-column tensor memory load. Compilation fails if the
schedule cannot fit.

The compiler fits the result and the left-hand side input into 512 tensor memory columns alongside explicit allocations.
It can pack the input in shared memory or split the result by output channel. For example, a product with `K = N = 512`
and direct input and output windows can use four products of 128 channels with a 227 KiB shared memory limit.
`Compiler::report` shows the input placement, number of products and channels per product. Splitting reduces operand
storage. A full result used by later operations can still require its own shared array.

An exclusive `total += left.dot::<f32>(right)` can accumulate directly in tensor memory. When the loop predicate does
not read the sum, the compiler can keep it there across iterations, even if each update takes several products. It can
also keep an unchanged left-hand side input there. Both need enough columns for the other products in the loop to use
separate storage. A loop that never runs returns the initial sum.

With 192 threads per block and at least two pipeline stages, the compiler can also keep a rescaled sum in tensor memory.
For example, a loop can multiply an invariant matrix by a tile, subtract each row's mean, convert the result to `BF16`
and multiply by another tile. If each thread can compute one row independently, the block can start the next projection
while computing those means. A second independent projection can supply values of the same shape to the row operations.
Its invariant matrix occupies shared memory for the duration of the loop chain. Consecutive loops can share the sum if
each passes it and its row state directly to the next.

For a right-hand side loaded from a two-dimensional `BF16` or `F16` array, the product pipeline can read a strided
window directly. TMA groups 64 adjacent columns in shared memory. A product can read the tile in either orientation,
so a second product can use its transpose without another copy. The source must be a complete read-only parameter.
The window must start on a multiple of eight rows and 64 columns, with extents that are multiples of the same sizes.
Incompatible strides, shared storage limits or other consumers can prevent this schedule. `Options::with_tma` controls
explicit asynchronous copies independently.

For a wide, zero-initialized `F32` sum of `BF16` products, the compiler can assign disjoint groups of output columns
to different blocks. Each block repeats the projections and loads just its own columns of the update operand. If a
projection uses the same operand, the block loads the whole tile once and reads its columns from shared memory.
Only the block that owns the first column writes the row statistics and final counter.

With two projections the compiler can keep the end of each row of the first invariant input in shared memory alongside
the second input. This leaves more tensor memory for the sum and can reduce repeated projections. Increasing the
pipeline depth may use that space for input tiles instead. Check the number of channel groups in `Compiler::report`
when comparing schedules.

With two stages, a block-scaled loop can also keep invariant scales in tensor memory, alternate projection buffers
and encode rows directly for an `MXFP8` update. Use `total = total * factor + tmem_scaled_matmul(...)` to rescale an
exclusive `F32` carry by one factor per row. The projection may use either `MXFP8` or `NVFP4`. The update must consume
both outputs of `mxfp8_quantize` exclusively. A product with changing outer factors uses the general schedule so the
factors apply to each contribution before addition. When a separate sum already limits residency to one block, the
compiler can use spare tensor memory columns for invariant scales without narrowing any product.

A block-scaled projection with 64 output columns can also feed an ordinary `F8E4M3FN` update. Clamp the transformed
`F32` tile with `tile.maximum(-448.0).minimum(448.0) as f8e4m3fn`. Supply a separate `[64, N]` tile for the right-hand
side input with `N` equal to 128, 256 or 512. The compiler packs the left-hand side input directly in tensor memory. The
final store can divide the sum by one value per row and then multiply by a scalar constant before conversion to `BF16`.

Use `report.require_applied("product_pipeline")?` to check that the compiler selected this schedule. The report
identifies each product and its tensor memory columns.

Two blocks can share a pair of projections when a loop accumulates two sums and sends a third product to `reduce_sum`.
Use two stages and a parallel grid. With `BF16` inputs, each projection multiplies an invariant `[128, N]` matrix by
the transpose of a loaded `[128, N]` tile. Element-wise operations on the projections produce two `[128, 128]` tiles.
Multiplying each tile by its corresponding loaded input updates an `F32` sum in tensor memory. The transpose of the
first tile times the first invariant matrix supplies the reduction.

- With 128 threads per block and `N` equal to 128 or 256, one block computes both projections and the reduction.
  Its peer retains both sums until their final stores.
- With 448 threads per block and `N` equal to 128, 256 or 512, both blocks contribute to every product. Each owns
  64 rows. Separate warps issue transfers, issue matrix instructions, evaluate the row expressions and stream the
  reduction. Both sums must start at zero. For `N = 256`, the invariant operands stay in shared memory. Each block
  keeps the quadrant shared by a projection and its update, so the update only needs to load the other 64 rows. The next
  projection can start as soon as the first half of its input is ready. For `N = 512`, two clusters compute disjoint
  groups of 256 output channels. Each repeats both projections over the full contracting dimension before evaluating
  the rows.

With 448 threads, the sums and reduction can also multiply pairs of `F8E4M3FN` matrices. Each projection can use `BF16`
or `F8E4M3FN`. One projection can instead use `NVFP4` or `MXFP8` with complete rows of elements and block scales. In
ordinary `F8E4M3FN` projections and sums the right-hand side input can also use `F8E5M2`.

Supply the right-hand side inputs of the updates in their actual precision, even when they represent the same values as
a projection input. The copy warp can stage them while the projections run. Clamp each transformed `F32` tile explicitly
with `tile.maximum(-448.0).minimum(448.0) as f8e4m3fn`. Both blocks share the rounded bytes, including when the
reduction reads them transposed. Each final sum can be multiplied by its own scalar `F32` constant before conversion
to `BF16`.

For `N` equal to 256 or 512, both projections can use `MXFP8` or `NVFP4` with `MXFP8` updates. Supply complete rows of
elements and scales for each contraction axis. The row warps encode both transformed `F32` tiles and the transpose of
the first tile. Call `mxfp8_quantize` on the transpose itself so each block of 32 values has the right scale. Each
product must consume the elements and scales from the same encoding. The compiler packs the invariant operands once and
reuses the changing projection buffers for the updates. In tensor memory, the projection scales occupy the released
reduction columns and the update scales occupy the released projection columns.

When an unsigned comparison guards a stored tile or several selections, each warp can check bounds for its columns.
For example, if the largest column index is below every row's limit, the warp can use the selected values directly.
When the bounds are inconclusive, the warp evaluates the original comparison and selections for each element.

If the shared sum still exceeds the budget, the compiler can give separate blocks independent groups of channels.
This requires a zero initializer, a loop predicate independent of the sum and a single use of the result. The loop can
multiply each row by a factor before adding the product. The final store can divide each row by a normalizer and convert
the element type. When these results feed only the store, the compiler can compute them without allocating separate
shared tiles. Each block repeats the read-only work for its own channels and copies only the corresponding columns of
an exclusive right-hand side tile. The first block also writes any independent statistics stored after the result.
The report includes the number of blocks per logical program.

### Array Operations and Control Flow

Inputs require specialized shapes and dense row-major storage. The compiler checks the input types and layouts of
each operation. For example, the [paged attention kernel][decoder] uses `BF16` matrix products with explicit `F32`
accumulation. The scalar path widens each input before multiplying. Native instructions can change the order of
accumulation and rounding. Scalar `U8` indices support integer conversions, addition and multiplication.
Packed arrays and scales support only operations that preserve their bits.

Reductions normally visit each slice in row-major order. For the minimum or maximum of a `U32` vector of 32, 64, 96,
or 128 elements, each full warp can compute the same scalar in registers without a block-wide barrier.

An empty list of axes preserves the input bits. A zero-length reduction with a non-empty result returns the operation's
identity, except that floating-point mean gives NaN, integer mean gives zero and log-sum-exp gives negative infinity.
For `F32`, `argmax` selects the first NaN if present and otherwise the first maximum, treating positive and negative
zero as equal. Ordinary integer subtraction wraps. Use `saturating_sub` to clamp the result.

Exponential and reciprocal square root accept default and highest accuracy. Explicit error tolerances are unsupported.
For default-accuracy `F32` exponentials, `Options::with_approximate_exp(true)` multiplies the input by `log₂(e)` in
`F32` and uses the hardware `ex2.approx.ftz.f32` instruction. It flushes subnormal inputs and results to signed zero.
Rounding the scaled input can increase the error for large magnitudes. The option leaves highest accuracy, other element
types and log-sum-exp reductions unchanged.

Floating-point minimum and maximum propagate NaNs, but the result can have a different NaN payload. A bitcast after
either operation can expose this difference. Use `select` to preserve the chosen input's bits when a predicate already
determines which value to keep.

A window mask follows slices, dynamic indices and batch axes. Selecting a padded row invalidates every element of that
row, even after indexing removes the row axis. Masked loads branch before touching memory. Stores write only valid
elements. Negative indices count once from the end of the current view before clamping. A dynamic index requires a
non-empty axis.

Bounded loops update their carried arrays simultaneously. When the compiler proves a unit-step range, it emits `scf.for`
and keeps the induction variable and uniform index arithmetic in registers. A pipelined loop can also use `scf.for` with
a runtime limit. Other loops retain the predicate and bound checks in `scf.while`. An elementwise sum can update an
accumulator in place when its old value feeds only that sum and the result returns only to the same position. A swap
snapshots both old values first.

An invalid scalar-to-dimension conversion triggers a device trap. XLA preserves these ordered assertions with a token
chain. The compiler rejects dimension arithmetic requiring other runtime checks before generating native code.

### Asynchronous Copies and Synchronization

Asynchronous copies move complete selections of read-only global windows into private scratch. For a partially masked
window, copy the in-bounds prefix and read the remaining elements with a padded load. Transfers of `F16` and `BF16`
pairs require four-byte alignment. Pad odd-length physical rows to an even width if the next row would be misaligned.

To overlap a tile's computation with the next transfer, use two alternating scratch allocations and set
`KernelSchedule::with_buffering_depth` to two. Issue both ordinary copies before waiting for the first. Its wait
publishes the first tile while the next transfer still reserves its destination. The default depth of one drains the
previous group before issuing another. With `Options::with_tma(true)`, each token has its own completion barrier.

To overlap tile loads across iterations, set `KernelSchedule::with_pipeline_stages` to at least two. The compiler
considers loops directly in the entry region with one block per cluster, no nested control flow and no explicit
asynchronous copies. A counted loop can start at any nonnegative index. A runtime loop must start at zero,
compare an `I64` or `U32` counter with an unchanged exclusive limit and increment the counter by one.

Each complete, aligned tile from a read-only parameter can use `cp.async` if the compiler can compute its address from
the future counter, constants and unchanged dimensions. The address can also use an entry in a read-only `U8` table when
every possible byte selects an in-bounds tile. A load indexed by the running sum stays in place. Check
`Compiler::report` for the source location of each such load. Each prefetched load reserves one shared tile per stage,
up to eight stages or the maximum trip count, whichever is smaller. With one stage the compiler leaves all loads in
place. Successive loops can reuse shared buffers after the last readers finish and all copies complete.

When all prefetched tiles are contiguous, the compiler can issue `cp.async.bulk` copies from one thread and wait on a
separate barrier for each stage. The compiler keeps the ordinary copies if one 16-byte transfer per thread suffices or
the barriers would exceed the scratch budget. Paired products use bulk copies for every tile. When a table entry can
select a tile wholly outside the input, the copy warp fills that slot with the declared padding. A tile that can
straddle the boundary prevents pairing. An independent calculation such as a mask can run after a matrix product starts
and finish before the block waits for its result.

A right-hand side input packed in 8 × 8 cells can use the original shared copy directly. For `rows` and `columns`
divisible by eight, reshape a loaded row to `[columns / 8, rows / 8, 8, 8]`, transpose with `[1, 2, 0, 3]` and reshape
to `[rows, columns]`. The product can use that matrix or its transpose. Outside the product pipeline, other layouts
and tiles with multiple users keep the ordinary packing path. A plain transpose of a loaded matrix can also feed
the packer directly without allocating a second tile.

The compiler simulates the recorded transfers, waits, selected scratch reads and barriers. See the [GPU module][gpu] for
the conditions on TMA, loop copies, atomic accumulation and cluster communication.

### Resource Limits and Scheduling

The default limit is 48 KiB of shared memory per block. To request more, set `Target::with_maximum_shared_memory_bytes`
to a capacity that every selected device supports. XLA checks this limit against each device's opt-in capacity before
execution. If PJRT omits that capacity, the limit remains 48 KiB. A smaller scratch budget in the schedule still
applies.

The compiler packs temporary arrays, copy slots and barriers into one dynamic shared memory allocation. It requests
the strictest alignment at the base, so only gaps between buffers count toward the budget alongside their contents.
The [compiler documentation][gpu] describes how source revisions and lowering changes affect cache keys.

The [schedule comparison][schedules] varies pipeline stages and scratch budgets. Pipeline stages also control warpgroup
matrix products. A product with a contraction of 32 elements issues two groups of 16. Requesting more than two stages
for that product leaves the generated waits unchanged, so the compiler reports two effective stages. To vary the launch
itself, the comparison also tries `Target::with_threads_per_block(64)`. The compiler still enforces each operation's
thread requirements.

### Verification and Execution

Call `definition.verify()` to obtain a `VerifiedKernel`. Pass it to `Compiler::module` to inspect the MLIR and call
`module.verify()` to check it. Compiling the kernel verifies the MLIR and returns binary source and its exact hash. An
[unsupported operation][diagnostics] can identify the instruction and the source locations of enclosing inline helper
calls.

From a Ryft checkout, run `cargo test -p ryft-mosaic --lib --features xla` to check lowering, serialization and the XLA
adapter without a GPU. The [GPU checks][results] cover native compilation and execution. The [earlier
examples][experimental-kernels] include vector operations, reductions, matrix multiplication and copies.

Lowering, MLIR verification and serialization on the host leave device code generation and execution untested, and
so does enabling the `mosaic` feature. A compute capability counts as supported only after the GPU checks run with
`RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` on a device of that capability, launch the kernels and reproduce the interpreter's
results.

## Further Reading

The [`ryft-kernels`][ryft-kernels] crate and its rustdoc describe how to write, verify and interpret portable kernels
for the Mosaic GPU compiler. The [Mosaic GPU contract][xla-sys-mosaic] describes the native runtime requirements. The
upstream ABI remains experimental.

[authoring]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring.rs
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[experimental-kernels]:
  https://github.com/eaplatanios/ryft/blob/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/experimental/src/kernels.rs
[gpu]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/mod.rs
[guide]: https://platanios.ai/ryft/
[guide-mosaic-gpu]: https://platanios.ai/ryft/kernels/mosaic-gpu.html
[pallas]: https://docs.jax.dev/en/latest/pallas/index.html
[results]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#checking-gpu-results
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[schedules]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#comparing-schedules
[tmem]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/tmem.rs
[xla-sys-mosaic]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#mosaic-gpu-contract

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
