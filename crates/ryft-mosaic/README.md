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
non-empty sequence of products shares one accumulator, with `F32` elements unless the inputs are `I8`.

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
independent work before `accumulate` waits for the previous product, adds the next product and commits it. Array
operations such as transposing a previously loaded matrix, complete writes, tile stores and loads of other accumulators
can run between the commit and the wait. The wait publishes the result of a single array operation, and longer work
synchronizes the block without waiting for the product. You can reuse prefetched inputs in later products. Call
`accumulator.wait()?` before staging any other work that needs a block barrier, including loops, conditions, masked and
atomic reference updates, other tensor memory operations, quantization and reads that cannot be prefetched. Repeated
waits are harmless. The helper waits for the final product, loads the result once and releases the allocation. Propagate
errors to abort the trace. A failed accumulation still invalidates the result if the callback catches the error.

Each product takes two `F32` matrices, two `F16` matrices, two `BF16` matrices or any pair of `F8E4M3FN` and `F8E5M2`
matrices of shapes `[M, K]` and `[K, N]`. Products can use different element types and values of `K`, but must produce
the same `F32` shape `[M, N]`. The row count is 64, 128 or 256 and `K` is a positive multiple of 16, or of 32 for 8-bit
elements and 8 for `F32`. The number of columns `N` is a multiple of 8 up to 256, or exactly 512 in one block. `I8`
elements and `M = 64` each double this divisor. Two blocks need a multiple of 32 columns. Two signed `I8` matrices
produce an `I32` sum that wraps on overflow. Native lowering requires compute capability 10.0, 10.1 or 11.0 and one
block per 64 or 128 rows in the cluster, so 128 rows can run in one block or two. For these explicit operations a
two-block cluster uses 128 threads per block. The GB10 at compute capability 12.1 rejects this protocol.

The hardware multiplies `F32` matrices in its `TF32` format, which keeps 10 of the 23 mantissa bits of each element. For
example, `1.0 + 2⁻¹¹` counts as `1.0`. The sum still has the precision of `F32`, but each instruction rounds it toward
zero. NVIDIA does not specify this rounding. [Host interpretation](#interpreting-gpu-operations) reproduces it as
measured on compute capability 10.0.

An accumulator with 64 rows per block does not support `Copy` or `LoadReduce`. Initialize it with `TmemOperation::Store`
and reduce the array that `TmemOperation::Load` returns. Block-scaled products accept 64 rows per block only in a
two-block cluster, and sparse products always need 128.

A call to `tmem_matmul` inside a loop creates a fresh accumulator each iteration. To keep one sum across iterations, use
`KernelDefinition::trace` and pass the initialized accumulator reference to `KernelContextExtension::while_loop`. Return
the same reference in the same slot each time. Commit and wait for each product in the body, then load the result and
release the allocation after the loop. If the loop runs zero times, the load returns the initial sum.

To store one result while the next product runs, allocate two accumulators and alternate between them. After you commit
a product into the second one, load the first one, write the result and then wait. A load of the accumulator that the
pending product writes fails kernel verification.

Use [`TmemOperation::Store`][tmem] to initialize the accumulator from an array of the same type or to write back a
rescaled sum. `TmemOperation::Allocate` selects that type. `F32` works for every floating-point product, `F16` only for
`F16` inputs or `FP8` inputs without block scales, and `I32` only for `I8` inputs. An `F16` sum still takes one physical
column per element. To reuse a left input, create it with `AllocateInput`, store or copy an `F32`, `F16`, `BF16`, `I8`,
`F8E4M3FN` or `F8E5M2` array into it and pass the reference to `Mma` with `left_in_tmem` set to `true`. This input
always needs 128 rows per block and a multiple of 32 bytes per row, up to 2,048. See the [GPU module][gpu] for
allocation order, scale placement and the rules governing two-block clusters.

`TmemOperation::Load` returns the contents of an accumulator, a left input or block scales as an array of the same type.
Sparse metadata does not support loads. `LoadReduce` also returns the minimum or maximum of each row of an `F32` or
`I32` accumulator or an `F32` left input. For `F32`, it can compare absolute values instead.

`MmaBlockScaled` multiplies any pair of `F8E4M3FN` and `F8E5M2` matrices with an `F8E8M0FNU` scale per 32 elements.
`MmaNvfp4` multiplies packed `E2M1` matrices, stored as `U8` pairs, with signed `F8E4M3FN` scales per 16 elements or
`F8E8M0FNU` scales per 16 or 32 elements. For both, `N` is a multiple of 8 up to 256, or of 32 in two blocks. With
`left_in_tmem`, both read the left matrix from an `AllocateInput` reference, which holds packed pairs as `U8`.
`MmaNvfp4` then ignores the signs of `F8E4M3FN` scales for that matrix, so apply them to its elements before you store
it. `tmem_scaled_matmul` supports only `F8E4M3FN` elements with `F8E8M0FNU` scales and packed elements with `F8E4M3FN`
scales.

The right scales of `MmaBlockScaled`, `MmaNvfp4` and `MmaSparseBlockScaled` can have 128 or 256 rows for a product with
fewer output columns, which ignores the other rows. Products of different widths can thus share one copy of the scales.
A pair of blocks with 64 rows each needs exactly one row per output column.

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

To let the kernels on a pair of devices read and write each other's buffers directly, bind a verified `PeerProtocol`
with `MosaicGpuCustomCallAdapter::bind_peers`. Each device runs one block, and the protocol places its signals, waits
and transfers before and after the whole kernel body. For larger groups, let XLA move the data with
[`KernelStagingContext::stage_peer_protocol`][xla-staging].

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

In a `GpuOperation` kernel, use `AtomicOperation::Max.update(&destination, &values)` to keep the largest value at each
position in the mapped block. The same API supports `Min`, `And`, `Or` and `Xor` for 32-bit and 64-bit integers. Pass
the whole reference and match its block type exactly, including signedness. Use a read-write parameter with an in-bounds
mapping and one combiner per parameter. To combine contributions within a single program, initialize a scratch
allocation, pass it as the destination and read it after the last update.

For `F16` and `BF16`, `AtomicOperation::Add`, `Min` and `Max` use pairs of adjacent columns when the parameter and block
have even row widths and the mapping selects complete, aligned tiles. These vector atomics require a four-byte aligned
global buffer and PTX 8.1 or newer. Other in-bounds windows and scratch allocations use individual 16-bit accesses and
require PTX 7.8 or newer. With no PTX version declared, the toolchain must support the selected instructions. Each
element is atomic independently. The operations preserve subnormals. Addition rounds to nearest with ties to even after
each contribution. The extrema order negative zero before positive zero and ignore a single NaN. Two NaNs produce a NaN.

Mosaic can use an asynchronous bulk reduction when each program issues a single atomic addition to an entire `U32`
parameter of at least 8 KiB. The grid must be parallel with one block per program. The update must occupy an aligned
shared buffer, and the destination must support a TMA transfer with zero tile indices. The kernel cannot observe
intermediate sums, and wrapping integer addition gives the same result in any order. Mosaic waits for completion before
reusing the buffer. Other `atomic_accumulate` updates preserve device-scoped sequential consistency for each element.
On a fully parallel grid, Mosaic can omit the fences for a floating-point update when the entry region executes it
directly and the kernel contains no other atomic operation. On compute capability 9.0 or newer, set
`Target::with_ptx_version(9, 4)` when both the compiler and the assembler support it. Mosaic can then use a native
`F32` addition that preserves subnormals. The default uses compare-and-swap.

Use `tiles.reduce_sum([row, column], update)` for an initialized `F32` parameter whose sum is only needed after the
kernel completes. Every access to that parameter must be a reduction. The additions can occur in any order, carry no
ordering guarantees for other addresses and may flush subnormals to signed zero. Mosaic can transfer complete, aligned
matrices with a bulk reduction. Other tiles use relaxed element-wise additions, including at clipped edges. Outside the
paired product schedules, `Compiler::report` has a `bulk_reduction[region,instruction]` setting for the update of either
kind that uses a bulk reduction. If aligning its source would exceed the scratch budget, each thread adds its own
elements.

### Selecting Warp Matrix Products

Use `Options::default().with_mma(Mma::Warp)` for an ordinary `BF16` matrix product with `F32` accumulation. Choose
a whole number of warps per block, positive multiples of 16 for the row and contraction dimensions, and a positive
multiple of 8 for the column count. Each warp reads its inputs into registers without reserving shared packing buffers.
A product consumed only by an adjacent addition can write the sum directly after the contraction.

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
`Compiler::report` shows the input placement, number of products and channels per product. Splitting reduces input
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
to different blocks. Each block repeats the projections and loads just its own columns of the update input. If a
projection uses the same input, the block loads the whole tile once and reads its columns from shared memory.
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
  reduction. Both sums must start at zero. For `N = 256`, the invariant inputs stay in shared memory. Each block keeps
  the quadrant shared by a projection and its update, so the update only needs to load the other 64 rows. The next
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
product must consume the elements and scales from the same encoding. The compiler packs the invariant inputs once and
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

### Choosing a Loop Schedule

Pass `Options::with_loop_schedule` to the compiler for the kernel whose loops you want to schedule. In XLA, use
`KernelCompilerBinding::with_kernel` to keep the other kernels on their original settings. The target still determines
the launch dimensions. For a product schedule, select `Mma::Tmem` on a Blackwell GPU and set the pipeline depth as
described above.

| `LoopSchedule`    | Blocks per Cluster | Threads per Block | Selection                                             |
|-------------------|--------------------|-------------------|-------------------------------------------------------|
| `Auto`            | Any Supported      | Any Supported     | Try a product schedule and allow ordinary lowering.   |
| `Ordinary`        | Any Supported      | Any Supported     | Keep ordinary matrix instructions and copy pipelines. |
| `ProductPipeline` | 1                  | 192               | Overlap projections with the preceding update.        |
| `Independent`     | 2                  | 128               | Assign whole products to different blocks.            |
| `Collective`      | 2                  | 448               | Split each product between the blocks.                |

The last three choices require a match. Before compiling, inspect
`Compiler.report(&kernel, &target, &options, &schedule)`. The `loop_schedule` setting names the selected family
or explains the rejection. With `Auto`, look at `product_pipeline` for the reason a candidate fell back. Use
`require_applied("product_pipeline")?` to check that a product schedule ran. The report includes its issue order and
resource use. Compare tuning keys before timing two choices, since a required schedule can generate the same code as
automatic selection.

The [copy example][schedule-example] shows how to select two loads and reserve space for one of them. Run it from
the repository root with:

```sh
cargo run -p ryft --no-default-features --features mosaic --example kernels_mosaic_schedule
```

`LoopWork::new(&kernel)?` indexes a verified definition. Call `work.entry().only_loop()?.body()` to select the body and
`body.load(0)?` for its first tile load. Start from `Schedule::ordinary(&work)` and add one choice at a time with its
`with_*` methods. In `with_copies`, use `copies.stage` to choose the depth and optionally the first byte of the ring.
The compiler checks the source, future addresses and storage lifetimes. Each iteration waits for its own tile. The loop
drains outstanding transfers before another loop can reuse those bytes. To warm the L2 cache for an entry load without
staging the tile in shared memory, use `with_prefetch`.

The choices of an ordinary schedule combine in any order. For example, a schedule can stage two loads with
`with_copies`, assign rows to warps with `with_rows` and distribute the grid with `with_dynamic_grid`.
`Schedule::pipeline`, `Schedule::independent` and `Schedule::collective` build product schedules,
which assign their own warps and copies and reject these choices.

Pass the finished schedule to `Options::with_loop_schedule`. A Rust function over the verified kernel can make this
choice directly, or you can pass it to `KernelDefinition::scheduled`, which returns the definition and the choice
together. The schedule owns its selections and is bound to the kernel body and its loop hints. It leaves rounding,
reduction semantics and the host interpreter unchanged.

For an ordinary loop with any number of products, use `with_groups`. List every product and tile store once. Each
`groups.issue` selects products in order, and `groups.store` preserves the position of a store relative to other
effects. The compiler follows each product's inputs to move pure arithmetic with its first consumer. It rejects a
dependency on a later product or an attempt to move work across a reference access. Copy rings keep their loads and
depths when the order of their consumers changes. Pass the rows from `body.rows_feeding(product.lhs())?` to `with_rows`
to assign their computation. The report uses the original instruction numbers even when a producer moves.

For a single-block pipeline, use `Pipeline::project` and `Pipeline::update` to select products in issue
order. Use `Pipeline::copy_ring_at` to reserve the ring at a particular byte offset. For two blocks, the
[schedule tests][schedule-tests] start at `body.only_reduction()?` and follow shared inputs to identify
each update. They assemble the independent and collective schedules from setup through the final drain.
`IndependentOrder::from_products`, `CollectiveOrder::from_products` and `MatrixOrder::from_products`
provide the corresponding library orders.

In the independent schedule the peer owns both running sums. Use `IndependentBlocks::stage_at` to stage an update's
input tile at 64 or 128 KiB in the peer's shared memory. Use `IndependentBlocks::update_at` to pin a sum to a multiple
of its width in the peer's 512 tensor memory columns. The same columns hold the initial value, every update and the
final result. Changing the issue order alone leaves the sums in place.

In the collective schedule, `CollectiveOrder` describes how the four roles interact. Its `Issue` step runs the products,
waits and commits of `MatrixOrder`. The two blocks run each role concurrently. For example, the copy warp can stage a
new tile as soon as the matrix warp releases its slot.

```text
  copy warp          stage inputs ──────────────────────────┐
                          │                                 ▼
  matrix warp             └─► project ────────────────► update and reduce
                                 │                      ▲            │
  row warps                      └─► transform ─► exchange           │
                                                                     ▼
  reduction warps                                         read ─► reduce to global memory
```

Warp 12 issues dense copies and warp 13 issues matrix instructions in the first block by default. Use
`pins.matrix_warp(12)?` inside `CollectivePlacement::new` to exchange their roles. Leave the row and reduction warps
in place because their positions determine which tensor memory rows they can read.

Collective schedules also accept pins for named joins, completion barriers and groups of 128 tensor columns. The
projections occupy two halves of one group. Moving one moves both, along with the scales that reuse those columns.
Use `Schedule::with_projection_slot` to assign the changing input of a projection to one of two equal-sized slots.
A `PipelineOffset` counts bytes from the start of the pipeline allocation, like the relative bytes of the slots in
`product_placement`. The completion bytes in that setting and the peer inputs of an independent schedule instead count
from the start of the block's shared memory. With split copies the projections exchange slots each iteration. A pin
determines the first iteration. You can also choose which input to copy first for streamed projections and when to
publish transformed rows. The compiler checks peer arrivals and buffer lifetimes before emitting the collective. An
incomplete sequence fails admission at the responsible loop.

On Blackwell, `with_dynamic_grid` lets a running cluster take over the work of a cluster that has yet to start. The
hardware cancels the pending launch and returns its grid position to exactly one cluster. Each block reserves 24 bytes
in shared memory for the response and its completion barrier. Two-block clusters require multicast so both blocks
receive the same coordinates. This leaves the grid size unchanged.

To bound the number of clusters instead, use `KernelSchedule::with_persistent_workers`. For example, three workers
divide seven programs into `[0, 3, 6]`, `[1, 4]` and `[2, 5]`. Each visit runs all sequential axes. A worker can be one
block or a pair of blocks. Check the `persistent_workers` setting in the compiler report. The compiler ignores bounds
that leave the grid unchanged, dynamic grids and launches that signal dependents.

A block that runs several programs, on a dynamic grid or as a persistent worker, allocates the accumulators and
left-hand side inputs of the kernel body only once. This requires all tensor memory allocations of the kernel to be
explicit allocations of these two kinds, outside of loops and at most 512 columns wide together. Schedules that overlap
products allocate them for each program.

To let the next kernel start its setup while the current kernel writes its outputs, select an entry store with
`with_dependent_launch`. Apply the schedule to both kernels. Each grid waits for its predecessor before reading inputs
and signals the next grid before the selected store. The runtime decides whether the grids overlap.

`with_barrier_tests` checks the barrier of each tensor memory transfer before blocking on it. If the transfer finished
while the block ran other work, the consumer continues at once. Otherwise, it waits as usual.

For an ordinary single-block launch, `with_rows` assigns array arithmetic to a subset of the warps. The
[warp example][warp-roles] starts a native matrix product from a non-zero accumulator. In a block of four warps it
assigns the final multiplication to warps 1 and 2. All four warps meet after the shared result is ready. The compiler
rejects a row that requires a fused product or internal synchronization.

Use `WarpRoles::assign_strip` for adjacent operations that share a row. Each thread processes one, two, four or eight
columns at a time and keeps intermediate values in registers. Only the last operation writes the shared tile.

To specify warp assignments while defining a kernel, use `ExplicitKernel::trace` and wrap the work in
`kernel.warps(range, || ...)`. The trace returns the definition and an ordinary schedule with these roles. Add other
choices to it with the same `with_*` methods. A role can contain reductions, branches and bounded loops. Every warp
evaluates the same predicates. Only the selected warps compute the array results and perform reference reads and writes.
The entire block joins after each access. For example, one warp can issue an asynchronous copy and another can wait and
read the scratch tile. For a TMA transfer, the first thread of each role issues the copy or waits on the transaction
barrier. For ordinary copies, the copying warps share the work and every thread waits for its own groups. Both paths
publish the result to the entire block. Keep atomic updates outside the role and memory operations outside loop
predicates.

Use `MatrixRef` to select a tile or panel, transpose it, or describe its cells and swizzle. Use `MatrixRef::tmem` to
read or publish a result in an explicit tensor memory allocation. On Hopper, `left.wgmma(&right, None)` multiplies two
matrices of shapes `[64, K]` and `[K, N]`. To start from an existing accumulator, pass `Some(&sum)` as the last
argument. The first instruction updates the accumulator, so rounding may differ from adding the sum after
multiplication. Each instruction consumes 32 bytes along `K`, covering 16 elements for matching `F16` or `BF16` inputs
and 32 elements for `FP8` or matching `I8` inputs. Each `FP8` input can independently use `F8E4M3FN` or `F8E5M2`. The
result uses `I32` for `I8` inputs and `F32` otherwise. `F16` and `FP8` inputs can also continue an `F16` accumulator.

To multiply a signed `I8` matrix by an `F16` or `BF16` matrix, convert each `I8` tile to `F32` and then to the type of
the other input. Each step represents every signed byte exactly. Store the converted tile in scratch memory and pass its
`MatrixRef` to the product. Other operations on `I8` arrays must preserve the stored bits.

By default, each instruction forms its own group. Use `with_wgmma` on the schedule returned by `ExplicitKernel::trace`
to choose groups for a particular product. Each `issue()` takes the next slice of `K`, and `commit()` closes the current
group. For example, nine instructions can run in three groups. After the second commit, `wait(1)` lets the second group
stay in flight while the warpgroup issues the third. End with `wait(0)` to make the result available. At most eight
committed groups may be outstanding.

`ExplicitKernel::warp_specialized_pipeline` assigns copies to the last warp. The other warps compute each step after its
waits. The entire block rejoins before consuming the result. Each [tile stream][tile-streams] can supply consecutive
rows, chunks, static blocks or tiles selected at runtime. Use `stream.with_release_delay(1)` to keep a slot for one more
step before the copy warp refills it. Each stream's delay must be less than the number of stages.

For example, given a read-only input of shape `[pages, heads, 64, 32]`, the stream
`TileStream::indexed(&input, &[[page, head]])` supplies one `[64, 32]` tile. Both coordinates are scalar integer
tracers. Entry copies can index several leading axes this way if every candidate tile fits and meets the
[alignment requirements](#asynchronous-copies-and-synchronization). A static slice can restrict the source before
indexing. Coordinates are relative to that slice. Leave TMA disabled for partial transfers.

### Interpreting GPU Operations

Call `definition.interpret(inputs, maximum_programs)` to check the logical results of a kernel that uses `GpuOperation`.
The interpreter follows the reference, commit and wait rules for tensor memory. A product split between two blocks
computes one logical tile. Compare native floating-point results with a tolerance appropriate to the instruction and
accumulation order. The interpreter rounds eager products to the accumulator type after each native instruction and has
no model of device timing. Sums of `I8` products match exactly, including overflow.

Two kinds of tensor memory products round toward zero once per instruction instead, as measured on compute capability
10.0. No other target has been measured. Products of `F32` inputs match that device bit for bit. So do dense
block-scaled products and sparse ones of packed `E2M1` inputs unless a partial sum is subnormal, which can change its
last bits. Sparse block-scaled products of `FP8` inputs still round each partial product to nearest and usually differ
from the device in the last bits.

Use `Compiler.interpret` to check admission before host replay. Pass the verified kernel, target, options and schedule
followed by the inputs and program limit. This entry point rejects [unverified schedules](#unverified-schedules). The
definition alone has no access to a separately supplied schedule.

### Unverified Schedules

Three choices leave part of the proof to you. The compiler report names each one, and `Compiler.interpret` rejects the
schedule.

The [unchecked example][native-example] uses an unsafe `NativeBlock` declaration to supply LLVM intrinsics for pointwise
`F32` arithmetic. Each call must be valid for every target and input, free of side effects and independent of other
threads. The compiler requires `Schedule::with_unverified_native_code` for that definition and reports the number
of unchecked calls under `unverified_native_code`. Memory and synchronization checks still apply to the kernel.

`Schedule::with_register_limits` redistributes registers between two warpgroups. It is unsafe because the initial
allocation depends on the native compiler. Check the compiled allocation against `unverified_register_limits` before
launching the kernel.

A collective with both orders supplied can opt out of the dependency proof using the unsafe
`Schedule::without_protocol_verification`. The report then marks `collective_protocol` as `unverified`. Before launching
it, verify every barrier phase, handoff and reuse of storage, including the final drain. A stale wait can cause a race
or hang the device. Automatic selection never skips this proof.

### Array Operations and Control Flow

`KernelContextExtension::snake_tile_indices` maps a linear program index to a tile in a two-dimensional grid.
Neighboring strips run in opposite directions. A tensor memory product can store its tile directly if the output window
follows the same order. For convolutions, `KernelContextExtension::image_windows` selects a row of channels from a
padded image window using tile loads.

On Blackwell, `TmemOperation::MmaSparse` multiplies a compressed matrix by a dense matrix. The two inputs can both use
`F16`, `BF16` or `I8`, or each use either `F8E4M3FN` or `F8E5M2`. Each group of four elements in the left input retains
two values. Their positions determine which rows of the right input to read. For instance, selectors `(0, 2)` retain the
first and third rows of each group, even when one retained value is zero. Omitted rows contribute nothing, including
when they contain NaNs.

```text
values       [M, K / 2] ──────────────────────────┐
selectors    [M, K / 8] ── format ── copy ── wait ┼── sparse product ── wait ── sum [M, N]
right input  [K, N] ──────────────────────────────┘
```

Use `M = 128` for one block and `M = 256` for two cooperating blocks. The logical contraction length `K` must be a
positive multiple of 128. The output width `N` can be any multiple of 16 up to 256, where two blocks have the same
additional requirements as in `tmem_matmul`. Pack two pairs of positions per byte. Use `format_tmem_sparse_metadata`
to arrange the bytes for `CopySparseMetadata` and `AllocateSparseMetadata { rows: M, contraction: K }` to reserve the
destination. The copy replaces equal or decreasing pairs with `(0, 1)`. With `left_in_tmem`, `MmaSparse` reads the
retained values from an `AllocateInput` reference of shape `[M, K / 2]` instead.

For FP8 inputs, `MmaSparseBlockScaled` also takes `F8E8M0FNU` scale matrices of shapes `[M, K / 64]` and `[N, K / 64]`.
Each scale covers 32 retained values on the left or 64 dense values on the right. The same operation multiplies packed
`E2M1` matrices, stored as `U8` pairs of shapes `[M, K / 4]` and `[N, K / 2]` where `K` is a multiple of 256. Each
selector then picks a pair instead of a single value, so the metadata has the shapes above with `K / 2` in place of
`K`. The scales are signed `F8E4M3FN` values per 32 logical elements or `F8E8M0FNU` values per 32 or 64. These products
cannot read their left matrix from tensor memory. Commit and wait for each copy before issuing the product. Keep the
metadata, scales and accumulator alive until the product's wait.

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

Integer quotients round toward zero and remainders have the sign of the dividend. An integer division by zero returns
a quotient with all bits set and the dividend as the remainder. The signed minimum divided by -1 wraps to itself. A
non-zero scalar constant divisor other than -1 avoids the checks for these cases. Floating-point remainders are exact.
An `F32` quotient can differ from the host interpreter by two units in the last place, because XLA selects the
full-range division of the device for its whole process. An `F64` quotient is correctly rounded. A shift by a negative
amount or by at least the bit width returns zero, or copies of the most significant bit for an arithmetic shift to the
right.

Pointwise functions such as `exp`, `log`, `sqrt`, `sin`, `tanh` and `erf` call the native math library, which can differ
from the host interpreter in the last bits. They accept default and highest accuracy. Explicit error tolerances are
unsupported.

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
and keeps the induction variable and uniform index arithmetic in registers. The range can end at a runtime limit that
the loop carries unchanged, in which case the threads also hold its other unchanged scalars in registers. Other loops
retain the predicate and bound checks in `scf.while`. An elementwise sum can update an accumulator in place when its
old value feeds only that sum and the result returns only to the same position. A swap snapshots both old values first.

To read a few runtime values such as sizes or offsets, load each one from a read-only parameter as a tile of a single
element and reshape it to a scalar. Every thread then loads the value into a register, and arithmetic on such scalars
stays there. A load through `dynamic_index` or of several elements goes through shared memory instead, which costs a
barrier for each operation.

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

To overlap tile loads across iterations, set `KernelSchedule::with_pipeline_stages` to at least two. With one block
per cluster, the compiler can prefetch tiles in nested bounded loops. Each loop needs separate storage for its live
tiles and barriers. An explicit asynchronous copy in an inner loop prevents prefetching in the enclosing loop because
both need the same copy queue.

A counted loop can start at any nonnegative index. A runtime loop must start at zero, compare an `I64` or `U32`
counter with an unchanged exclusive limit and increment the counter by one.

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
to `[rows, columns]`. The product can use that matrix or its transpose. A plain transpose of a loaded matrix can also
feed the packer directly without allocating a second tile.

Outside the product pipeline, `Options::with_tma(true)` lets an explicit tensor memory product load both matrices
directly into the shared layout that the tensor cores expect. Each load must read a complete, aligned `F16` or `BF16`
tile from a read-only parameter and have no other users. Other layouts and shared loads keep the ordinary packing path.
With 128 threads per block, the option also writes the converted `F16` or `BF16` result of such a product to a complete
output tile in slabs of 64 columns. The kernel must load the result from tensor memory outside of all loops, and the
columns of the tile and of the output must be multiples of 64. The kernel must not read or write the output tile before
that, except with another such store. If a sequential grid axis has more than one step, the store must be the only
access to the output. The slabs pass through up to 32 KiB of shared memory. If that does not fit or the kernel has no
TMA descriptor left, each thread writes its own row from tensor memory. `Compiler::report` has one
`product_store[region,instruction]` setting for each result that is written in slabs.

A loop that adds one such product to an accumulator in each iteration normally finishes both copies before the product
and the product before the next copies. To overlap them, write the loop with `for_loop` and a constant range and request
at least two stages with `KernelSchedule::with_pipeline_stages`. The compiler then copies the tiles of later iterations
while earlier products run, with one or two blocks per cluster. A single wait after the loop replaces the wait in each
iteration. The loop body can otherwise contain only index arithmetic. The product that starts the sum before the loop
overlaps as well if it reads the tiles at the index before the first iteration, computed with the same operations as in
the loop. Each stage holds both tiles in shared memory, so two `F16` tiles of shape `[128, 128]` need 64 KiB per stage.
`Compiler::report` has one `product_loop[region,instruction]` setting for each such loop with at least two requested
stages. It gives the number of stages or the reason why the loop keeps running in order.

To replace only some rows of an output tile, pass the converted `TmemOperation::Load` result to `masked_store` right
after the conversion. If the mask is a `[rows, 1]` array broadcast to the tile, each thread writes its own row from
tensor memory and the tile needs no shared memory.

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
matrix products with automatic grouping. A `BF16` product with 32 contracting elements issues two groups of 16.
Requesting more than two stages for that product leaves the generated waits unchanged, so the compiler reports
two effective stages. To vary the launch itself, the comparison also tries `Target::with_threads_per_block(64)`.
The compiler still enforces each operation's thread requirements.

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

[authoring]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring/mod.rs
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[experimental-kernels]:
  https://github.com/eaplatanios/ryft/blob/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/experimental/src/kernels.rs
[gpu]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/mod.rs
[guide]: https://platanios.ai/ryft/
[guide-mosaic-gpu]: https://platanios.ai/ryft/kernels/mosaic-gpu.html
[native-example]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/native.rs
[pallas]: https://docs.jax.dev/en/latest/pallas/index.html
[results]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#checking-gpu-results
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[schedule-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/mosaic_schedule.rs
[schedule-tests]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/scheduling/explicit.rs
[schedules]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#comparing-schedules
[tile-streams]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#pipelining-a-few-tiles
[tmem]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/tmem.rs
[warp-roles]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring/explicit.rs
[xla-staging]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/staging.rs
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
