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

    let target = Target::new(10, 0)?;
    let compiled = kernel.compile(&Compiler, &target, &Options::default(), &KernelSchedule::new())?;

    assert_eq!(compiled.launch().threads_per_block(), 128);
    assert_eq!(compiled.launch().blocks_per_cluster(), 1);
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

`Target::new(10, 0)?` describes the GPU. Tensor memory needs compute capability 10.0, 10.1, 10.3, 10.7 or 11.0. The
compiler chooses the launch from the operations in the kernel. For this product, `compiled.launch()` reports one block
per cluster with four warps of 32 threads each.

The compiler checks the kernel against the target, lowers it to Mosaic GPU MLIR, verifies the module and serializes it
as bytecode. `buffer_types` lists the two inputs followed by the output in the order of the native call, so the last
entry is the `F32` product of shape `[128, 32]`. Use `Compiler::module` to inspect the MLIR before serialization. The
CUDA PJRT plugin compiles the bytecode to device code only when a program runs on a compatible GPU.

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
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Launch, Options, Target, tmem_matmul_sum};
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
    let target = Target::new(10, 0)?;
    let options = Options::default().with_launch(Launch::new(128)?);
    let compiled = kernel.compile(&Compiler, &target, &options, &KernelSchedule::default())?;
    let output = ArrayType::new_static(DataType::F32, [128, 32]);
    assert_eq!(compiled.buffer_types(), &[left.clone(), right.clone(), left, right, output]);

    Ok(())
}
```

Four input matrices and one output matrix cross the call boundary. The accumulator lives in tensor memory inside the
kernel, so the caller supplies no extra buffer for the first product.

The helper loads each subsequent pair after the previous product commits and before it waits for that product. On a
single block of four warps, the compiler can read complete `F16` or `BF16` windows of read-only parameters in two ways:

- **Joint Products:** Two consecutive products of 128 rows with equal shapes share one commit and one wait. The compiler
  packs the inputs of both products first and then issues them back to back. It chooses this form if the shared memory
  limit of the target holds the packed inputs of a pair for four blocks, or for two blocks if the program reads the next
  inputs only after the wait. The default limit of 48 KiB is enough only for small inputs. Set
  `Target::with_maximum_shared_memory_bytes` to the capacity of the GPU to allow larger ones.
  The report marks the first product of each pair.
- **Asynchronous Copies:** Each product is issued alone while `cp.async` copies load the inputs of the next one. Each
  row must start on a four-byte boundary. `KernelSchedule::with_buffering_depth` selects this form, and a depth of two
  keeps both groups in flight until the matrix wait. All warps share the copies by default. Request one to three
  producer warps with `KernelSchedule::with_producer_warps` to reserve the last warps for copies while warp zero
  issues the matrix instructions. This request also turns off joint products that read their inputs after the wait.

Check the compiler report before relying on a choice.

With `options.with_launch(Launch::new(192)?)`, the first four warps compute and transfer tensor memory rows. The fifth
warp issues matrix instructions and the sixth issues asynchronous copies. This configuration fixes the number of
producer warps at one. All six warps participate in block barriers.

A longer series increases the staged program size but not the shared memory of a block. Consecutive, equally shaped
products using these reads alternate between two pairs of buffers and reuse them and the completion barrier after each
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
produce an `I32` sum that wraps on overflow. Only compute capabilities 10.0, 10.1 and 11.0 support these integer
products. Each block handles 64 or 128 rows, so 128 rows can run in one block or two. For these explicit operations a
two-block cluster uses 128 threads per block, 256 when a second warpgroup stores the preceding result, or 192 in a
[product stream](#asynchronous-copies-and-synchronization). The compiler selects a stream by itself only on compute
capability 10.0. The GB10 at compute capability 12.1 rejects this protocol.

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

For a known non-empty range starting at zero, the first product can initialize the sum. Set `accumulate` to
`Accumulation::Runtime` and pass `step > 0` as a scalar Boolean after the destination. Step zero replaces the sum, and
later steps add to it. For eligible dense products, the compiler recognizes this comparison and can overlap copies and
products just as it can when the first product precedes the loop. Other predicates can restart the sum, so each product
completes in order.

To store one result while the next product runs, allocate two accumulators and alternate between them. After you commit
a product into the second one, load the first one, write the result and then wait. A load of the accumulator that the
pending product writes fails kernel verification unless the load selects only disjoint, initialized columns.

Use [`TmemOperation::Store`][tmem] to initialize the accumulator from an array of the same type or to write back a
rescaled sum. `TmemOperation::Allocate` selects that type. `F32` works for every floating-point product, `F16` only for
`F16` inputs or `FP8` inputs without block scales, and `I32` only for `I8` inputs. No product writes a `U32` allocation,
which holds a tile of unsigned integers that you store or copy. An `F16` sum still takes one physical column per
element. To reuse a left input, create it with `AllocateInput`, store or copy an `F32`, `F16`, `BF16`, `I8`, `F8E4M3FN`,
or `F8E5M2` array into it and pass the reference to `Mma` with `left_in_tmem` set to `true`. This input always needs 128
rows per block and a multiple of 16 bytes per row, up to 2,048. See the [GPU module][gpu] for allocation order, scale
placement and the rules governing two-block clusters.

To read the second half of a 128-column accumulator with 128 rows per block, use
`TmemOperation::Load.with_slice(0, TmemSlice::new(64, 64)?)?`. Pass the resulting `TmemAccess` to `GpuOperation::Tmem`
and bind it to the original reference. For a sliced product, call `TmemAccess::issue` instead. To choose the half at
runtime, use `TmemSlice::new(0, 64)?.with_index(64, 2)?` and append a scalar `U32` index, e.g., the low bit of a loop
counter. The compiler must prove the index is uniform and below two. You can read one initialized half while a write to
the other is pending. Wait for all pending operations before releasing the original allocation.

On compute capability 10.7, `TmemOperation::Allocate` can reserve 544 or 576 columns for an accumulator with 128 rows
per block. This allocation occupies all tensor memory while live. Use slices for individual products and release the
whole accumulator before allocating another one. The kernel cannot also use compiler-managed tensor memory products.

`TmemOperation::Load` returns the contents of an accumulator, a left input or block scales as an array of the same type.
Sparse metadata does not support loads. `LoadReduce` also returns the minimum or maximum of each row of an `F32`, `I32`
or `U32` accumulator or an `F32` left input. It compares `I32` elements as signed integers and `U32` elements as
unsigned integers. For `F32`, it can compare absolute values instead.

`MmaBlockScaled` multiplies any pair of `F8E4M3FN` and `F8E5M2` matrices with an `F8E8M0FNU` scale per 32 elements.
`MmaNvfp4` multiplies packed `E2M1` matrices, stored as `U8` pairs, with signed `F8E4M3FN` scales per 16 elements or
`F8E8M0FNU` scales per 16 or 32 elements. On compute capability 10.7, `MmaNvfp4` also accepts signed `F8E4M3FN` and
unsigned `F8E5M3FNU` scales per 16 or 32 elements. The corresponding sparse operation, `MmaSparseBlockScaled`, uses 32
or 64 elements per scale before compression. Both matrices must use the same scale type and block size.

For both dense products, `N` is a multiple of 8 up to 256, or of 32 in two blocks. With `left_in_tmem`, both read the
left matrix from an `AllocateInput` reference, which holds packed pairs as `U8`. `MmaNvfp4` then ignores the signs of
`F8E4M3FN` scales for that matrix, so apply them to its elements before you store it. `tmem_scaled_matmul` supports only
`F8E4M3FN` elements with `F8E8M0FNU` scales and packed elements with `F8E4M3FN` scales.

The right scales of `MmaBlockScaled`, `MmaNvfp4` and `MmaSparseBlockScaled` can have 128 or 256 rows for a product with
fewer output columns, which ignores the other rows. Products of different widths can thus share one copy of the scales.
A pair of blocks with 64 rows each needs exactly one row per output column.

On compute capability 10.7 with `Target::with_ptx_version(9, 4)`, the compiler can keep each row of left scales in a
separate tensor memory lane. This requires 128 rows per block and a multiple of 16 scales per row. Slicing the
allocation or also using it for right scales keeps the ordinary layout.

## Running a Kernel on CUDA

On Linux with a supported NVIDIA GPU, run `cargo add ryft --features mosaic,cuda-13`. Put this example in `src/main.rs`
and run `cargo run`. For CUDA 12, use `mosaic,cuda-12`. Compute capability 10.1 requires the pinned CUDA 12.9 runtime.
Compute capabilities 10.7 and 11.0 require CUDA 13.4. See the [native runtime requirements][xla-sys-mosaic] for the
supported plugins.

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

### Calling a Kernel From PyTorch

The [PyTorch example][torch] squares a contiguous vector of 512 `torch.float32` values on a single visible CUDA device.
Call `square(x)` for a new result, `square(x, out=y)` to reuse a disjoint buffer or `square(x, out=x)` to overwrite the
input. The last form imports the storage once. Both pointers must be 256-byte aligned, including the offsets of any
views. The example rejects partial overlap and tensors that require gradients.

Build the shared library from the repository root on Linux. Set `PJRT_PLUGIN_CUDA_13_LIB` to the CUDA 13 PJRT plugin and
expose one compatible device with `CUDA_VISIBLE_DEVICES`. Run the tests in a CUDA-enabled PyTorch environment. PyTorch
and the plugin share one CUDA runtime in this process. Check that PyTorch loads the version pinned by the plugin (CUDA
13.4) before importing the library.

```shell
cargo build --release -p ryft-mosaic --features xla,ryft-pjrt/cuda-13 --example ryft_torch
export RYFT_TORCH_LIBRARY="$PWD/target/release/examples/libryft_torch.so"
python crates/ryft-mosaic/examples/torch/test_square.py
```

Order all prior uses of both tensors on the current PyTorch stream. The wrapper waits for that stream before PJRT
borrows the device pointers. It keeps both owners alive until execution completes and checks that PJRT returned the
requested storage. This synchronous boundary lets PyTorch reuse the buffers immediately on return. The compiled
functions persist across calls. The borrowed buffers live only for the duration of a call.

### Measuring a Kernel

Use the device profiler to measure launches and transfers. To locate a delay inside a single-block program, place
[`trace_event`][authoring] calls around the work. Give each program its own in-bounds, read-write `U64` window with one
count followed by pairs of event IDs and device timestamps. Initialize the count to zero. A count of one past capacity
signals that the window filled and later events were lost. The compiler accepts markers only in an ordinary schedule
with one block per cluster and without pipelined loops or peer transfers. That schedule can use a dynamic grid but
cannot make other explicit choices.

Each marker synchronizes the block. Wait for any asynchronous operations whose completion you want to measure before
emitting the second marker. Remove both markers and the extra parameter for the final timing run.

### Selecting a Native Implementation

`Compiler::native_regions` proposes native implementations of a kernel with a portable `dot` to the XLA kernel tuner.
Pass one name and definition for each tile size that you want to compare, together with the options and the schedule.
`Target::try_from(&facts)` derives the target from the compute capability, shared memory and processor count of the
devices, where `facts` comes from `KernelExecutionFacts::from_target`. It fails if the devices disagree or do not report
their capability.

Hand the regions to `KernelTuner::prepare_contract` with an ordinary XLA reference. Each tile size gets one region per
matrix family, such as `k32 (Tmem)` or `k32 (Warp)`. The tuner checks the results of every admitted region against the
reference before timing it and reports the reason for each rejection. If it rejects every region, the reference wins,
provided that it meets the deployment limits itself. An admitted region that then fails to lower, compile or execute
ends the whole search with an error. With a disk cache, a later process reuses the measurements only for the same
devices, compiler settings and workload.

Calling `native_regions` accepts the accumulation order and rounding of the native instructions. Choose the numerical
agreement in the contract accordingly. An ordinary compilation still uses scalar accumulation unless you select a
family. Settings that you pin stay in place. For example, `Options::with_mma(Mma::Tmem)` restricts the search to tensor
memory, and an explicit launch, stage count or scratch limit applies to every region. To compare several stage counts,
call the function once for each schedule and give the kernels different names.

Every region counts against the candidate limit of the budget, including those that the compiler rejects. Three tile
sizes need a limit of at least ten, counting the reference.

### Exchanging Data Between Devices

For a portable kernel with `#[input(peer = local)]`, `#[input(gather = local)]` or `#[output(peer, ...)]`, use
`KernelStagingContext::stage_peer_kernel` from `ryft::xla` inside a `shard_map`. Pass the peer definition, the matching
manual mesh axis and only the local inputs. Select the Mosaic compiler with `KernelCompilerBinding::new` and
`MosaicGpuCustomCallAdapter`.

XLA moves inputs to each receiving device before Mosaic runs and routes peer outputs after the local call. For a gather,
the first output contains every rank's rows. The remaining outputs are the ones the kernel declares. The kernel sees
only local device buffers. The runtime never passes it a remote pointer, so the same compiler checks apply as for a
kernel on one device.

To access buffers directly on two to eight devices, bind a verified `PeerProtocol` with
`MosaicGpuCustomCallAdapter::bind_peers`. In mesh order, each device reads peer inputs from its predecessor and writes
peer outputs to its successor, wrapping at the ends. A single block can run signals, waits and transfers before and
after the kernel body and at each `ExplicitKernel::exchange`. For a grid of independent blocks, run the body first
without exchange points. The last block to finish performs the remaining steps for its device.

For example, a collective matrix product can send its left input to the next device while multiplying by the local
right input. Write the tile into a peer output and call `kernel.exchange(&[tile], &[tile])?` once. Each rank signals its
successor and waits for its predecessor. The second product then reads the incoming tile directly from local memory.
This uses one output buffer per device. The verifier rules out further writes to that buffer and any transfer step
involving it.

On CUDA systems with multicast memory, `MosaicGpuCustomCallAdapter::bind_multimem_peers` lets a single instruction
store to every device or reduce integers across all devices. XLA allocates the affected outputs in collective memory.
If more than two devices otherwise share only inputs of at most 32 MiB, XLA also places these inputs there, so that
every call can reuse the addresses. Floating-point reductions retain mesh order. To move data with XLA collectives
instead, use [`KernelStagingContext::stage_peer_protocol`][xla-staging].

`bind_peers` and `bind_multimem_peers` also accept devices of several processes if NVLink connects them, as within one
machine. A device can then only access the outputs of the other devices, and the system needs multicast memory. Devices
without a direct connection (e.g., on two machines) need `stage_peer_protocol`.

A protocol can also transfer an input before the first run, directly to an output that the body only uses after its
first exchange point. The following peer kernel gathers the left rows of two devices this way. A second, ordinary kernel
multiplies them by the local right matrix. Keep the product in its own kernel. A peer kernel with an exchange point runs
its body in a single block, and peer kernels cannot use the Tensor Memory Accelerator for transfers.

```rust,no_run
use ryft::kernels::{
    Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule, PeerKernel,
    PeerSignal, PeerStep, PeerWindow,
};
use ryft::mosaic::kernels::gpu::{ExplicitKernel, GpuOperation, Launch, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{KernelCompilerBinding, PeerKernelBinding};
use ryft::{ArrayType, DataType, DeviceMesh};

/// Binds a gather of `[128, 128]` rows per device, and the compiler of `product` for the same program.
fn bind_gather(
    mesh: &DeviceMesh,
    target: Target,
    product: &KernelDefinition<GpuOperation>,
    compiler: KernelCompilerBinding,
) -> Result<(PeerKernelBinding<GpuOperation>, KernelCompilerBinding), Box<dyn std::error::Error>> {
    let rows = ArrayType::new_static(DataType::BF16, [128, 128]);
    let gathered = ArrayType::new_static(DataType::BF16, [256, 128]);
    let parameters = vec![
        KernelParameter::whole_array(rows, KernelParameterAccess::ReadOnly)?,
        KernelParameter::whole_array(gathered, KernelParameterAccess::WriteOnly)?,
    ];
    let operation = KernelCallOperation::new(Grid::empty(), parameters)?;
    let launch = Launch::new(128)?;
    let (definition, choices) =
        ExplicitKernel::trace(operation, launch, |kernel, references, _| kernel.exchange(&[], &[&references[1]]))?;
    let gather = PeerKernel::new(definition, vec![])?;

    let elements = 128 * 128;
    let steps = [0, 1].map(|rank| {
        let source = PeerWindow::new(0, 0);
        let destination = PeerWindow::new(1, rank * elements);
        [
            PeerStep::MulticastStore { source, destination, elements },
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Run,
            PeerStep::Wait { semaphore: 0, count: 2 },
            PeerStep::Run,
        ]
    });
    let protocol = gather.verify_protocol(mesh, [&steps[0], &steps[1]])?;
    let options = Options::default().with_loop_schedule(choices);
    let gather =
        MosaicGpuCustomCallAdapter::bind_multimem_peers(&protocol, target, options, KernelSchedule::default())?;
    let compiler = gather.binding().clone().with_kernel(product, compiler)?;
    Ok((gather, compiler))
}
```

Pass the returned compiler to `CompilationOptions::with_kernel_compiler_binding`.
Inside the `shard_map`, call `gather.stage(&context, &[left])?`. Its first result is the `gathered` array for
`context.call_kernel(&product, &[gathered, right])?`. If the transfers before the first run are long enough, several
blocks share them. A `MulticastStore` then becomes one ordinary store per device, which has the same result and is
faster with many blocks. The compilation report shows the number of blocks as `peer_transfer_blocks`, and
`KernelSchedule::with_persistent_workers` limits it.

## Compiling for Mosaic GPU

The GPU compiler normally maps each parallel grid point to a block or a pair of blocks and traverses sequential grid
axes within it. Use `Launch::new(128)?.with_blocks_per_cluster(6)?` to group three independent pairs. Blocks 0 and 1 run
the first program, 2 and 3 the second, and 4 and 5 the third. Each pair can finish at its own pace. Idle pairs in the
last cluster still join the cluster at startup, at work claims with a dynamic grid and at shutdown.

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
directly and the kernel contains no other atomic operation. An update assigned to a warp role always uses individual
elements and keeps its ordering fences, even when it would otherwise qualify for a pair or bulk transfer. On compute
capability 9.0 or newer, set `Target::with_ptx_version(9, 4)` when both the compiler and the assembler support it.
Mosaic can then use a native `F32` addition that preserves subnormals. The default uses compare-and-swap.

Use `tiles.reduce_sum([row, column], update)` for an initialized `F32` parameter whose sum is only needed after the
kernel completes. Every access to that parameter must be a reduction. The additions can occur in any order, carry no
ordering guarantees for other addresses and may flush subnormals to signed zero. Mosaic can transfer complete, aligned
matrices with a bulk reduction. Other tiles use relaxed element-wise additions, including at clipped edges. Outside the
paired product schedules, `Compiler::report` has a `bulk_reduction[region,instruction]` setting for the update of either
kind that uses a bulk reduction. If aligning its source would exceed the scratch budget, each thread adds its own
elements.

### Selecting Warp Matrix Products

Use `Options::default().with_mma(Mma::Warp)` for a product of two `F16` or two `BF16` matrices with `F32` accumulation.
Either axis of each matrix can contract. The warp reads along that axis using its stride. Choose a whole number of warps
per block, a positive multiple of 16 for the contraction and a positive multiple of 8 for the column count. Each warp
reads its inputs into registers without reserving shared packing buffers. For 1 through 15 rows, the warp repeats input
rows to fill its 16-row fragment and writes only the requested rows. Larger products and explicit `WarpMma` operations
require complete 16-row fragments. A product consumed only by an adjacent addition can write the sum directly after the
contraction.

When an ordinary warp kernel exceeds its shared memory budget, the compiler can read immutable matrices directly from
parameter windows. If a loop still needs too much space, it can split a product sum and its tile reductions into groups
of output columns. Each block repeats the read-only work and updates only its own columns. The compiler tries
successively smaller groups by halving the width while the warp fragments still fit.

Request at least two stages with `#[pipeline(stages = 2)]` or `KernelSchedule::with_pipeline_stages` to overlap the
products of a loop with the copies of its next tiles. On compute capabilities 12.0 and 12.1, the compiler then keeps all
products and sums in registers and adds one warp that only copies. Each remaining warp owns 16 rows. If the products are
wide, several groups of warps divide their columns. The compiler never reduces the requested number of stages to fit a
budget, and it never selects smaller tiles than the kernel does. It uses the first of the following schedules that fits:

1. All tiles arrive whole and the products stay in registers.
2. The loop keeps the ordinary lowering. `schedule_fallback` in `Compiler::report` then gives the shared memory or the
   registers that the first schedule lacks.
3. The products stay in registers and the largest tile arrives in two halves along the contraction. Then
   `schedule_fallback` gives the shared memory that whole tiles and the ordinary lowering lack.

Compilation fails if none of them fits. In that case, request fewer stages or use smaller tiles, because every stage
holds all tiles of an iteration. The register count is an estimate, so [measure the registers](#measuring-registers) of
the assembled kernel.

With the third schedule, the product reads one half after the other and continues with the same sums, so the results are
identical to those of the first one. The halves have one slot less than all stages would need, and `product_order` in
the report gives their number. This requires a tile that stores the first half of the contraction before the second one
and that only the right-hand side input of a single product reads. With two stages and tiles of 32 by 32, the cotangents
of the scores in prompt tree attention need 86,512 instead of 102,760 bytes, and the ordinary lowering does not fit
either. On a DGX Spark, the kernel took 24% to 38% less time than with tiles of 32 by 16 or 16 by 32.

Every thread must be able to compute its elements from its own products. Use pointwise operations, reductions of
complete rows and products as left inputs of other products. For example, a loop cannot transpose a product or reduce
its columns. The body can only write complete rows of tiles that change with the loop counter, so a loop that writes a
whole parameter in every iteration keeps the ordinary lowering. `product_pipeline` in the report is `mma.sync` if the
loop qualifies. Otherwise it gives the first requirement that the loop does not meet.

### Selecting Warpgroup Products on Hopper

Pass `Options::default().with_mma(Mma::Wgmma)` to compile portable products of two `BF16` or two `F16` matrices for
compute capability `9.0`. Each instruction computes 64 rows, so the row count must be a multiple of 64. Request at least
two pipeline stages for a kernel whose only loop multiplies an invariant matrix by a tile, computes each row
independently and multiplies the result by another tile. With 64 or 128 rows, the compiler then keeps the sum in
registers and adds one warp that copies the tiles of later iterations. The loop must not write anything other than
tiles. Padding can replace whole tiles in this schedule. A parameter that ends inside a tile needs a single stage.
Strided tiles of a wider matrix also need `Options::with_tma(true)`. `Compiler::report` has `wgmma` under
`product_pipeline` for this schedule. For any other kernel, the same entry gives the unmet requirement.

Prefer 64 rows in this schedule. Its thread count leaves at most 255 registers per thread for 64 rows, but only 168 for
128 rows. Products of 128 rows with many columns or contracted elements can exceed that limit. `ptxas` then spills
registers to memory and can serialize the WGMMA instructions, which it reports as warning C7512. `product_registers`
in the report compares the estimated registers per thread with the limit and warns if the estimate is close to it or
exceeds it. The estimate was up to about 14 registers too low and 40 too high in measurements, so a kernel within the
limit can still spill. The compiler keeps the schedule in every case and does not run `ptxas`.
[Measure the registers](#measuring-registers) of every product of 128 rows, and of 64 rows if the report warns. The
schedule has only been compiled so far, not run on a device. None of the kernels with 64 rows that were assembled for
compute capability `9.0` spilled.

### Measuring Registers

The compiler produces a Mosaic module, and the CUDA plugin assembles it later. The registers in the compiler report are
therefore estimates. To measure them, set the environment variable `MOSAIC_GPU_DUMP_TO` to an existing directory before
the process starts. No other variable is necessary. The plugin then writes the log of its assembler to a file that ends
in `.ptxas`. If the directory does not exist, the log goes to the standard output instead.

Pass the report and the content of that file to `Compiler::report_assembly`. The result has the measured registers and
spills under `assembled_registers`, next to the estimates. Its `require_applied("assembled_registers")` fails if the
kernel spills or if nothing was measured. A log without readable registers and spills is an error. This works for every
kernel and every `Mma` family.

All kernels have the same function name in these logs, so use one directory per kernel. The result depends on the
version of the assembler, so measure again after an upgrade of the plugin.

### Selecting Tensor Memory for Portable Products

Pass `Options::default().with_mma(Mma::Tmem)` to compile a portable `left.dot::<f32>(right)`. With two `BF16` or two
`F16` inputs, either axis of each matrix can contract. For example, the gradient of the right input of a matrix product
contracts the first axes of `[K, M]` and `[K, N]` to produce `[M, N]`. The compiler packs the inputs in contraction
order without storing a separate transpose. One block can compute 64, 128 or 256 output rows. For 256 rows the block
reuses its accumulator for the second group of 128 rows.

Use default precision, a positive multiple of 16 below 16,384 for `K` and a power of two from 32 through 512 for `N`.
The specialized schedules below require ordinary `[128, K]` and `[K, N]` matrix order and also support `F8E4M3FN`
products with `K` a multiple of 32. Two `BF16` projections feeding the same accumulating product can each use `N = 16`
if the compiler can pipeline them together. They share a 32-column tensor memory load. Compilation fails if the schedule
cannot fit.

The compiler fits the result and the left-hand side input into 512 tensor memory columns alongside explicit allocations.
It can pack the input in shared memory or split the result by output channel. For example, a product with `K = N = 512`
and direct input and output windows can use four products of 128 channels with a 227 KiB shared memory limit.
`Compiler::report` shows the input placement, number of products and channels per product. Splitting reduces input
storage. A full result used by later operations can still require its own shared array.

Like `Mma::Warp`, an ordinary single-block `Mma::Tmem` kernel can split a loop sum and its tile reductions when the
full computation exceeds the shared memory budget. Each group must fit the native product shapes. A split along rows
requires 64 or 128 rows per group and a left input packed in shared memory. The compiler packs immutable inputs directly
from their windows. Sequential products share packing buffers, even when their input shapes differ. If a product's only
use converts it to `BF16` or `F16`, the compiler can round it as it leaves tensor memory and store only the narrower
tile in shared memory. It then retries wider matrix instructions.

For example, a derived attention gradient can assign channels `c` to one block. That block computes `dQ[:, c]`,
`dK[:, c]`, and `dV[:, c]`. It still contracts all channels to compute attention scores and still reduces whole rows for
normalization. Transposing a product before a store moves the split to the product's rows. The contraction order and the
points at which the derivative rounds to `BF16` stay the same.

For these updates, `LoopSchedule::Auto` can split a group of 128 channels into two groups of 64. This lets more blocks
work in parallel, but both blocks compute the scores. The compiler tries the split only if the entire larger grid fits
at one block per streaming multiprocessor and within any persistent worker limit. For example, on a device with 120
multiprocessors, 24 programs can run four groups each. With 40 programs the compiler keeps two groups if they fit in
shared memory. `LoopSchedule::Ordinary` keeps the widest group that fits. Inspect `channel_groups` in `Compiler::report`
for the chosen count and width.

An exclusive `total += left.dot::<f32>(right)` can accumulate directly in tensor memory. When the loop predicate does
not read the sum, the compiler can keep it there across iterations, even if each update takes several products. It can
also keep an unchanged left-hand side input there. Both need enough columns for the other products in the loop to use
separate storage. A loop that never runs returns the initial sum.

A single-block pipeline can also keep a rescaled sum in tensor memory. For example, a loop can multiply an invariant
matrix by a tile, subtract each row's mean, convert the result to `BF16` and multiply by another tile. If each thread
can compute one row independently, the block can start the next projection while computing those means. A second
independent projection can supply values of the same shape to the row operations. Its invariant matrix occupies shared
memory for the duration of the loop chain. Consecutive loops can share the sum if each passes it and its row state
directly to the next.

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

Both two-block schedules match a loop with exactly five products, two running sums and a tile reduction. They require
two stages and a parallel grid. With `BF16` inputs, each projection multiplies an invariant `[128, N]` matrix by the
transpose of a loaded `[128, N]` tile. Element-wise operations on the projections produce two `[128, 128]` tiles.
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

Start with `Options::default()` and `KernelSchedule::new()`. The compiler selects a launch without timing the kernel. A
portable dot uses scalar accumulation by default. To allow tensor memory and its native rounding, select
`options.with_mma(Mma::Tmem)`. This leaves approximate exponentials disabled. Product pipelines can use TMA internally
even if you leave explicit asynchronous copies on their default path.

For eligible loops, `LoopSchedule::Auto` tries the following implementations in order, skipping those excluded by the
work or a launch pin. The dimensions describe the current implementations. Each pair counts blocks per cluster and
threads per block.

| Choice          | Dimensions | Division of Work                                            |
|-----------------|------------|-------------------------------------------------------------|
| `SplitProducts` | 2 × 448    | Both blocks compute part of every product.                  |
| `WholeProducts` | 2 × 128    | Each block executes complete products.                      |
| `SingleBlock`   | 1 × 192    | One block overlaps copies, row operations and products.     |
| `Ordinary`      | Varies     | Keep local matrix instruction selection and copy pipelines. |

The loop's own stage count overrides `KernelSchedule::with_pipeline_stages`. With neither hint, the three product
schedules start with two stages. Ordinary tile loads start with one. An [explicit tensor memory product with
TMA](#asynchronous-copies-and-synchronization) can use up to six under `Auto`. The compiler can try another
implementation if a layout exceeds the target limit or the caller's tighter scratch budget. Invalid requests and failed
synchronization proofs stop compilation.

The compiler never changes the tile sizes of a kernel. For large tensor memory products, measure steps of 64 and 128
along the contracted dimension. On B200, steps of 64 were 7% to 9% faster for most products with 4,096 elements along
it, but 2% slower for an output of 1,024 × 1,024 elements.

For a pointwise kernel, `Auto` uses the largest window that one program writes to choose one, two or four warps. The
window can belong to an output or to a scratch allocation that stages an input. For example, doubling the number of rows
in a grid does not change the launch width if each row still has 128 elements. Each thread can evaluate its own element
from immutable inputs to a separate output. Reused expressions and the source of a bulk store can still need shared
memory.

With compute capability 10.7 and declared PTX 9.4, an explicit product loop with two stages can start the next left
transfer as soon as the tensor cores finish reading that input. The right transfer still waits for the product to
finish. Both transfers must complete before the next product reads that slot. Only host tests have checked this early
release. It has not run on a device.

To require cooperating blocks, pass `LoopSchedule::Products(ProductSchedule::SplitProducts)` to
`Options::with_loop_schedule`. Admission then fails if the compiler cannot split the products. To require only the
dimensions, pass `Launch::new(128)?.with_blocks_per_cluster(2)?` to `Options::with_launch`. This leaves automatic
scheduling free to choose any compatible implementation. In XLA, `KernelCompilerBinding::with_kernel` scopes these
choices to one kernel.

Two blocks can also compute neighboring programs and share the tiles that both of them read. Add
`.with_blocks_per_program(1)?` to a launch with two blocks per cluster. In a loop with at least two pipeline stages,
each block then loads half of a shared tile and sends it to both. This requires an even number of programs along the
last parallel grid axis and does not support tensor memory. If you set persistent workers, their number must be even as
well. The compiler rejects a kernel without a shared tile. The last axis also selects the shared input. For a matrix
product it is the left matrix if this axis selects the output columns, and the right matrix if it selects the rows.

Inspect `Compiler.report(&kernel, &target, &options, &schedule)` before compiling. The `loop_schedule` setting
names the selected implementation or explains the rejection. Check `threads_per_block`, `blocks_per_cluster` and
`blocks_per_program` for the launch. For example, starting a sum at a non-zero value in an otherwise eligible `BF16`
loop can select `whole_products`. Then `schedule_fallback` explains why the compiler skipped `SplitProducts`.

Use `report.require_applied("product_pipeline")?` to check for a specialized schedule. Its report includes the issue
order, placement and resource use. An ignored `product_pipeline` identifies the failed match and its source location.
Automatic and required schedules can generate identical code. Compare tuning keys before timing both.

The [batched product example][batched-example] uses three stages to load `BF16` tiles while the current product
accumulates in `F32` tensor memory. Consecutive row blocks share the same right operand. The example verifies the
bounds of all six products without enumerating any grid points, then checks that the compiler applied the product
loop schedule. It runs without a GPU.

```sh
cargo run -p ryft --no-default-features --features mosaic --example kernels_mosaic_batched
```

The [guided attention example][guided-example] assigns warps to a single block for the forward pass and splits the
gradient products across two blocks. It binds the same schedule separately to a handwritten pullback and one derived
from the tile operations. Run it on the host to check a two-token case and compare the launches and shared memory
requirements at three sequence lengths.

```sh
cargo run -p ryft --features mosaic --example kernels_guided_attention
```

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
`Schedule::single_block`, `Schedule::whole_products` and `Schedule::split_products` build product schedules, which
assign their own warps and copies and reject these choices.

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

For a single-block pipeline, use `SingleBlockProducts::project` and `SingleBlockProducts::update` to select products in
issue order. Use `SingleBlockProducts::copy_ring_at` to reserve the ring at a particular byte offset. For two blocks,
the [schedule tests][schedule-tests] start at `body.only_reduction()?` and follow shared inputs to identify each update.
They assemble both two-block schedules from setup through the final drain. `WholeProductOrder::from_products`,
`SplitProductOrder::from_products` and `MatrixOrder::from_products` provide the corresponding library orders.

With `WholeProducts` the blocks issue independent products. The peer owns both running sums. Use
`WholeProductBlocks::stage_at` to stage an update's input tile at 64 or 128 KiB in the peer's shared memory. Use
`WholeProductBlocks::update_at` to pin a sum to a multiple of its width in the peer's 512 tensor memory columns. The
same columns hold the initial value, every update and the final result. Changing the issue order alone leaves the sums
in place.

With `SplitProducts`, `SplitProductOrder` describes how the four roles interact. Its `Issue` step runs the products,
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
`pins.matrix_warp(12)?` inside `SplitProductPlacement::new` to exchange their roles. Leave the row and reduction warps
in place because their positions determine which tensor memory rows they can read.

Split-product schedules also accept pins for named joins, completion barriers and groups of 128 tensor columns. The
projections occupy two halves of one group. Moving one moves both, along with the scales that reuse those columns. Use
`Schedule::with_projection_slot` to assign the changing input of a projection to one of two equal-sized slots. A
`SplitProductOffset` counts bytes from the start of the pipeline allocation, like the relative bytes of the slots in
`product_placement`. The completion bytes in that setting and the peer inputs of a whole-product schedule instead count
from the start of the block's shared memory. With split copies the projections exchange slots each iteration. A pin
determines the first iteration. You can also choose which input to copy first for streamed projections and when to
publish transformed rows. The compiler checks peer arrivals and buffer lifetimes before emitting the split-product
schedule. An incomplete sequence fails admission at the responsible loop.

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

To specify warp assignments while defining a kernel, pass a `Launch` as the second argument to `ExplicitKernel::trace`
and wrap the work in `kernel.warps(range, || ...)`. The trace returns the definition and an ordinary schedule bound to
that launch, even if all warps do the same work. A conflicting `Options::with_launch` fails admission. Add other choices
to the schedule with the same `with_*` methods.

A role can contain reductions, branches and bounded loops. Every warp evaluates the same predicates. To use a warp index
in a computation, call `kernel.warp_map(1..3, |indices| ...)`. The two selected warps each produce a row of the
`U32[2, 32]` array. Warp 1 fills its row with zeros and warp 2 fills its row with ones.

The selected warps divide reference accesses, atomic tile additions and elementwise atomic updates among themselves.
Their first thread issues scalar atomic additions. The entire block joins after each access. Keep deferred reductions
outside the role and memory operations outside loop predicates.

One warp can issue an asynchronous copy and another can read the scratch tile. For a TMA transfer, the first thread of
the role issues the copy and every thread of the block waits on the transaction barrier. For ordinary copies, the
copying warps share the work and every thread waits for its own groups. Both paths publish the result to the entire
block.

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

By default, the threads load both inputs and pack them for the instruction. With `Options::with_tma(true)`, TMA copies
the inputs of a product directly into that layout. Both must be `F16` or `BF16` matrices that the kernel reads whole or
loads as aligned tiles from read-only parameters, and nothing but such products may use them. `K` and `N` must be
multiples of 16 up to 256. This removes the packing code and the shared copy of each input. For two products with
`K = 32` and `N = 16` that share their left input, it reduces shared memory from 20 to 14 KiB.

Other products keep the packing code, including those in a loop that loads its tiles ahead and those that two
cooperating blocks compute. The `tma` setting of the compiler report is `Ignored` if nothing in the kernel uses TMA,
so `report.require_applied("tma")` turns that fallback into an error. If only some products qualify, the setting is
`Applied` and the report lists `cp.async.bulk.tensor` for each read or load that TMA replaces.

`ExplicitKernel::warp_specialized_pipeline` assigns copies to the last warp. The other warps compute each step after its
waits. The entire block rejoins before consuming the result. Each [tile stream][tile-streams] can supply consecutive
rows, chunks, static blocks or tiles selected at runtime. Use `stream.with_release_delay(1)` to keep a slot for one more
step before the copy warp refills it. Each stream's delay must be less than the number of stages.

For example, given a read-only input of shape `[pages, heads, 64, 32]`, the stream
`TileStream::indexed(&input, &[[page, head]])` supplies one `[64, 32]` tile. Both coordinates are scalar integer
tracers. Entry copies can index several leading axes this way if every candidate tile fits and meets the
[alignment requirements](#asynchronous-copies-and-synchronization). A static slice can restrict the source before
indexing. Coordinates are relative to that slice. Leave TMA disabled for partial transfers.

With `Options::with_tma(true)`, ordinary tile loads can also use two native transfers in a single block. Both read an
entire, read-only parameter through a window with zero padding. If the transfer would exceed the shared memory budget or
the target lacks the instruction, the compiler keeps the ordinary reads.

- A channels-last image load can copy one pixel or a run of pixels within one row. The spatial coordinates already
  include the filter offsets for an `ImageWindows` load. A padded pixel contributes zeros.
- Concatenating four single-use `[1, width]` loads along the row axis can gather the rows directly into `[4, width]`.
  The start column must be the same aligned constant. Row indices can be dynamic, repeated or out of bounds. Larger
  concatenations use groups of four if each group's destination is 128-byte aligned.

### Interpreting GPU Operations

Call `definition.interpret(inputs, maximum_programs)` to check the logical results of a kernel that uses `GpuOperation`.
The interpreter follows the reference, commit and wait rules for tensor memory. A product split between two blocks
computes one logical tile. Compare native floating-point results with a tolerance appropriate to the instruction and
accumulation order. The interpreter rounds eager products to the accumulator type after each native instruction and has
no model of device timing. Sums of `I8` products match exactly, including overflow.

For tensor memory products of `F32` inputs and block-scaled products, the interpreter rounds the sum toward zero once
per instruction. This rule comes from measurements on compute capability 10.0. Products of `F32` inputs match that
device bit for bit. So do dense block-scaled products and 4:8 sparse products of packed `E2M1` inputs unless a partial
sum is subnormal, which can change its last bits. For sparse block-scaled products of `FP8` inputs, each instruction
aligns the 32 retained products with the accumulator and rounds their combined sum.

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

A split-product schedule with both orders supplied can opt out of the dependency proof using the unsafe
`Schedule::without_protocol_verification`. The report then marks `split_product_protocol` as `unverified`. Before
launching it, verify every barrier phase, handoff and reuse of storage, including the final drain. A stale wait can
cause a race or hang the device. Automatic selection never skips this proof.

### Array Operations and Control Flow

`KernelContextExtension::snake_tile_indices` maps a linear program index to a tile in a two-dimensional grid.
Neighboring strips run in opposite directions. A tensor memory product can store its tile directly if the output window
follows the same order. For convolutions, `KernelContextExtension::image_windows` selects a row of channels from a
padded image window using tile loads.

`TmemOperation::MmaSparse` multiplies a compressed matrix by a dense matrix. The inputs can both use `F16` or `BF16`, or
each use either `F8E4M3FN` or `F8E5M2`. Compute capabilities 10.0, 10.1 and 11.0 also support two `I8` inputs. Each
group of four elements in the left input retains two values. Their positions determine which rows of the right input to
read. For instance, selectors `(0, 2)` retain the first and third rows of each group, even when one retained value is
zero. Omitted rows contribute nothing, including when they contain NaNs.

```text
values       [M, K / 2] ──────────────────────────┐
selectors    [M, K / 8] ── format ── copy ── wait ┼── sparse product ── wait ── sum [M, N]
right input  [K, N] ──────────────────────────────┘
```

Use `M = 128` for one block and `M = 256` for two cooperating blocks. A whole metadata allocation needs a positive
multiple of 128 contraction positions. For `K = 64`, for example, use a slice of a larger allocation. The output width
`N` can be any multiple of 16 up to 256, where two blocks have the same additional requirements as in `tmem_matmul`.
Pack two pairs of positions per byte. For a whole allocation, use `format_tmem_sparse_metadata` to arrange the bytes for
`CopySparseMetadata` and `AllocateSparseMetadata { rows: M, contraction: K }` to reserve the destination. The copy
replaces equal or decreasing pairs with `(0, 1)`. With `left_in_tmem`, `MmaSparse` reads the retained values from an
`AllocateInput` reference of shape `[M, K / 2]` instead.

For FP8 inputs, `MmaSparseBlockScaled` also takes `F8E8M0FNU` scale matrices of shapes `[M, K / 64]` and `[N, K / 64]`.
Each scale covers 32 retained values on the left or 64 dense values on the right. The same operation multiplies packed
`E2M1` matrices, stored as `U8` pairs of shapes `[M, K / 4]` and `[N, K / 2]` where `K` is a multiple of 128. The width
of the metadata allocation or slice selects the sparsity format. Each row of the unformatted metadata packs four two-bit
selectors per byte, starting with the low bits.

| Compute capability     | Sparsity | Positions | Bytes per row | Each selector picks                |
|------------------------|----------|-----------|---------------|------------------------------------|
| 10.0, 10.1, 10.3, 11.0 | 4:8      | `K / 2`   | `K / 16`      | One of four adjacent pairs         |
| 10.7                   | 2:4      | `K`       | `K / 8`       | One of four individual elements    |

For example, selectors `(0, 2)` retain elements 0, 1, 4 and 5 of eight in the first format, or elements 0 and 2 of four
in the second. Align the start, width and stride of each metadata slice to 64 positions for 4:8 and 128 for 2:4. Use the
scale types of `MmaNvfp4` with twice as many logical elements per scale. These products cannot read their left matrix
from tensor memory. Commit and wait for each copy before issuing the product. Keep the metadata, scales and accumulator
alive until the product's wait.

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

Converting `F16`, `BF16`, `F32` or `F64` to a signed or unsigned 8-, 32- or 64-bit integer truncates toward zero. Values
outside the destination range, including infinities, saturate at the nearest endpoint. NaNs convert to zero. Converting
a Boolean to `F32` or `F64` gives 1 for `true` and 0 for `false`.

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

Use `options.with_exponential(Exponential::Approximate)` to approximate default-accuracy `F32` exponentials. The
compiler multiplies the input by `log₂(e)` in `F32` and uses the hardware `ex2.approx.ftz.f32` instruction. The
instruction flushes subnormal inputs and results to signed zero. Rounding the scaled input can increase the error for
large magnitudes. The option leaves highest accuracy, other element types and log-sum-exp reductions unchanged. Read
the selected policy with `options.exponential()` or restore ordinary lowering with
`options.with_exponential(Exponential::Default)`.

For paired rows of `exp(x - y)`, `FusedDifferences` scales the operands before subtracting. This can introduce a
non-zero exponent even for equal inputs. Keep both scaled operands finite. `BaseTwoDifferences` can reuse a shift
already in base two, and `Mixed` substitutes a cubic for selected column pairs. See the
[arithmetic policies][exponential] for the range limits and the report settings that distinguish these choices.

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

The compiler can keep single-use arithmetic in registers. For example, `total += left * right` can store only the new
total. When a write could change a tile, the load still takes a snapshot before the write. A consumer such as a sum can
evaluate an expression over the snapshot as it reads each element. Several consumers can also widen the same stored
`BF16` values to `F32` as they read them.

Within a region, ordinary temporaries can share a slot once the last instruction that reads the earlier value has
finished. A deferred expression extends the lifetime of its inputs through the instruction that evaluates it. A loop
keeps its returned values live until it has copied them to the next iteration's carries. Prefetched tiles keep separate
slots because a copy can start before the corresponding load in the loop body.

To read a few runtime values such as sizes or offsets, pass each one as a read-only scalar parameter, or load it from a
read-only parameter as a tile of a single element and reshape it to a scalar. Every thread then loads the value into a
register, and arithmetic on such scalars stays there. A load through `dynamic_index` or of several elements goes through
shared memory instead, which costs a barrier for each operation. The same holds for a scalar parameter that the kernel
also stores unchanged or passes to a loop.

An invalid scalar-to-dimension conversion triggers a device trap. XLA preserves these ordered assertions with a token
chain. The compiler rejects dimension arithmetic requiring other runtime checks before generating native code.

### Asynchronous Copies and Synchronization

Asynchronous copies move complete selections of read-only global windows into private scratch. For a partially masked
window, copy the in-bounds prefix and read the remaining elements with a padded load. Transfers of `F16` and `BF16`
pairs require four-byte alignment. Pad odd-length physical rows to an even width if the next row would be misaligned.

In a single block, use two alternating scratch allocations and set `KernelSchedule::with_buffering_depth` to two to
overlap a tile's computation with the next transfer. Issue both ordinary copies before waiting for the first. Its wait
publishes the first tile while the next transfer still reserves its destination. The default depth of one drains the
previous group before issuing another.

When two blocks run a program together, the first wait drains all outstanding ordinary copies. Each destination stays
reserved until the program waits for its token. When the blocks split a pointwise output, the default depth is two so
the input transfers can overlap. With `Options::with_tma(true)`, one block multicasts the whole parameter to both
scratch allocations. Each block waits for the full transfer on its own barrier. Other pairs in the same cluster use
independent transfers.

The same option lets a pair load replicated scales once. For example, an explicit `TmemOperation::CopyScales` can read a
complete `[192, 8]` tile of right-hand side scales from a read-only parameter. The tile occupies 1,536 consecutive
bytes, so one bulk transfer suffices even though an individual row is only eight bytes. Both blocks pack their local
copies after the transfer. The read must be in the entry region and have no other users.

To overlap tile loads across iterations, set `KernelSchedule::with_pipeline_stages` to at least two. Nested bounded
loops need separate storage for their live tiles and barriers. An explicit asynchronous copy in an inner loop prevents
prefetching in the enclosing loop because both need the same copy queue.

Use an `I64` or `U32` counter, compare it with an unchanged exclusive limit and increment it by one. The first tile can
come from a runtime input if the compiler can prove the counter stays non-negative and every tile fits. For example,
with a `U32` start, a limit of 10 and an iteration bound of 7, a loop starting at 1 visits tiles 1 through 7. Starting
at 5 visits tiles 5 through 9. Starting at 10 or above issues no copies and leaves the counter unchanged. If the limit
is also a runtime value, take the minimum of the `U32` limit and the number of tiles to prove that every tile fits.

Each complete, aligned tile from a read-only parameter can use `cp.async` if the compiler can compute its address from
the future counter, constants, unchanged dimensions and unchanged unsigned scalars bounded by a minimum. The address can
also use an entry in a read-only `U8` table when every possible byte selects an in-bounds tile. A load indexed by the
running sum stays in place. Check `Compiler::report` for the source location of each such load. Each prefetched load
reserves one shared tile per stage, up to eight stages or the maximum trip count, whichever is smaller. With one stage
the compiler leaves all loads in place. Successive loops can reuse shared buffers after the last readers finish and all
copies complete.

When all prefetched tiles are contiguous, the compiler can issue `cp.async.bulk` copies from one thread and wait on a
separate barrier for each stage. A single block keeps ordinary copies if one 16-byte transfer per thread suffices or the
barriers would exceed the scratch budget. Two cooperating blocks need bulk copies for lookahead. Every thread waits for
the transfer of its own block, and the blocks can then meet without draining the other slots. If the barriers do not
fit, the compiler leaves those loads in place or rejects a required ring.

Paired products use bulk copies for every tile. When a table entry can select a tile wholly outside the input, the copy
warp fills that slot with the declared padding. A tile that can straddle the boundary prevents pairing. An independent
calculation such as a mask can run after a matrix product starts and finish before the block waits for its result.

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

To overlap TMA input transfers with an explicit tensor memory product, use `for_loop` over a constant range. Add one
product to the accumulator per iteration. The body can otherwise contain only index arithmetic. With one or two blocks
per cluster, the compiler can copy later tiles while earlier products run. A single wait after the loop replaces the
wait in each iteration. The product that starts the sum before the loop can join the pipeline if it reads the preceding
tiles and computes their indices with the same operations as the loop.

Without a stage hint, `LoopSchedule::Auto` tries up to three stages. For longer contractions it considers up to six if
each slot gets at least two turns, counting any initial product in the pipeline. Each stage holds both tiles, so two
`F16` tiles of shape `[128, 128]` need 64 KiB per stage. If two stages cannot fit, the compiler issues the products in
order. Request one stage to disable overlap. Selecting only a dynamic grid leaves the stage count automatic. With
`LoopSchedule::Ordinary` or other explicit schedules, request at least two stages to enable overlap. The report records
the effective depth under `product_loop[region,instruction]`. If a request cannot apply, this setting explains why.

When a block can process several tiles, the compiler can also overlap the store of one result with the computation of
the next. Look for a launch of 256 threads per block and a second warpgroup in the `product_store` setting. The two
results occupy separate columns in tensor memory. The final store completes before the block releases those columns. For
at least 256 programs, `Auto` can select a dynamic grid to enable this overlap. Look for `dynamic_grid` in the report. A
persistent worker count keeps the assignment of tiles to workers static. So does a launch pin, unless it has 256 threads
per block or selects the stream described below.

To also overlap the copies and products of one tile with the store of the preceding one, pin `Launch::new(192)?` for one
block or `Launch::new(192)?.with_blocks_per_cluster(2)?` for a cluster of two. One warp per block issues the copies, one
warp in the first block issues the products and the first four warps of each block store the results. Each group runs
through the tiles on its own, and completion barriers connect them. With two blocks, the pin rejects a kernel that does
not qualify or a stream that does not fit in shared memory and names the first obstacle. A single block then runs its
programs one after the other, and `schedule_fallback` names the obstacle.

Without a launch or worker constraint, `Auto` or a schedule that only selects a dynamic grid replaces a deferred store
with such a stream for at least 256 programs on compute capability 10.0. The stream must keep the number of stages and
the asynchronous store. With `Auto`, pinning the launch of the stream makes the same choice. Pinning 256 threads per
block keeps the deferred store. If the compiler tries a stream and keeps the deferred store, `schedule_fallback` can
give the reason. Smaller grids need the pin, because the compiler has no measurements between 64 and 256 programs.

In a stream, all products must run in loops that overlap their copies as described above. Every loop must copy tiles of
the same shapes from the same parameters and have the same number of stages. Six stages of 64 contraction elements were
up to 8% faster on a B200 than three stages of 128, whose inputs take the same shared memory, and at most 1% slower.
With one block, loops around the products cannot copy other tiles ahead. The products must add to a single `F32`
accumulator with up to 256 columns that the kernel allocates outside of its loops. The kernel cannot access ranges of
its columns or make another tensor memory allocation. After each loop, one `TmemOperation::Load` must write the result
directly to a complete output tile. The grid cannot have a sequential axis with more than one step. The `product_stream`
setting of the report gives the number of stages. The compiler checks the communication between the groups, but not the
scopes of the waits and only some of the memory fences. Streams have only run on compute capability 10.0.

To replace only some rows of an output tile, pass the converted `TmemOperation::Load` result to `masked_store` right
after the conversion. If the mask is a `[rows, 1]` array broadcast to the tile, each thread writes its own row from
tensor memory and the tile needs no shared memory.

The compiler simulates the recorded transfers, waits, selected scratch reads and barriers. See the [GPU module][gpu] for
the conditions on TMA, loop copies, atomic accumulation and cluster communication.

### Resource Limits and Scheduling

The default limit is 48 KiB of shared memory per block. To request more, set `Target::with_maximum_shared_memory_bytes`
to a capacity that every selected device supports. XLA checks this limit against each device's opt-in capacity before
execution. If PJRT omits that capacity, the limit remains 48 KiB. A smaller scratch budget in the schedule still
applies. The compiler reduces a larger declaration to 227 KiB on compute capabilities 9.0 and 10.0 and to 99 KiB on 12.0
and 12.1. The limit of 12.1 was measured on a GB10 and the others come from NVIDIA's documentation. The compiler knows
no limit for 10.1, 10.3, 10.7 and 11.0, so it relies on the declaration.

`Compiler::report` lists the bytes of each buffer under `shared_buffer`, those of each lifetime under `shared_scope` and
the peak under `shared_bytes`. If the compiler rejects a kernel, each constraint that rejects it on its own has a
`blocker` setting. If no change of the target, launch or schedule that the compiler tries admits the kernel,
`blocker[kernel]` has the first error instead. For example, a tensor memory product that also needs too much shared
memory reports both `blocker[compute_capability]` and `blocker[shared_memory]` for a GB10. If a kernel needs more shared
memory than the GPU has, `blocker[shared_memory]` appears although a larger declaration would not admit it.

Set `Target::with_multiprocessor_count` from the CUDA PJRT `core_count` attribute when available, especially for a GPU
partition. Otherwise, the compiler estimates the count for a whole GPU from its compute capability. If no estimate is
available, the compiler splits updates only as needed to fit in shared memory.

The compiler packs temporary arrays, copy slots and barriers into one dynamic shared memory allocation. It requests
the strictest alignment at the base, so only gaps between buffers count toward the budget alongside their contents.
The [compiler documentation][gpu] describes how source revisions and lowering changes affect cache keys.

A processor can run several blocks at the same time if their shared memory and tensor memory columns fit together. For
a launch with more blocks than processors, compare schedules that use less of both, even if they make a single block
slower. A block that allocates tensor memory inside a loop keeps other blocks from allocating until it ends, so allocate
before the loop if possible.

When comparing schedules, vary the pipeline stages and scratch budgets. Pipeline stages also control warpgroup matrix
products with automatic grouping. A `BF16` product with 32 contracting elements issues two groups of 16. Requesting more
than two stages for that product leaves the generated waits unchanged, so the compiler reports two effective stages. To
vary the launch itself, try `options.with_launch(Launch::new(64)?)`. The compiler still enforces each operation's thread
requirements.

### Verification and Execution

Call `definition.verify()` to obtain a `VerifiedKernel`. Pass it to `Compiler::module` to inspect the MLIR and call
`module.verify()` to check it. Compiling the kernel verifies the MLIR and returns binary source and its exact hash. An
[unsupported operation][diagnostics] can identify the instruction and the source locations of enclosing inline helper
calls.

From a Ryft checkout, run `cargo test -p ryft-mosaic --lib --features xla` to check lowering, serialization and the XLA
adapter without a GPU.

On a machine with an NVIDIA GPU, set `PJRT_PLUGIN_CUDA_13_LIB` or `PJRT_PLUGIN_CUDA_12_LIB` to the path of the matching
PJRT plugin and run the ignored tests by name. They compile kernels natively, execute them and compare the results with
the host interpreter.

```sh
timeout 600 cargo test -p ryft-mosaic --lib --features xla -- --ignored --nocapture --test-threads=1 \
  test_compiler_compile_gpu test_compiler_compile_cluster_gpu test_lowering_wait_tma_out_of_order_gpu
```

Add `test_lowering_wgmma_gpu` on compute capability `9.0` and `test_lowering_nvfp4_gpu` on `12.0` or `12.1`. The kernels
of `test_compiler_compile_failed_assertion_gpu` and `test_lowering_nvfp4_sparse_invalid_metadata_gpu` trap on purpose
and leave the device unusable for the rest of the process, so run each of these tests in a process of its own.

Lowering, MLIR verification and serialization on the host leave device code generation and execution untested, and so
does enabling the `mosaic` feature. A compute capability counts as supported only after the ignored tests launch the
kernels on a device of that capability and reproduce the interpreter's results.

No kernel has run on compute capability `10.3` (B300), so treat tensor memory there as compile-only. Without a device,
the CUDA 13 plugin compiled floating-point and block-scaled products and attention kernels for `sm_103a` with `ptxas`
13.0, 13.2, 13.3 and 13.5. `ptxas` 12.9 accepted the same kernels as PTX 8.8 from that plugin. The CUDA 12 plugin was
not tried. The plugin skips MLIR's target checks for this architecture because of NVIDIA bug 5809460. Modules dumped
from the plugin passed those checks separately in Ryft's own MLIR.

## Further Reading

The [`ryft-kernels`][ryft-kernels] crate and its rustdoc describe how to write, verify and interpret portable kernels
for the Mosaic GPU compiler. The [Mosaic GPU contract][xla-sys-mosaic] describes the native runtime requirements. The
upstream ABI remains experimental.

[authoring]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring/mod.rs
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[exponential]: https://docs.rs/ryft-mosaic/latest/ryft_mosaic/kernels/gpu/enum.Exponential.html
[gpu]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/mod.rs
[guide]: https://platanios.ai/ryft/
[guide-mosaic-gpu]: https://platanios.ai/ryft/kernels/mosaic-gpu.html
[guided-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/guided_attention/main.rs
[native-example]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/native.rs
[pallas]: https://docs.jax.dev/en/latest/pallas/index.html
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[batched-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/mosaic_batched.rs
[schedule-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/mosaic_schedule.rs
[schedule-tests]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/scheduling/explicit.rs
[tile-streams]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#pipelining-a-few-tiles
[tmem]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/tmem.rs
[torch]: https://docs.rs/crate/ryft-mosaic/latest/source/examples/torch/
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
