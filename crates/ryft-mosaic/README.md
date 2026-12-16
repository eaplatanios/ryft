<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic-wordmark.svg"
    alt="ryft-mosaic" width="467">
</p>

---

<p align="center">
  Mosaic kernel loading, compilation, and execution support for Ryft
</p>

---

`ryft-mosaic` lowers verified [Ryft kernels][ryft-kernels] to MLIR bytecode for the
[Mosaic GPU runtime][xla-sys-mosaic]. Its programming model draws on [JAX Pallas][pallas]. The compiler checks the
target, maps array operations to threads and simulates communication between threads and blocks. The Linux CUDA PJRT
plugin compiles the bytecode and launches the kernel. TPU execution is unavailable.

Start by [running a portable kernel](#running-a-kernel-on-cuda). To use GPU-specific operations,
[stage a matrix product](#staging-gpu-operations) and [reuse tensor memory](#reusing-tensor-memory) to sum several
products. The [compilation guide](#compiling-for-mosaic-gpu) describes how the compiler schedules work, synchronizes
transfers and checks resource limits.

## Running a Kernel on CUDA

On Linux with a Hopper or Blackwell GPU, run `cargo add ryft --features mosaic,cuda-13`. Put this example in
`src/main.rs` and run `cargo run`. For CUDA 12, use `mosaic,cuda-12`. See the
[native runtime requirements][xla-sys-mosaic] for the supported plugins.

The kernel squares 1,003 samples in four tiles of 256. The last tile has 235 samples. The load pads the remaining 21
positions with zeros and the masked store writes only the valid results.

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

Change `0..1003` to `0..1025` and run the example again. Four full tiles now cover the first 1,024 samples. Only one
lane in the fifth tile writes a result.

`Session::builder().kernel_compiler(binding)` selects Mosaic for the session. Use
`CompilationOptions::with_kernel_compiler_binding` to select it for a single compilation. `MosaicGpuCustomCallAdapter`
embeds the source in a `mosaic_gpu_v2` call. The CUDA PJRT plugin provides this handler, so the session needs no
additional launcher.

The `mosaic` feature of `ryft` enables XLA integration. When depending on `ryft-mosaic` directly, enable its `xla`
feature for the adapter. The default build supports verification and lowering without a PJRT client.

## Staging GPU Operations

Run `cargo add ryft --features mosaic` to stage this example without a GPU. The `extension = GpuOperation` attribute
lets the kernel use Mosaic GPU operations. Here, the inline helper `multiply` wraps `tmem_matmul` to multiply two `BF16`
matrices. Staging and verification do not require the [hardware needed to execute the product](#reusing-tensor-memory).

```rust
use ryft::mosaic::kernels::gpu::{GpuOperation, tmem_matmul};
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
    definition.verify()?;
    Ok(())
}
```

The result has shape `[128, 32]` and `F32` elements. The helper commits and waits for the multiplication, loads the
result and releases the accumulator before returning. For packed `E2M1` inputs and signed `E4M3` block scales,
`nvfp4_matmul` takes the two inputs, their two scale arrays, an `F32` accumulator and an `F32` tensor scale, in that
order. Both helpers trace inside conditionals and loops. The [GPU target checks][gpu] admit tensor memory only in the
entry region.

With `extension = GpuOperation` the macro generates a definition only. For XLA, import
`ryft::kernels::KernelCallContext` and use `context.call_kernel(&definition, &inputs)` or
`context.call_projected_kernel(&definition, &inputs)` for projected arrays. Build the binding with
`KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>`. Supply derivative rules or a pure fallback
separately. The [portable form](#running-a-kernel-on-cuda) also generates a callable.

### Exchanging Data Between Devices

For a portable kernel with `#[input(peer = local)]`, `#[input(gather = local)]` or `#[output(peer, ...)]`, use
`KernelStagingContext::stage_peer_kernel` from `ryft::xla` inside a `shard_map`. Pass the peer definition, the matching
manual mesh axis and only the local inputs. Select the Mosaic compiler with `KernelCompilerBinding::new` and
`MosaicGpuCustomCallAdapter`.

XLA moves inputs to each receiving device before Mosaic runs. It routes peer outputs after the local call. For a gather
the first result contains every rank's rows, followed by the declared outputs. The local body uses ordinary device
buffers and must pass the same admission checks as a single-device kernel. The runtime does not expose remote pointers
to the kernel.

### Reusing Tensor Memory

Use [`tmem_matmul_sum`][authoring] to compute a fixed series of products in one `F32` accumulator. The two arrays group
the left and right inputs, respectively. The kernel below computes `a × b + c × d`.

```rust
use ryft::kernel;
use ryft::mosaic::kernels::gpu::{GpuOperation, tmem_matmul_sum};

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
```

The helper loads each pair after the previous product commits. On a single block of four warps, the compiler can issue
asynchronous copies for complete, aligned `F16` or `BF16` windows of read-only parameters. A buffering depth of two
keeps both groups in flight until the matrix wait. All warps share the copies by default. Request one to three producer
warps with `KernelSchedule::with_producer_warps` to reserve the last warps for copies while warp zero issues the matrix
instructions. Check the compiler report before relying on a choice.

A longer series increases the staged program size. Consecutive, equally shaped products using these reads alternate two
pairs of input buffers and reuse the same operand storage and completion barrier after each wait. Changes of shape can
require more storage.

For a grid of products, map the row coordinate to the left operand and the column coordinate to the right. With complete
tiles, the compiler can pack a single-use read directly from the input and write the final result directly to the
output. The physical row length must be a multiple of the tile width. The compiler keeps a separate buffer for a clipped
output so it can mask the final store.

For custom work between products, call [`with_tmem_accumulator`][authoring] from an ordinary Rust helper. The following
version accepts previously loaded values as `sum_products(a.load(), b.load(), c.load(), d.load())`.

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
10.1 or 11.0, 128 threads per block and one block per 128 rows in the cluster. The GB10 at compute capability 12.1
rejects this protocol.

For explicit tensor memory operations, allocate in order of nonincreasing physical column count, even after a release.
Include the rounded widths of scale allocations. Repeating the body on a sequential grid requires equal widths. In a
two-block scaled product, use separate left and right scale allocations. Each block packs its own 128 rows of left
scales and the full set of right scales. When the final load goes directly to a complete output tile, each block writes
its own rows. A clipped store needs shared memory for the full result on each block.

## Compiling for Mosaic GPU

The GPU compiler maps each parallel logical grid point to one CUDA thread block or a two-block cluster and traverses
sequential grid axes within it. Threads share the work for each array result and synchronize before consuming one
another's values.

Ordinary dot and reductions use scalar accumulation loops. If a dot feeds only the next addition and both addends have
the same shape, each lane can add its result directly without storing the intermediate matrix in shared memory. The
contraction starts from zero and the addition follows it, preserving the rounding of each step. Exponential supports
default and highest accuracy. The compiler rejects explicit error tolerances.

For a dynamically indexed `BF16` matrix in global memory, a lane can issue its loads together before writing any results
to shared memory. This applies when each lane reads the same number of elements, from two through eight. Other shapes
keep the strided loop.

### Array Operations and Control Flow

Inputs require specialized shapes and dense row-major storage. The numerical subset supports Boolean, `I32`, `U32`,
`I64`, `U64`, `F32` and `F64` values, with operation-specific admission. Arithmetic operand element types must agree.
`F16` and `BF16` storage supports bit-preserving array operations and numeric conversions. The
[paged attention kernel][decoder] uses `BF16` matrix products with explicit `F32` accumulation. The scalar lowering
widens each input before multiplication. It handles four rows directly. `F32` `argmax` returns an `I32` index. It
selects the first NaN when present and otherwise selects the first maximum, treating positive and negative zero as
equal.

Reductions visit each slice in row-major order. An empty list of axes preserves the input bits. A zero-length reduction
returns the operation's identity, except that floating-point mean gives NaN, integer mean gives zero and log-sum-exp
gives negative infinity. Log-sum-exp subtracts the maximum when it is finite. Integer subtraction can saturate. Integer
conversions to `F32` or `F64` round directly to the target precision. Bitcasts require equal element widths.

A window mask follows slices, dynamic indices and batch axes without reading the underlying storage. Selecting a padded
row makes every element of that row invalid, even after the row axis disappears from the view. Masked loads branch
before touching memory. Stores publish only valid lanes. Negative dynamic indices count once from the end of the current
view before clamping. The compiler rejects dynamic indexing into an empty axis, including an axis emptied by a slice. A
pair of width-four stores to a six-element row of an `inout` cache updates exactly that row. Admission checks the
representable range of tile limits and requires unmasked accesses to fit their views.

Bounded loops honor their iteration limit and update their carried arrays simultaneously. When
`VerifiedKernel::counted_loop` proves a unit-step range, the compiler emits `scf.for` and keeps the `I64` index and
uniform index arithmetic in registers. Other loops retain their predicate and bound checks in `scf.while`.

An elementwise sum can update a counted loop's accumulator in place when the old value feeds only that sum and the
result returns only to the same position. A swap snapshots both old values before either update. An array forwarded only
to its original position, such as a query shared by all pages in a split, requires no per-iteration copy.

Checked scalar-to-dimension conversion emits a device trap on invalid input, reported through the native execution
failure path. XLA preserves these ordered assertions with a token chain. Native buffer slots account for the input and
result tokens without interpreting them as arrays. Dimension arithmetic requiring other runtime assertions is rejected
before native construction.

### Asynchronous Copies and Synchronization

Asynchronous copies move complete static selections of read-only global windows into private shared scratch. For
example, two programs can each select a different `F32` row of an array of shape `[2, 67]`. The compiler accepts
matching 4- or 8-byte elements and packs adjacent `F16` or `BF16` pairs into 4-byte transfers. Each pair must start on a
4-byte boundary in every program. A single row of odd length ends with one scalar transfer. For multiple odd-length
rows, pad the physical rows to an even width and mask or zero their padding explicitly. For a partially masked window,
copy the in-bounds prefix and read the remaining elements with a padded load. The same checks apply when several grid
coordinates select a row. For example, `grid(task = cyclic(4, 3))` with `block = [1, 128]` and `index = [task, 0]` lets
four workers copy twelve complete rows. A source with only eleven rows would leave the final worker without a complete
row to copy.

Inside one program, `#[pipeline(8)]` can unroll up to eight tiles using two alternating scratch allocations. To let work
on one tile overlap the next transfer, set `KernelSchedule::with_buffering_depth` to two. The default depth of one
drains the previous group before issuing another. For each asynchronous transfer every thread commits a group, even when
it has no elements to copy. A scalar-only tile requires no hardware group. Each wait completes the oldest groups through
its named token. A block-wide barrier publishes those results while newer groups retain their reservations. Nested
regions, native extensions and cluster publication require a full drain. Portable verification enforces initialization
and reference lifetimes. The compiler simulates recorded transfers, waits, selected scratch reads and barriers.

With `Options::with_tma(true)`, up to two whole-window transfers to distinct scratch allocations can be pending. Each
token has its own completion barrier. Wait in either order and read each destination only after its own wait. The
buffering depth applies to ordinary copy groups. See the [GPU module][gpu] for further constraints on TMA, warpgroup and
cluster communication.

For a parallel sum, `total.atomic_accumulate(value)` in the kernel entry region adds an `F32` scalar to an in-bounds,
naturally aligned global `F32` scalar declared as `inout`. The accumulator must have exclusively atomic accesses. One
thread per logical program issues each addition, even in a two-block cluster. Addition order across programs can vary,
so choose comparisons that account for floating-point rounding.

### Resource Limits and Scheduling

The compiler reports conservative shared-memory requirements for all live source allocations and temporary arrays.
`Target` and `KernelSchedule` constrain these allocations before compilation. Generated shared allocations have explicit
native alignment. The XLA integration admits at most 48 KiB of shared memory per block and checks exact compute
capability, pinned CUDA/PJRT compatibility and the physical argument layout. The adapter also checks that the compiled
source belongs to the supplied kernel definition. The native compilation provider validates the installed PTX assembler
and driver. The source configuration key includes the pinned XLA/JAX revisions, Mosaic serialization versions, and
digests of the GPU lowering and shared kernel analyses. Both digests ignore comments and whitespace between Rust tokens.
Changes to literal contents, including spaces in strings, still count.

The [schedule comparison][schedules] varies pipeline stages and scratch budgets. Mosaic GPU uses the stage count for
warpgroup matrix products and the buffering depth for up to eight outstanding ordinary copy groups. A warpgroup product
with a contraction of 32 elements issues two groups of 16. Requesting more than two stages for that product leaves the
generated waits unchanged, so the compiler reports two effective stages. To vary the launch itself, the comparison also
tries `Target::with_threads_per_block(64)`. The compiler still enforces each operation's thread requirements.

### Verification and Execution

Call `definition.verify()` to obtain a `VerifiedKernel`. Pass it to `Compiler::module` to inspect verified MLIR or
compile it to obtain binary source and its exact hash. An [unsupported operation][diagnostics] can identify the
instruction and the source locations of enclosing inline helper calls.

From a Ryft checkout, run `cargo test -p ryft-mosaic --lib --features xla` to check lowering, serialization and the XLA
adapter without a GPU. The [GPU checks][results] cover native compilation and execution. The
[earlier examples][experimental-kernels] include vector operations, reductions, matrix multiplication and copies.

## Further Reading

The [`ryft-kernels`][ryft-kernels] crate and its rustdoc describe how to write, verify and interpret portable kernels
for the Mosaic GPU compiler. The [Mosaic GPU contract][xla-sys-mosaic] describes the native runtime requirements. The
upstream ABI remains experimental.

[authoring]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring.rs
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[experimental-kernels]:
  https://github.com/eaplatanios/ryft/blob/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/experimental/src/kernels.rs
[gpu]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/mod.rs
[pallas]: https://docs.jax.dev/en/latest/pallas/index.html
[results]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#checking-gpu-results
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[schedules]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#comparing-schedules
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
