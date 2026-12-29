<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton-wordmark.svg"
    alt="ryft-triton" width="424">
</p>

---

<p align="center">
  Compiling and Running Ryft Kernels using Triton on NVIDIA and AMD GPUs
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-triton"><img
    src="https://img.shields.io/crates/v/ryft-triton.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-triton"><img
    src="https://docs.rs/ryft-triton/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-triton` compiles a verified [Ryft kernel][ryft-kernels] to NVIDIA PTX, a CUDA cubin or an AMD HSA code object
(HSACO). You can [compile without a GPU](#compiling-without-a-gpu) and [load the kernel](#persistence-and-deployment)
on a compatible machine. You can also [run it on a GPU](#compiling-a-kernel) through [`ryft-xla`][ryft-xla].

Ryft builds Triton IR (TTIR) with [`ryft-mlir`][ryft-mlir] and calls the [native Triton compiler][xla-sys-triton]
through the `ryft-xla-sys` C API. Compilation requires neither Python nor JAX Pallas. The `xla` feature adds the
optional XLA integration.

For a step-by-step introduction, read [Triton][guide-triton] in the [Ryft guide][guide].

## Native Compiler and Selection

Choose the [target and operations](#supported-contract) you need, then select a native archive that can generate code
for that target. These features apply to [`ryft`][ryft] with `triton` enabled and to `ryft-triton` directly.

| Feature                | What it enables                                                           |
|------------------------|---------------------------------------------------------------------------|
| `cuda`                 | NVIDIA PTX, cubins, and the CUDA launcher                                 |
| `rocm`                 | AMD HSA code objects and the ROCm launcher                                |
| `xla`                  | XLA adapters for the selected backends, enabled by default only in `ryft` |
| `cuda-12` or `cuda-13` | `cuda`, `xla`, the matching CUDA PJRT plugin, and a CUDA archive on Linux |
| `rocm-10`              | `rocm`, `xla`, the ROCm PJRT plugin, and a ROCm archive on Linux          |

Without `cuda` or `rocm`, you can still inspect compiler reports and recorded configurations. To compile without XLA
integration, disable the default features of `ryft`, enable `triton` and the desired backends, and supply a compatible
native archive through `RYFT_XLA_SYS_ARCHIVE`.

For example, suppose you build kernels for both NVIDIA and AMD on one Linux machine. Enable `triton,cuda-13,rocm` on
`ryft`. The CUDA 13 archive can emit both PTX and AMD code objects, even on a host without an AMD GPU or a ROCm plugin.
The CUDA 12 archive also supports both targets. The ROCm archive supports only AMD compilation. When you deploy the
kernel, you can enable just the target backend without changing the kernel's XLA binding identity.

GPU archives retain CPU PJRT support. A CPU archive reports that native Triton compilation is unavailable. See the
[`ryft-xla-sys` README][xla-sys-triton] for the archive and platform requirements.

`Compiler::new()` requires no executable path and does not initialize a GPU runtime. It captures the linked toolchain
versions once. With a CUDA archive, it can run `ptxas --version` during this step. Subsequent configuration queries
reuse the captured versions.

### Compiling Without a GPU

On Linux, run `cargo add ryft --features triton,cuda-13` in your Rust project. Put the example in `src/main.rs` and run
`cargo run`. The CUDA 13 archive contains the native Triton compiler, so the program needs no GPU.

The kernel squares 1,003 samples in four tiles of 256. The final tile holds 235 samples. The load pads the remaining 21
positions with zeros, and the masked store writes only the 235 valid results. The program specifies compute capability
`12.1` directly, so it can compile the kernel using only the type and shape of `samples`, without opening a device or
allocating the sample vector.

```rust,no_run
use ryft::kernels::KernelSchedule;
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::{ArrayType, DataType, kernel};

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
    let samples = ArrayType::new_static(DataType::F32, [1003]);
    let definition = square::definition(&samples)?;
    let verified = definition.verify()?;
    let compiler = Compiler::new();
    let target = Target::Cuda { major: 12, minor: 1 };
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let compiled = verified.compile(&compiler, &target, &options, &schedule)?;
    assert_eq!(compiled.parameter_types().len(), 2);
    Ok(())
}
```

The assertion checks for two buffers because the compiler records the buffer types of both the `samples` input
and the `squares` output in launch order. The compiled kernel owns the artifact. Inspect the generated code with
`compiled.artifact()`. The sample values can change on every launch. This example checks compilation only and never
runs `square` on a device.

Defining and verifying the kernel needs no native compiler. Before you choose a target, `verify` checks that every tile
respects the array boundaries and that the four programs write all 1,003 outputs without overlapping. `verified.compile`
is the only call in the program that needs a compiler-enabled archive. It lowers the kernel to TTIR in Rust and then
calls the native Triton compiler. With a CPU archive, or without the `cuda` feature for a CUDA target, it returns
`Error::Unavailable` instead of an artifact.

### Compiling a Kernel

On Linux with a [supported NVIDIA GPU](#supported-contract), use the same dependency and replace `src/main.rs` with the
program below. It keeps the `square` kernel and runs it through an XLA session on the first CUDA device.

```rust,no_run
use ryft::cuda::xla::DeviceExtension;
use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule};
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::triton::xla::TritonCustomCallAdapter;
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
        Compiler::new(),
        Target::Cuda { major: capability.major(), minor: capability.minor() },
        Options::default(),
        KernelSchedule::default(),
        TritonCustomCallAdapter,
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

`square(&samples)` runs the reference interpreter on a host `Array`. `session.place` copies the samples to the first
available CUDA device. The example uses that device's compute capability to select the Triton target. Calling
`square(&input)` on the resulting `ryft::xla::Array` compiles the kernel with Triton and runs it on the GPU.
`copy_to_host` waits for the result and copies it back so the assertion can compare all 1,003 values.

Change `0..1003` to `0..1024` and run the example again. The grid still has four tiles, but every position in the last
tile now holds a sample. The same masked store writes all 256 results in that tile.

### Selecting Triton for XLA

`KernelCompilerBinding::new` pairs the Triton compiler, target, options and schedule with `TritonCustomCallAdapter`,
which embeds the generated code in an XLA custom call. The last argument, `maximum_programs`, limits the verifier's
work. `Session::builder().kernel_compiler(binding)` selects Triton for the session. Use
`CompilationOptions::with_kernel_compiler_binding` to override that choice for a single compilation.

Ryft automatically supplies the [CUDA][cuda-adapter] or [ROCm][rocm-adapter] launcher for kernels compiled with this
binding. To target AMD, enable `triton,rocm-10` and select `Platform::Rocm`. Replace the CUDA capability query and
`Target::Cuda` with a `Target::Rocm` for your GPU's architecture, as in the [ROCm session example][rocm-adapter].

Handwritten native calls, custom lowering rules and executables restored from bytes require an explicit provider in
`RuntimeExtensions`. Only install one if you control every submitted kernel and its buffer ABI. Keep external resources
alive until device work finishes, even after an error. Coordinate all users of shared contexts to exclude graph capture
during launch and cleanup, including session teardown.

## Supported Contract

`ryft-triton` supports CUDA compute capabilities `8.0`, `9.0`, `10.0`, `10.3`, `11.0`, `12.0` and `12.1`, and ROCm
processors `gfx90a` and `gfx942`. Compute capability `11.0` requires the CUDA 13 archive and plugin. The HIP launcher
can also load prebuilt `gfx908` images, but the compiler rejects that target before native lowering.

The [GPU adapter checks][results] distinguish IR verification, native compilation and execution against numerical
references. The table summarizes earlier results, including inspection of `gfx908` code objects. See [Verification and
Examples](#verification-and-examples) for the commands and their hardware requirements.

| Target                            | Earlier compiler checks         | Hardware checks                   |
|-----------------------------------|---------------------------------|-----------------------------------|
| CUDA `8.0`                        | PTX, pointer ABI, resources     | No SM80 run                       |
| CUDA `10.0`                       | PTX and cubin atomic updates    | B200, driver 595.91.07            |
| CUDA `12.1`                       | PTX, pointer ABI, resources     | DGX Spark GB10, driver 580.173.02 |
| ROCm `gfx908`, `gfx90a`, `gfx942` | HSACO and descriptor inspection | No AMD execution                  |

### Native Toolchain

`ryft-xla-sys` pins the XLA and JAX revisions in `ryft_xla_sys::XLA_COMMIT` and `ryft_xla_sys::JAX_COMMIT`.
`ryft_xla_sys::TRITON_COMMIT` records the Triton revision that XLA selects. The build applies Ryft's XLA patches,
and the runtime requires the pinned PJRT FFI contract.

The CUDA 12 archive uses CUDA 12.9 headers and assembler 12.9.86 for PTX 8.8. The CUDA 13 archive uses CUDA 13.4 headers
and assembler 13.0.88, 13.2.51 or 13.4.92 for PTX 9.0.

For `BF16` and `F16` products with at least 64 rows after padding, the compiler requests accelerated instructions on
compute capabilities `9.0`, `10.0`, `10.3` and `11.0`. The `ryft-xla-sys` archive must accept the `a` suffix so LLVM
can lower Triton's warp group or tensor memory instructions. The resulting artifact requires an exact device
match. For example, a product compiled for `10.3` targets `sm_103a`. Other kernels retain the plain target.

With assembler 13.4.92 and compute capability 9.0 or newer, strict `F32` atomic additions use PTX 9.4 to preserve
subnormal operands and results. Put that version of `ptxas` on `PATH` when compiling. Ryft assembles just those kernels
into cubins for the requested architecture. The standard adapter can then load them on a compatible driver even if its
JIT cannot parse PTX 9.4. Deployment needs no assembler. Older qualified toolchains and targets use compare-and-swap
and keep the original PTX version.

TheRock 10.2 uses HIP 7.17. The native compiler embeds ROCm device bitcode at
revision `53996464fa8d94b182ac4aaa7dc3a109ab524f45`. See the [native source contract in `ryft-rocm`][rocm-contract]
for the exact ABI. A full native build with CUDA disabled has yet to be qualified.

### Parameters and Control Flow

The compiler accepts static, unsharded device arrays in dense row-major order with `F16`, `BF16`, `F32`, `I32`, `I64`,
or `U32` elements. Each logical parameter corresponds to a global pointer of the same element type. Tiles have at most
four axes. AMD kernels accept between 1 and 64 physical parameters. Intermediate values can also use Boolean elements.

CUDA kernels require every pointer to be aligned to 16 bytes so Triton can vectorize loads and stores. When passing a
slice of an allocation, check the start of the slice. For example, advancing an aligned `F32` pointer by four elements
preserves its alignment. Advancing by one element fails launch validation, even when the module is already loaded. The
ROCm launcher does not check for 16-byte alignment, so Triton omits that assumption for AMD kernels.

The compiler supports static parallel and sequential grid axes, conditionals and bounded loops with scalar
[runtime predicates][loop]. It rejects loops with a separate termination decision for each batch element.

### Array Operations

The compiler supports the elementwise operations in the following table, comparisons, selection, broadcasting,
transpose, slices, concatenation and power-of-two reshapes. A reshape can also insert or remove singleton axes when
other axes need padding. Before generating code, the compiler checks each operation's element types and precision.
Integers are `I32`, `I64` and `U32`. `Abs` is defined only for signed element types.

| Element Types | Operations |
| --- | --- |
| `F32` and integers | `Min`, `Max`, `Clamp`, `Sign`, `Neg`, `Abs`, `Add`, `Sub`, `Mul`, `Div`, `Rem` |
| `F32` | `Sqrt`, `Rsqrt`, `Exp`, `Logistic`, `Floor`, `Ceil`, `Round` |
| `F32` on ROCm only | `ExpM1`, `Log`, `Ln1p`, `LogAddExp` |
| Integers | `SaturatingSub`, `Shift`, `CountLeadingZeros` |
| Integers and Boolean | `Not`, `And`, `Or`, `Xor` |

- `value.stop_gradient()` treats the tile as a constant during differentiation. Triton reuses the tile without emitting
  an instruction.
- Division, `Exp`, `Rsqrt` and the functions derived from exponentials and logarithms use the target's default `F32`
  accuracy, so their last bits can differ from the host interpreter. Division does not guarantee correctly rounded
  results. `Sqrt` is correctly rounded and also accepts the highest accuracy. The compiler rejects every error
  tolerance.
- `Pow`, `Sin`, `Cos`, `Tan`, `Tanh`, `Atan2` and `Erf` are unavailable on both targets. CUDA also lacks the functions
  in the ROCm row. They need a device math library, which the native compiler does not link.
- Floating-point minimum and maximum propagate NaNs and order negative zero below positive zero. The target may
  canonicalize NaN payloads. A floating-point remainder is exact and keeps the sign of the dividend.
- Integer operations compare and divide `I32` and `I64` inputs as signed and `U32` inputs as unsigned. Use matching
  element types for both inputs. For example, `route.maximum(0i32).minimum(2i32) as u32` clips a signed route to one of
  three tiles. Converting between `I32` and `U32` preserves the bits.
- Integer edge cases match the host interpreter. Division by zero returns a quotient with all bits set and a remainder
  equal to the dividend. Dividing the signed minimum by -1 wraps. Shifting by at least the bit width returns zero, or
  copies of the most significant bit for an arithmetic right shift. The number of leading zeros of zero is the bit
  width.
- A slice or concatenation of numeric tiles moves elements between threads through shared memory, which counts toward
  the kernel's shared memory requirement. A slice that starts at the origin and keeps the padded shape moves nothing.
- A sum can explicitly widen `F32` tiles to `F64` and narrow the result back to `F32`. Reductions mask physical padding
  before combining values, even when an exponential has turned padded zeros into ones. A sum over one or more axes
  includes positive zero in its accumulator even when the tile needs no padding.
- On a non-empty `F32` axis, `argmax` returns the `I32` index of the first NaN. If the axis has no NaNs, it returns the
  lowest index of a maximum, treating positive and negative zero as equal. Padding never wins.
- `F16` tiles support masked loads and stores, comparisons, conversions to and from `F32`, sums and maxima. Reductions
  widen to `F32` and narrow once after reducing all requested axes. To keep an `F32` sum, cast the tile to `F32` first.
- Converting a Boolean tile to `F32` gives 1 for `true` and 0 for `false`.
- Rank-2 matrix products with matching `F16`, `BF16` or `F32` inputs accumulate in `F32`. Each input can contract either
  axis, as in the products that differentiating a matrix multiplication creates. The compiler transposes inputs where
  needed. `F32` products use IEEE precision. For `F16` and `BF16`, the physical extent of the contracting dimension and
  the output width must each be at least 16. The [paged decoder][decoder] multiplies four query rows at a time. The
  compiler repeats those rows to make a 16-row tile, computes the product and selects the four result rows. The extra
  rows contribute nothing to those sums.

### Windows and Copies

A flat block index such as `worker + workers * step` assigns consecutive blocks to parallel workers at each sequential
step. Triton uses the shared mixed-radix tiling proof to check that every grid point addresses a distinct window. Masked
windows allow a partial last block and idle workers in the last step.

Masked loads and stores intersect the explicit mask with the valid part of the window. A dynamic reference index of type
`I32`, `I64` or `U32` selects a position relative to the current view. A negative index adds the axis extent once before
clamping. Tile coordinates are checked separately. For example, an `inout` row of six elements can receive two tile
stores of width four. The second store writes only its first two elements.

One program can read and replace tiles of the same window, including inside a bounded loop. Different threads can
own the same element at successive accesses. Triton inserts workgroup barriers between potentially dependent accesses,
including across loop iterations. Direct stores to disjoint intervals along one axis of a common view need no barrier
when the grid is parallel and the parameter has no other accesses.

For overlapping tiles, `atomic_accumulate` adds each valid element once. Both targets support whole, masked and tiled
atomic additions to `I32`, `I64` and `U32` parameters. CUDA supports the same updates to `F32` parameters. Triton
preserves subnormal operands and results with a native addition on [supported CUDA toolchains](#native-toolchain) and
compare-and-swap elsewhere. On CUDA, each thread retries only its own failed comparisons. On ROCm, strict `F32` updates
require a rank-0 window. Triton can guard a scalar compare-and-swap with the mask, but a tensor compare-and-swap would
also access inactive elements, including elements that already succeeded.

Successive additions use workgroup barriers to preserve program order across threads, including across loop iterations.
These barriers require a native archive with TritonGPU support. A runtime dimension check must have no path to a
subsequent barrier.

Use `reduce_sum` when an `F32` read-write parameter receives only reductions, the order of additions is immaterial and
subnormals may flush to zero. Triton uses native relaxed additions without workgroup barriers.

The [CUDA XLA adapter][cuda-adapter] supports the read-write aliases that these updates require.
The [ROCm XLA adapter][rocm-adapter] rejects read-write parameters.

Triton can keep private, unaliased, dense `F32` scratch windows in local values. Each access must use a whole window in
the entry region. A copy from a read-only parameter must stay within bounds. It captures the source when issued and
makes the value available at the matching wait. A static index selecting the only element of a mapped batch axis
preserves the source window's offsets and strides. The hardware may execute the copy and computation serially.

Scratch alignment is limited to 16 bytes. The compiler rounds each logical allocation up to its requested alignment.
Both the sum of these rounded sizes and the native shared memory requirement must fit the schedule's scratch budget.

Triton can keep a whole mutable window in a local value across loop iterations. A load used only for an elementwise
update of the same window needs no extra synchronization. When the loaded value feeds another output, a reduction
or control flow, a workgroup barrier orders the loads before the window is overwritten. Exchanges that return their
old value and additive updates require whole windows.

The compiler rejects physical parameters with zero elements, unspecialized scalar prefetch, dynamic array extents,
unsupported sharding, block-scaled dot products and backend extensions. CUDA retains assertions for checked dimensions.
AMD assertion hostcalls remain outside the qualified runtime contract.

Batched indexed references use the portable transform. Custom derivatives, rematerialization, tuning and distributed
composition follow the same verification and target checks. Selecting Triton preserves the transform policy and never
silently switches to another backend.

### Compilation and Diagnostics

Ryft checks portable kernel semantics before calling Triton. [Compiler diagnostics][diagnostics] can identify the
failing instruction and the enclosing inline helper calls.

Ryft borrows the typed MLIR module under an exclusive guard on its context. Triton lowers a clone, leaving the caller's
module intact. Ryft limits the size of the returned artifact and diagnostics and releases the native outputs on success,
failure or cancellation.

Ryft checks for cancellation before and after the native call, before assembly and before returning the kernel. A call
already in progress runs to completion. As with ordinary XLA compilation in the same process, there is no hard deadline
and a native abort terminates the host process.

## Persistence and Deployment

For repeated runs on the same machine, use the [disk cache](#reusing-a-local-build). To deploy a kernel without the
compiler that built it, [save the configuration and kernel together](#loading-a-compiled-kernel).

### What Identifies a Build

The compiler configuration records the validated source and toolchain versions, linked compiler capabilities, target
architecture, warp count, pipeline stages, scratch budget, construction limits and output limits. The lowering digest
covers the compiler and the shared kernel analyses for private scratch, counted loops and block mappings. In both cases
it ignores comments and whitespace between Rust tokens. Changes to literal contents, including spaces in strings, still
change the digest. The configuration contains no executable hash or subprocess protocol.

Triton accepts one to eight pipeline stages and defaults to two. It rejects an explicit buffering depth and ignores
`KernelSchedule::with_producer_warps`, which requests dedicated copy warps. The [schedule comparison][schedules] tries
one and three stages alongside the default. It also tries `Options::default().with_warp_count(8)?` with the default
schedule to request eight warps per program instead of four.

When `VerifiedKernel::loop_bounds` proves the trip count, the compiler emits `scf.for` and leaves the pipeline depth
to the kernel schedule. Use `#[pipeline(stages = 3)]` next to `#[bound(64)]` to set `tt.num_stages` on a single loop.
An explicit count can make loads eligible for pipelining even when they do not feed a dot product. The tuning key
therefore distinguishes an explicit hint from an equal kernel default. The report marks a forwarded hint as `Applied`
even if Triton finds no loads to move. Other predicates keep `scf.while` and report any hint as `Ignored`.

The schema stays at version 1 until the first release. Restoration checks the contents of each record, including all
limits. Regenerate incompatible records from earlier builds along with any ahead-of-time (AOT) bundles and tuning
records that depend on them.

The tuning key omits construction limits because the compiler enforces them during admission. Native output limits can
still cause compilation to fail, so they distinguish trials. Compiler clones share a cancellation signal. It has no
effect on the persisted identity.

Before constructing a custom call, Ryft validates the artifact's entry symbol, pointer arguments, target format and
resource requirements. When checking compiler bindings and AOT bundles, XLA also checks the runtime, device properties
and custom call adapter's ABI.

### Loading a Compiled Kernel

To save a configuration, import `ryft::kernels::KernelCompilerConfiguration` and store the bytes returned by
`compiler.configuration_key(&target, &options, &schedule)?` alongside the serialized `ryft::xla::CompiledKernel`.

At deployment, `Compiler::from_configuration` validates those bytes without querying the linked compiler. Use it with
the original target, options and schedule to reconstruct the binding for `Session::load_kernel`. The restored compiler
cannot compile new kernels. Deployment still requires the matching PJRT plugin and CUDA or HIP runtime.

`Session::load_kernel` can use the private launcher on the original `CompiledKernel`. Serialization drops that launcher.
For a restored kernel, explicitly install `ryft::cuda::xla::runtime_provider` or `ryft::rocm::xla::runtime_provider` in
the receiving session. Only import serialized kernels from trusted sources. Their digests detect corruption but cannot
authenticate the producer.

### Reusing a Local Build

For repeated local runs, configure the session with `Session::builder().disk_cache(cache)`. On Unix, Ryft authenticates
the compiled Triton kernel and the enclosing XLA executable separately. A fresh process with the same private key and a
compatible compiler binding can reuse both. The live binding supplies the launcher. A recorded compiler configuration
can serve a kernel cache hit, but a miss requires a compiler that can build the kernel.

## Verification and Examples

Run the following commands from the root of a Ryft checkout. The integration tests in `ryft-experimental` use the
`#[kernel]` definitions for vector addition, summation and matrix multiplication in
`crates/experimental/src/kernels/mod.rs`. They compare the outputs with independent numerical references.

### Host Checks

Both commands run without a GPU. The first checks typed lowering, admission, compiler identity, cancellation, adapters
and rejection of malformed artifacts. The second checks HSACO metadata and simulates resource ownership failures.

```sh
cargo test -p ryft-triton --lib --features cuda,rocm,xla
cargo test -p ryft-rocm --lib
```

### Native Compilation

Set `RYFT_RUN_TRITON_COMPILER_TESTS=1` to test an archive that supports the selected backends. On Linux, the following
tests use the CUDA 13 archive to compile for both NVIDIA and AMD without running the kernels. They cover private
scratch, memory ordering and the array operations that need a specific native form. Both tests produced `gfx942`
artifacts on the DGX Spark before the first test covered those array operations. The first test has since produced
them on a B200 node.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 timeout 600 cargo test -p ryft-triton --lib --features cuda-13,rocm -- \
  test_lower_private_scratch_and_arithmetic_native test_lower_read_written_slice_native --nocapture
```

To run these two tests with a ROCm archive, set `RYFT_XLA_SYS_ARCHIVE` to its path and replace `--features cuda-13,rocm`
with `--features rocm`. Compiling code objects and inspecting their metadata does not verify execution on AMD hardware.

To check accelerated matrix products, leave `DISABLE_MMA_V3` and `DISABLE_MMA_V5` unset and compile a 128 × 128
`BF16` product. The test checks the PTX targets and looks for `wgmma.mma_async` on `sm_90a` and `tcgen05.mma` on
`sm_100a`, `sm_103a` and, with the `cuda-13` feature, `sm_110a`.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 timeout 600 cargo test -p ryft-triton --lib --features cuda-13 -- \
  test_lower_accelerated_dot
```

The following test compiles a masked vector addition for `gfx90a` and `gfx942` and a whole-array IEEE dot product for
`gfx942`. It validates each HSACO artifact with `ryft-rocm` and checks how much dynamic shared memory it needs.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::triton::test_compiler_on_rocm -- --nocapture
```

With both compiler targets available, `RYFT_RUN_TRITON_COMPILER_TESTS=1` also enables
`kernels::precision::test_f16_compiler` for CUDA compute capability `12.1` and AMD `gfx942` without either device.

### GPU Execution

On a CUDA 13 machine with a compatible GPU and native archive, run the Triton integration tests. They cover partial
tiles, IEEE input precision and batching. They also restore an executable in a fresh session and load an AOT bundle
without invoking the compiler.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::triton:: -- --nocapture --test-threads=1
```

The CUDA precision test exercises a masked `F16` matrix product and padded reductions. This test and its ROCm
counterpart reject a bundle binding for the wrong architecture and compare the reloaded executable's output byte for
byte with the original result.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::precision::test_f16_on_cuda -- --nocapture --test-threads=1
```

The adapter tests execute the array operations from the native compilation test on values such as signed zeros, NaNs,
infinities, rounding ties and out-of-range shift amounts, and compare the results with the host interpreter. They passed
on a B200.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 RYFT_TEST_EXECUTION_PLATFORM=cuda-13 timeout 600 cargo test -p ryft-triton --lib \
  --features cuda-13 -- test_triton_custom_call_adapter_executes --nocapture --test-threads=1
```

The [ROCm XLA adapter][rocm-adapter] accepts only `F32` buffers, so the AMD test adds two masked `F32` vectors.

```sh
XLA_FLAGS=--xla_gpu_enable_command_buffer= RYFT_PJRT_RUN_ROCM_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,rocm-10 kernels::precision::test_f32_on_rocm -- --nocapture --test-threads=1
```

The separate `kernels::tuning::test_triton_on_cuda` test compares schedules with one and two stages. It waits for each
numerical result and includes host readback in its timings. Those timings cannot rank different backends.

[cuda-adapter]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#xla-integration
[decoder]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[loop]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#using-a-generic-helper-in-a-runtime-loop
[guide]: https://platanios.ai/ryft/
[guide-triton]: https://platanios.ai/ryft/kernels/triton.html
[results]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#checking-gpu-results
[rocm-adapter]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md#xla-integration
[rocm-contract]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md#native-source-contract
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[ryft-mlir]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[schedules]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#comparing-schedules
[xla-sys-triton]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#native-triton-compiler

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
