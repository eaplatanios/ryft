<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton-wordmark.svg"
    alt="ryft-triton" width="424">
</p>

---

<p align="center">
  A Triton Backend for Ryft Kernels on NVIDIA and AMD GPUs
</p>

---

`ryft-triton` compiles [Ryft kernels][ryft-kernels] for NVIDIA and AMD GPUs. The compiler builds Triton IR (TTIR) with
[`ryft-mlir`][ryft-mlir] and invokes the linked `ryft-xla-sys` C API. It requires neither Python nor JAX Pallas. The
optional `xla` feature of `ryft-triton` adds [`ryft-xla`][ryft-xla] integration.

Start by [compiling a kernel](#native-compiler-and-selection). Check the [supported operations](#supported-contract)
before choosing a target, and see [persistence and deployment](#persistence-and-deployment) to reuse a compiled kernel.

## Native Compiler and Selection

For the CUDA example below, run `cargo add ryft --features triton,cuda-13`. The following features apply to both
`ryft` with `triton` enabled and direct users of `ryft-triton`.

| Feature                | What It Enables                                                                |
|------------------------|--------------------------------------------------------------------------------|
| `cuda`                 | NVIDIA PTX artifacts and the CUDA launcher                                     |
| `rocm`                 | AMD HSA code objects and the ROCm launcher                                     |
| `xla`                  | XLA adapters for the selected backends, on by default only in `ryft`           |
| `cuda-12` or `cuda-13` | `cuda`, `xla`, the matching CUDA PJRT plugin and a CUDA archive on Linux       |
| `rocm-10`              | `rocm`, `xla`, the ROCm PJRT plugin and a ROCm archive on Linux                |

Without either backend you can inspect compiler reports and recorded configurations. To compile without XLA integration,
disable default features on `ryft`, enable `triton` and the desired backends, and supply a compatible native archive
through `RYFT_XLA_SYS_ARCHIVE`. See the [`ryft-xla-sys` README][xla-sys-triton] for supported archives and platforms.

On Linux, `triton,cuda-13,rocm` lets a CUDA 13 build of `ryft` emit both PTX and AMD code objects without an AMD GPU or
ROCm plugin. The CUDA 12 archive also supports both targets. The ROCm archive supports only AMD compilation. The XLA
binding identity stays the same when deploying a cross-compiled kernel with just its target backend enabled.

CPU-only archives report compilation unavailable. GPU archives retain CPU PJRT support. `Compiler::new()` requires no
executable path and does not initialize a GPU runtime. It captures the linked toolchain versions once. A CUDA-enabled
archive can run `ptxas --version` during this step. Configuration queries use the captured versions.

This kernel squares 1,003 samples in tiles of 256. The final tile holds 235 samples. The padded load supplies zeros for
the missing elements and the masked store writes only the valid results.

```rust,no_run
use ryft::kernels::KernelSchedule;
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::{ArrayType, DataType, kernel};

#[kernel]
fn square(
    #[input(data_type = F32, rank = 1)]
    samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]], tile = [256], boundary = masked)]
    squares: &mut Array,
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

The compiler needs the type and shape of the samples. Their values can change on every launch. The two parameters of the
compiled kernel correspond to the input and output buffers. To inspect the target code, use `compiled.artifact()` before
returning from `main`.

For XLA, pass these choices with `ryft::triton::xla::TritonCustomCallAdapter` to `KernelCompilerBinding::new`, then
select the binding through `CompilationOptions::with_kernel_compiler_binding`. To execute the artifact, add the
launcher's provider to the session's `RuntimeExtensions` with `unsafe { ryft::cuda::xla::runtime_provider() }` or
`unsafe { ryft::rocm::xla::runtime_provider() }`. The installer vouches for each submitted kernel and its buffer ABI,
including restored executables, and coordinates graph capture across shared contexts until teardown. `ryft::kernels` has
no Triton or AMD operation family, and the macro-authored portable definition is unchanged.

## Supported Contract

The compiler accepts CUDA compute capabilities `8.0`, `10.0` and `12.1` and ROCm processors `gfx90a` and `gfx942`. The
HIP launcher can also load prebuilt `gfx908` images. The current compiler cannot target that processor.

The table records earlier compiler and hardware qualification. The [GPU adapter checks][results] distinguish
verification of the generated IR from native compilation and numerical execution for the portable kernel suite. ROCm
compilation depends on [which targets the archive supports](#verification-and-examples).

| Target                            | Earlier compiler checks         | Hardware checks                   |
|-----------------------------------|---------------------------------|-----------------------------------|
| CUDA `8.0`                        | PTX, pointer ABI, resources     | No SM80 run                       |
| CUDA `12.1`                       | PTX, pointer ABI, resources     | DGX Spark GB10, driver 580.173.02 |
| ROCm `gfx908`, `gfx90a`, `gfx942` | HSACO and descriptor inspection | No AMD execution                  |

Source revisions are the XLA and JAX revisions pinned by `ryft-xla-sys` (`ryft_xla_sys::XLA_COMMIT` and
`ryft_xla_sys::JAX_COMMIT`) and the Triton revision that this XLA revision selects (`ryft_xla_sys::TRITON_COMMIT`), with
the pinned XLA patches. The CUDA 12 archive uses CUDA 12.9 headers and assembler 12.9.86 for PTX 8.8. The CUDA 13
archive uses CUDA 13.4 headers and assembler 13.0.88 for PTX 9.0. The runtime integration requires the pinned PJRT FFI
contract. TheRock 10.2 uses HIP 7.17 and the native compiler's embedded ROCm device-bitcode revision
`53996464fa8d94b182ac4aaa7dc3a109ab524f45`. See `ryft-rocm` for its exact ABI contract. A full native build with CUDA
configuration disabled has not been qualified.

The portable subset uses static, unsharded, dense row-major `F16`, `BF16`, `F32`, `I32` and `U32` device parameters.
Each logical parameter has a global pointer of the corresponding type. Tiles have at most four axes. AMD kernels admit
one through 64 physical parameters. Intermediate values can also use `I64` and `Boolean` elements. The compiler supports
static parallel and sequential grid axes, conditions and bounded loops with scalar [runtime predicates][loop]. Loops
with a separate termination decision for each batch element are unsupported.

### Array Operations

The compiler supports arithmetic, comparisons, selection, broadcasting, transpose and power-of-two reshapes. A reshape
can also insert or remove singleton axes when other axes need padding. Admission checks each operation's element types
and precision before generating code.

- Division, exponential and reciprocal square root use the target's default `F32` accuracy. Division does not guarantee
  correctly rounded results. Floating-point maximum propagates NaNs and orders negative zero below positive zero. The
  target may canonicalize NaN payloads.
- Elementwise minimum and maximum compare `I32` inputs as signed and `U32` inputs as unsigned. Use matching element
  types for both operands. For example, `route.max(0i32).min(2i32) as u32` clips a signed route to one of three
  tiles. Converting between `I32` and `U32` preserves the bits.
- A sum can explicitly widen `F32` tiles to `F64` and narrow the result back to `F32`. Reductions mask physical padding
  before combining values, even when an exponential has turned padded zeros into ones. A sum over one or more axes
  includes positive zero in its accumulator, including when the tile needs no padding.
- `argmax` on a non-empty `F32` axis returns the first NaN's `I32` index if there is a NaN. Otherwise it returns the
  lowest index of a maximum, treating positive and negative zero as equal. Padding never wins.
- `F16` tiles support masked loads and stores, comparisons, conversions to and from `F32`, sums and maxima. Reductions
  widen to `F32` and narrow once after reducing all requested axes. To keep an `F32` sum, cast the tile to `F32` first.
- Rank-2 matrix products with matching `F16`, `BF16` or `F32` operands accumulate in `F32`. `F32` products use IEEE
  precision. For `F16` and `BF16` the physical inner dimension and output width must each be at least 16. The
  [paged decoder][decoder] multiplies four query rows at a time. The compiler repeats those rows to make a 16-row tile,
  computes the product and selects the four result rows. The extra rows introduce no additional terms in those sums.

### Windows and Copies

A flat block index such as `worker + workers * step` assigns consecutive blocks to parallel workers at each sequential
step. Triton uses the shared mixed-radix tiling proof to check that every grid point addresses a distinct window. Masked
windows allow a partial last block and idle workers in the last step.

Masked loads and stores intersect the explicit mask with the valid part of the window. A dynamic reference index of type
`I32`, `I64` or `U32` selects a position relative to the current view. A negative index adds the axis extent once before
clamping. Tile coordinates are checked separately. An `inout` row of six elements can receive two tile stores of width
four. The second store writes only its first two lanes. Repeated direct stores require a fully parallel grid and
provably disjoint intervals along a common axis of the same view. They must use identical dynamic bindings and be the
only accesses to that mutable parameter.

Private, unaliased dense `F32` scratch windows can live in local values. Every access must use the whole window in the
entry region. A copy from an in-bounds, read-only parameter captures its source at issue and makes the value available
at its matching wait. A static index selecting the only element of a mapped batch axis preserves the source window's
offsets and strides. Hardware overlap is not guaranteed. The maximum alignment is 16 bytes. The sum of logical
allocations rounded up to their requested alignments and the native shared memory requirement must each fit the
schedule's scratch budget.

In an assertion-free, straight-line parallel grid the lowerer can read a slice after a whole write to the same
write-only window. It can also store the old value of a masked swap on a promoted read-write window directly to a
distinct whole write-only window. Both require a workgroup barrier that orders global reads and writes and fail
admission if the archive lacks that operation. Other accesses follow the usual promotion and admission rules.

Zero-element physical parameters, unspecialized scalar prefetch, dynamic array extents, unsupported sharding,
block-scaled dot and backend extensions are rejected. CUDA retains checked-dimension assertions. AMD assertion hostcalls
remain outside the qualified runtime contract.

Batched indexed references use the existing portable transform. Custom derivative, rematerialization, tuning and
distributed composition remain subject to the same canonical verification and target admission. Selecting Triton does
not add a new transform policy or silently select another backend.

### Compilation and Diagnostics

Compilation borrows the typed MLIR module under its context's exclusive guard and lowers a native clone, preserving the
caller's module. Owned native outputs are released after success, failure or cancellation. Artifact and diagnostic
limits bound returned data. The compiler checks for cancellation before and after the synchronous native call. An
in-progress call runs to completion. There is no hard compilation deadline or containment of native aborts, just as
ordinary in-process XLA compilation has no such isolation. Unsupported portable semantics fail admission before
compilation. [Compiler diagnostics][diagnostics] can identify the instruction and the enclosing inline helper calls.
Native failures retain bounded diagnostics.

## Persistence and Deployment

Schema 1 compiler identity includes validated source/toolchain versions, linked compiler capabilities, target
architecture, warp count, pipeline stages, scratch budget and the construction and output limits. The lowering digest
covers the compiler and the shared kernel analyses for private scratch, counted loops and block mappings. Both inputs
ignore comments and whitespace between Rust tokens. Changes to literal contents, including spaces in strings, still
change the digest. It contains no executable hash or subprocess protocol.

The [schedule comparison][schedules] uses the default of two pipeline stages and tries one and three stages. Triton
accepts one through eight stages and rejects explicit buffering depth. The comparison also tries
`Options::with_warp_count(8)` with the default schedule. This option controls the total number of warps. Triton ignores
`KernelSchedule::with_producer_warps`, which requests dedicated copy warps.

The schema stays at 1 until the first release, so records from earlier development builds are rejected by their contents
and must be regenerated, together with any AOT bundle or tuning record that depends on them. Restore checks all limits.
Construction limits are omitted from the tuning key because admission checks them. Native output limits can still cause
compilation to fail, so they distinguish trials. Compiler clones share the cancellation signal, which is excluded from
persisted identity.

Concrete artifacts validate entry symbols, exact pointer arguments, target formats and resources before custom call
construction. XLA includes its runtime and device facts and the custom call adapter's ABI in compatibility checks for
compiler bindings and AOT bundles.

Import `ryft::kernels::KernelCompilerConfiguration` and save the bytes returned by
`compiler.configuration_key(&target, &options, &schedule)?` alongside the serialized `ryft::xla::CompiledKernel`. At
deployment, `Compiler::from_configuration` validates those recorded bytes without querying the linked compiler. Use the
restored compiler to reconstruct the same target, options, and schedule binding for `Session::load_kernel`. The restored
compiler cannot compile new kernels. The deployment still requires the matching PJRT plugin and CUDA or HIP runtime.

Persisted artifacts contain native code. Their digests detect corruption but cannot authenticate the producer.

## Verification and Examples

`crates/experimental/src/kernels/mod.rs` contains shared macro-authored vector addition, sum and matrix multiplication
examples, with independent numerical oracles. The Triton tests use those same definitions, including partial tiles, IEEE
input precision and batching, and check fresh-session executable restoration and compiler-free AOT loading. Run the
following command on a qualified CUDA 13 machine with a GPU-enabled native archive.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::triton:: -- --nocapture --test-threads=1
```

The CUDA test exercises a masked `F16` matrix product and padded reductions. The [ROCm XLA adapter][rocm-adapter]
currently accepts `F32` buffers, so the AMD test runs a masked `F32` vector addition. Both tests reject a bundle binding
for another architecture and compare the reloaded executable's output byte for byte.

Run each command on its matching GPU.

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::precision::test_f16_on_cuda -- --nocapture --test-threads=1
XLA_FLAGS=--xla_gpu_enable_command_buffer= RYFT_PJRT_RUN_ROCM_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,rocm-10 kernels::precision::test_f32_on_rocm -- --nocapture --test-threads=1
```

With both compiler targets in the linked archive, `RYFT_RUN_TRITON_COMPILER_TESTS=1` enables
`kernels::precision::test_f16_compiler` for NVIDIA compute capability `12.1` and AMD `gfx942` without either device.

`cargo test -p ryft-triton --lib --features cuda,rocm,xla` checks typed lowering, admission, compiler identity,
cancellation, adapters and malformed products without a GPU. Set `RYFT_RUN_TRITON_COMPILER_TESTS=1` with an archive
that supports the selected backends to exercise native compilation. Use `--features rocm` for a ROCm archive.
`cargo test -p ryft-rocm --lib` checks actual HSACO metadata and injected ownership failures.
These compiler and ownership checks do not establish AMD hardware execution correctness.

The following tests exercise native compilation on Linux without an AMD device. They require a GPU archive with ROCm
compilation available. With the CUDA 13 archive used for the DGX Spark run, both tests produced `gfx942` artifacts for
kernels that exercise scratch, arithmetic and memory ordering.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 timeout 600 cargo test -p ryft-triton --lib --features cuda-13,rocm -- \
  test_lower_private_scratch_and_arithmetic_native test_lower_read_written_slice_native --nocapture
```

The pinned compiler supports `gfx90a` and `gfx942`. It rejects `gfx908` before native lowering. The direct `ryft-rocm`
launcher still accepts prebuilt `gfx908` images. The following test compiles a masked vector addition for both compiler
targets and a whole-array IEEE dot for `gfx942`. It checks each HSACO artifact through `ryft-rocm` and verifies the
dynamic shared memory supplied by the compiler.

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::triton::test_compiler_on_rocm -- --nocapture
```

The separate `kernels::tuning::test_triton_on_cuda` test uses the existing tuner with schedules of one and two stages
and completed numerical samples. Its timings include host readback and cannot rank different backends.

[decoder]: https://docs.rs/crate/ryft/latest/source/examples/paged_decode/kernels.rs
[diagnostics]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#diagnosing-a-compiler-rejection
[loop]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#using-a-generic-helper-in-a-runtime-loop
[results]: https://github.com/eaplatanios/ryft/blob/main/crates/experimental/README.md#checking-gpu-results
[rocm-adapter]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md#xla-integration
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
