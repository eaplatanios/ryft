<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton-wordmark.svg"
      alt="ryft-triton" width="424">
  </picture>
</h1>

Direct Triton compilation of verified Ryft kernels. The adapter constructs typed TTIR through `ryft-mlir` and invokes
the linked `ryft-xla-sys` C ABI. It has no dependency on Python or JAX Pallas lowering, and it depends on `ryft-xla`
only through its optional `xla` feature.
NVIDIA artifacts use the existing `ryft-cuda` launcher; AMD artifacts use the concrete `ryft-rocm` HIP launcher.

## Supported contract

The table records earlier compiler and hardware qualification. The upgraded OpenXLA archives still require
qualification on these targets.

| Target | Compiler qualification | Hardware qualification |
| --- | --- | --- |
| CUDA `8.0` | PTX entry, pointer ABI, resources and native compiler tests | Not executed on SM80 |
| CUDA `12.1` | PTX entry, pointer ABI, resources and native compiler tests | DGX Spark GB10, driver 580.173.02 |
| ROCm `gfx908`, `gfx90a`, `gfx942` | Vector/dot HSACO and descriptor inspection | No AMD machine available |

Source revisions are the XLA and JAX revisions pinned by `ryft-xla-sys` (`ryft_xla_sys::XLA_COMMIT` and
`ryft_xla_sys::JAX_COMMIT`) and the Triton revision that this XLA revision selects (`ryft_xla_sys::TRITON_COMMIT`),
with the pinned XLA patches. The CUDA 12 archive uses CUDA 12.9 headers and assembler 12.9.86 for PTX 8.8. The CUDA 13
archive uses CUDA 13.4 headers and assembler 13.0.88 for PTX 9.0. The runtime integration requires the pinned PJRT FFI
contract. TheRock 10.2 uses HIP 7.17 and the native compiler's embedded ROCm device-bitcode revision
`53996464fa8d94b182ac4aaa7dc3a109ab524f45`; see `ryft-rocm` for its
exact ABI contract. A full native build with CUDA configuration disabled has not been qualified.

The initial portable subset uses static, unsharded, dense row-major F32 device parameters, one global pointer per
logical parameter, and at most four axes per tile. AMD kernels admit one through 64 physical parameters. Immutable
intermediates may also use I64 and Boolean values. F32 tiles can be widened to F64 for sum reductions and narrowed
back to F32. The exponential uses default F32 accuracy. Reductions replace padding with zero after the exponential.
The lowerer supports masked loads/stores, indexed and tiled references, arithmetic, comparisons, selection,
broadcasting, transpose, power-of-two reshape, IEEE FP32 matrix multiplication, static parallel
grids and bounded control flow. Physical power-of-two padding is masked before reductions and contractions.

Private, unaliased scratch windows of the same dense F32 device type can live in local values. Every access must
use the whole window in the entry region. A copy from an in-bounds read-only parameter captures its source at issue
and makes the value available at its matching wait. Hardware overlap is not guaranteed. The maximum alignment is
16 bytes. The sum of the logical allocations rounded up to their requested alignments and the native shared memory
requirement must each fit the schedule's scratch budget.

In an assertion-free, straight-line parallel grid the lowerer can read a slice after a whole write to the same
write-only window. It can also store the old value of a masked swap on a promoted read-write window directly to
a distinct whole write-only window. Both require a workgroup barrier that orders global reads and writes and fail
admission if the archive lacks that operation. Other access patterns follow the promotion and admission rules in
the lowerer. Zero-element physical parameters, unspecialized scalar prefetch, dynamic array extents, unsupported
sharding, block-scaled dot and backend extensions are rejected. CUDA retains checked-dimension assertions.
AMD assertion hostcalls remain outside the qualified runtime
contract. Batched indexed references use the existing portable transform. Custom derivative,
rematerialization, tuning and distributed composition remain subject to the same canonical verification and target
admission; selecting Triton does not add a new transform policy or silently select another backend.

## Native compiler and selection

On Linux, combine this crate with the `cuda-12`, `cuda-13`, or `rocm-10` feature of `ryft-xla-sys` (e.g., through
`ryft-xla`) to select the matching precompiled `ryft-xla-sys` archive. An explicit `RYFT_XLA_SYS_ARCHIVE` can supply
another compatible build. See the [`ryft-xla-sys` README][xla-sys-triton] for
selection and platform support. CPU-only archives report compilation unavailable. GPU archives retain CPU PJRT support.
`Compiler::new()` requires no executable path and does not initialize a GPU runtime.

Compilation borrows the typed MLIR module under its context's exclusive guard and lowers a native clone, preserving
the caller's module. Owned native outputs are released after success, failure or cancellation. Artifact and diagnostic
limits bound returned data. Cancellation is cooperative: it is checked before and after the synchronous native call;
an in-progress call runs to completion. There is no hard compilation deadline or containment of native aborts, just
as ordinary in-process XLA compilation has no such isolation. Unsupported portable semantics fail admission before
compilation, and native failures retain bounded diagnostics.

```rust,ignore
use ryft_kernels::KernelSchedule;
use ryft_triton::kernels::{Compiler, Options, Target};

let compiler = Compiler::new();
let target = Target::Cuda { major: 12, minor: 1 };
let options = Options::default();
let schedule = KernelSchedule::default();
let verified = definition.verify()?;
let compiled = verified.compile(&compiler, &target, &options, &schedule)?;
```

For XLA, enable this crate's `xla` feature and pass these choices with `ryft_triton::xla::TritonCustomCallAdapter` to
`KernelCompilerBinding::new`, then select the binding through `CompilationOptions::with_kernel_compiler_binding`. CUDA artifacts execute
through the CUDA kernel runtime of `ryft-cuda` and ROCm artifacts through the ROCm kernel runtime of `ryft-rocm`.
Sessions install neither, so add `ryft_cuda::xla::runtime_provider()` or `ryft_rocm::xla::runtime_provider()` to the
session's `RuntimeExtensions`. Creating the provider is unsafe. Its installer vouches for each submitted kernel and its
buffer ABI, including restored executables, and coordinates graph capture across shared contexts until teardown.
`ryft_kernels` has no Triton or AMD operation family, and the macro-authored portable definition is unchanged.

## Persistence and deployment

Schema 1 compiler identity includes validated source/toolchain versions, linked compiler capabilities, target
architecture, warp count, pipeline stages and scratch budget. The lowering digest covers both the adapter and the
shared private scratch analysis. It contains no executable hash or subprocess protocol.
The schema stays at 1 until the first release, so records from earlier development builds are rejected by their
contents and must be regenerated, together with any AOT bundle or tuning record that depends on them.
Cancellation and output-capture limits do not change emitted-code identity.
Concrete artifacts validate entry symbols, exact pointer arguments, target formats and resources before custom call
construction. XLA includes its runtime and device facts and the custom call adapter's ABI in compatibility checks for
compiler bindings and AOT bundles.

Save the bytes returned by `KernelCompiler::configuration_key` alongside the serialized `ryft_xla::CompiledKernel`.
At deployment, `Compiler::from_configuration` validates those recorded bytes without querying the linked compiler.
Use the restored compiler to reconstruct the same target, options, and schedule binding for `Session::load_kernel`.
The restored compiler cannot compile new kernels. The deployment still requires the matching PJRT plugin and CUDA
or HIP runtime. Persisted artifacts contain native executable code. Their digests detect corruption and provide no
producer authentication.

## Verification and examples

`crates/experimental/src/kernels.rs` contains shared macro-authored vector addition, sum and matrix multiplication
examples, with independent numerical oracles. The Triton tests use those same definitions, including partial tiles,
IEEE input precision and batching, and check fresh-session executable restoration and compiler-free AOT loading.
On a qualified CUDA 13 machine with a GPU-enabled native archive, run:

```sh
RYFT_PJRT_RUN_TRITON_KERNELS=1 cargo test -p ryft-experimental --lib \
  --features triton,cuda-13 kernels::triton:: -- --nocapture --test-threads=1
```

`cargo test -p ryft-triton --lib` checks typed lowering, admission, compiler identity, cancellation and malformed
products without a GPU. Set `RYFT_RUN_TRITON_COMPILER_TESTS=1` with the qualified native archive to include actual
CUDA/ROCm compilation and exact output-limit checks. The linked bridge passes all 37 adapter tests and six native
ownership tests. `cargo test -p ryft-rocm --lib` checks actual HSACO metadata and injected native ownership
failures. These compiler and ownership checks do not establish AMD hardware execution correctness.

The production Rust-to-HSACO path can also be checked on Linux without an AMD device:

```sh
RYFT_RUN_TRITON_COMPILER_TESTS=1 cargo test -p ryft-experimental --lib \
  --features triton kernels::triton::test_compiler_on_rocm -- --nocapture
```

This requires a GPU-enabled native archive with ROCm compilation available. It compiles the shared vector definition
for all three AMD targets and a whole-array IEEE dot for `gfx942`, then validates the concrete artifact through
`ryft-rocm`. The separate
`kernels::tuning::test_triton_on_cuda` test uses the existing tuner with explicit one- and two-stage schedules and
completed numerical samples; timings include host readback and do not imply cross-backend performance rankings.

[xla-sys-triton]: https://crates.io/crates/ryft-xla-sys#native-triton-compiler
