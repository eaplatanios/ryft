<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm-wordmark.svg"
    alt="ryft-rocm" width="407">
</p>

---

<p align="center">
  ROCm Kernel Loading and Execution Support for Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-rocm"><img
    src="https://img.shields.io/crates/v/ryft-rocm.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-rocm"><img
    src="https://docs.rs/ryft-rocm/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-rocm` loads an AMD HSA code object (HSACO) and launches its kernel through HIP. If you already have a HIP stream
and device buffers, [launch the kernel directly](#launching-a-kernel) with the image and launch dimensions from your
compiler. For a Ryft `#[kernel]`, [configure an XLA session](#xla-integration) and let the Triton compiler binding
supply the launcher. In both cases the embedding runtime owns the primary contexts, streams, buffers and completion
fences. Without HIP, you can still [check launch dimensions](#checking-launch-dimensions) on any host.

Native execution requires **HIP 7.13 or 7.17 on 64-bit Linux**. The launcher checks the runtime version before using
versioned properties or loading a module. Host tests exercise the driver contract with injected functions. Execution on
AMD hardware remains unqualified.

For a step-by-step introduction, read [Using Kernels in Programs][guide-using-kernels-in-programs] in the
[Ryft guide][guide].

## Checking Launch Dimensions

Run `cargo add ryft --no-default-features --features rocm` to use the launcher through [`ryft`][ryft] without PJRT or
XLA. For the standalone crate, run `cargo add ryft-rocm` and replace `ryft::rocm` with `ryft_rocm` in the imports below.
This example runs on any host, without HIP or an AMD GPU.

Every launch states how many thread blocks to start along each of three axes, how many threads each block holds and how
much dynamic shared memory each block receives. The [vector addition fixture][vector] needs one block of 256 threads and
no dynamic shared memory. The program accepts those dimensions and then requests a grid with no blocks along its first
axis.

```rust
use ryft::rocm::{Error, RocmKernelLaunchDimensions};

fn main() -> Result<(), Error> {
    let dimensions = RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0)?;
    println!("Grid: {:?}, block: {:?}", dimensions.grid(), dimensions.block());

    let empty = RocmKernelLaunchDimensions::new([0, 1, 1], [256, 1, 1], 0);
    assert!(matches!(empty, Err(Error::InvalidArgument { .. })));
    println!("Empty grid: {}", empty.unwrap_err());

    Ok(())
}
```

```text
Grid: [1, 1, 1], block: [256, 1, 1]
Empty grid: invalid rocm grid or thread-block dimensions
```

`RocmKernelLaunchDimensions::new` returns `Error::InvalidArgument` for a zero extent on any grid or block axis, for more
than 1,024 threads per block and for a grid whose thread count along one axis exceeds HIP's 32-bit limit. Change the
block to `[256, 8, 1]` and the constructor rejects it as well, since the block would hold 2,048 threads. These checks
need no runtime. `RocmKernelArtifact::new` and `RocmKernelArtifact::with_launch_dimensions` also compare the dimensions
with the grid limits and workgroup size recorded in the image. Passing these checks establishes nothing about execution
on AMD hardware.

## Launching a Kernel

The following function borrows a stream and three allocations from your HIP runtime to add two vectors on `gfx942`. Pass
the complete bytes of the [packaged vector addition fixture][vector] as `image`. The compiler chose one block of 256
threads with no dynamic shared memory for this kernel.

```rust,no_run
use std::sync::Arc;

use ryft::rocm::{
    Error, RocmDevicePointer, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions,
    RocmKernelLauncher, RocmStream,
};

/// Adds two vectors of 256 `F32` values on the supplied HIP stream.
///
/// # Safety
///
/// Supply the trusted vector fixture and three distinct, aligned buffers of 256 `F32` values on the stream's device.
/// Use the same HIP runtime as the launcher. Make both inputs ready on the stream and keep resources live through
/// completion, even on error. Exclude capture and device reset. Allow other streams to finish during first use and
/// cleanup.
unsafe fn add_vectors(
    image: Arc<[u8]>,
    stream: RocmStream<'_>,
    left: RocmDevicePointer<'_>,
    right: RocmDevicePointer<'_>,
    output: RocmDevicePointer<'_>,
) -> Result<(), Error> {
    let dimensions = RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0)?;
    let artifact = RocmKernelArtifact::new(image, "ryft_kernel", "gfx942", 3, dimensions)?;

    let launch = RocmKernelLaunch::new(stream, [left, right, output]);
    let launcher = RocmKernelLauncher::new()?;

    // SAFETY: The caller supplies the matching image, buffers and stream and controls the device lifetime.
    unsafe {
        launcher.launch(&artifact, &launch)?;
        launcher.shutdown()
    }
}
```

`RocmKernelArtifact::new` validates the image and its launch metadata. The `3` in the call counts the pointer arguments
that `RocmKernelLaunch` binds to `left`, `right` and `output`, in that order, for one submission on `stream`. To check
the result, fill `left` with `2.0` and `right` with `3.0` before calling `add_vectors`. After a successful return you
should find `5.0` in all 256 elements of `output`.

### Execution and Ownership

`launch` can return while the GPU is still writing to `output`. The example calls `shutdown` because it runs the kernel
only once. A successful shutdown waits for completion before unloading the module. For repeated submissions, reuse the
launcher and use the runtime's completion fence to decide when to read or release each buffer.

Raw addresses passed to `RocmDevicePointer::from_c_api` and `RocmStream::from_c_api` carry no lifetime information.
Keep the stream and buffers alive until both the borrows and the pending work finish, even if the call returns an
[error](#cleanup-and-error-handling).

The launcher selects the stream's device for submission and restores the caller's device afterward. It retains the exact
image allocation used to load each module, even if the caller drops the artifact. By default, the cache holds up to 128
modules and 256 MiB of source images across all devices. Use `RocmKernelLauncher::with_cache_limits` to change these
limits. The byte limit counts source image lengths, which can differ from the memory HIP uses for the modules.

For example, with a one-module cache, launching the same image on a second device returns `Error::Unavailable` before
submission. The first device can still use its module. The launcher avoids eviction because waiting on another device
could block the very submission that device needs to finish.

If another library registers static managed globals with HIP, the first kernel launch on each device can initialize them
on the default stream. This can wait for blocking streams while the launcher holds its lock. In that case, run a kernel
on each device before those streams depend on further submissions through the launcher. Creating a launcher alone does
not trigger this initialization.

If HIP loads a module but its function lookup or validation fails, the launcher tries to unload that module.
If unloading fails, the next cache miss retries cleanup. Use [trusted images](#artifact-admission-and-fixtures)
that require no automatic work on load or unload.

### Cleanup and Error Handling

Use `clear_cache` between workloads to release the modules while keeping the launcher open. Clearing, shutting down and
dropping the launcher can wait for **all streams on each affected device**. Schedule cleanup when they can finish
without another submission or callback into this launcher. Keep the devices and primary contexts valid without reset
through cleanup. Exclude HIP graph capture throughout the process during launch and cleanup. Device synchronization can
invalidate captures even on other devices. No graph may refer to a cached module.

`Error::Submission` means HIP may already have queued work. Wait for device completion before reusing resources and
avoid retrying a kernel that may have written its outputs. A failed device restoration or cache clear closes the
launcher to submissions. Call `shutdown` again to retry incomplete cleanup. HIP can report a device error after an
unload takes effect, so a retry may never confirm success. Keep the primary contexts intact during recovery.

`Error::take_cleanup_errors` returns secondary errors and destructor failures. If HIP returns a module handle together
with a load error, the launcher closes and preserves the image and library for the life of the process because ownership
is uncertain. The same retention applies if the launcher cannot safely unload a module during destruction.

## XLA Integration

Run `cargo add ryft --features rocm-10` to select the ROCm PJRT plugin. This feature enables `rocm` and `xla`, even
with default features disabled. To build the adapter without selecting a plugin, enable `rocm` and `xla` directly.

For ordinary `#[kernel]` calls, enable `triton,rocm-10` on `ryft`. The [Triton][ryft-triton] compiler binding supplies
the ROCm launcher automatically. The Triton adapter currently requires HIP 7.17. This example targets `gfx942`. Use the
architecture of your GPU.

```rust,no_run
use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule};
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::triton::xla::TritonCustomCallAdapter;
use ryft::xla::{KernelCompilerBinding, Platform, Session};

fn rocm_session() -> Result<Session, Box<dyn std::error::Error>> {
    let binding = KernelCompilerBinding::new(
        Compiler::new(),
        Target::Rocm { architecture: "gfx942".into() },
        Options::default(),
        KernelSchedule::default(),
        TritonCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    Ok(Session::builder().platform(Platform::Rocm).kernel_compiler(binding).build()?)
}
```

`rocm_session` configures the compiler and launcher. To run a kernel, place the inputs on the session's device and call
the kernel with the resulting arrays.

`ryft::rocm::xla::RocmKernelCustomCallAdapter` accepts non-empty, static, dense row-major `F32` device arrays, a static
parallel grid and local effects. Inputs and outputs are separate. Specialize scalar prefetch before constructing the
call. The JSON payload and the raw image each have a 64 MiB limit. Decimal encoding of the image can exceed the payload
limit even if the image fits.

The plugin must support the FFI and typed GPU custom call extensions and share the launcher's HIP runtime. A conflicting
handler registration fails during initialization. Each invocation retains the launcher through its completion fence. If
execution fails after submission, the plugin must still keep the stream and buffers valid through device completion.
Keep external resources alive for the same duration.

A session retains its modules until teardown. Keep the working set within the default cache limits. To switch to another
set, finish outstanding work and release the session and its clones before creating a fresh session.

Handwritten calls to `ryft.kernel.rocm` and executables restored from bytes require an explicit
[runtime provider][session]. Only install it if you trust the code and ABI of every submitted program. Set
`XLA_FLAGS=--xla_gpu_enable_command_buffer=` before initializing XLA for these calls and coordinate other HIP users
to prevent concurrent capture, including during teardown.

## Native Source Contract

The headers in AMD's [`therock-dist-linux-gfx908-7.13.0.tar.gz`][hip-archive] identify HIP `7.13.99004`, source revision
`3309c6114a`. Only the archive prefix needed for the headers was downloaded. The following SHA-256 hashes cover the
individual headers.

- `hip_runtime_api.h`: `2b10f6e53712d7d6fdc09ad74f1b8eb7feb7bbb0a71598d60ee408d19446df07`
- `hip_version.h`: `1b328b56af5a6779c8d0c1bdbd5deaa060e81aea574d28a25630bbdead9348e4`

TheRock 10.2.0 ships HIP 7.17. AMD's Ubuntu 24.04 [`amdrocm-runtime-dev10.2` package][hip-package] reports HIP
`7.17.26434`. Its `hip_runtime_api.h` matches the [10.2 release source][hip-source] and has SHA-256
`06d7c70c870d4306087291d5559f3077a78719863470e6348e309fc62028bfed`. Both versions declare the same device properties
fields and [HIP entry points][driver] used by this crate.

The effective properties symbol is `hipGetDevicePropertiesR0600`. A native Linux AArch64 probe checked its layout. C
assertions against both headers for Linux AArch64 and x86-64 also checked the structure size, alignment and each field's
offset and width against the [Rust declaration][ffi]. These checks run without loading HIP.

## Artifact Admission and Fixtures

The loader accepts images up to 64 MiB in the XLA subset of little-endian ELF64 AMD HSA code objects v5. Pass the base
architecture (i.e., `gfx908`, `gfx90a` or `gfx942`) to the constructor. AMDGPU metadata version 1.2 must use the target
prefix `amdgcn-unknown-amdhsa-amdgiz-`. Explicit XNACK and SRAM ECC requirements must match the ELF flags and device.

The metadata must describe one wave64 kernel with `.kind` absent or set to `normal`, an explicit `.uses_dynamic_stack`
of `false`, unsigned `.sgpr_count` and `.vgpr_count` values and 1 to 64 global pointer arguments. Hidden arguments and
scalars are unsupported.

HIP can run initializers and finalizers independently of the caller's stream and arguments. Managed globals can also
introduce work on the default stream and device waits. The loader rejects these kernel kinds, the `.managed` marker in
object symbols and `.device_enqueue_symbol`, which asks HIP to initialize a runtime handle in device memory.

The reader checks the global function and its 64-byte `.kd` descriptor against their sections and load segments,
including alignment, permissions and relative entry address. When both the program and section tables describe AMDGPU
metadata, the payloads must agree. The reader checks argument offsets, resource fields, block constraints and optional
per-axis grid limits. The LLVM spelling `.max_num_workgroups_x` and the documented spelling `.max_num_work_groups_x`
must agree when both occur. The same rule applies to the other axes.

The image may specify only a maximum thread count and omit the required dynamic shared memory. Use the compiler's actual
grid, block and memory requirements. Only execute trusted code whose accesses meet the bounds, alignment, permissions
and aliasing rules of the supplied buffers.

The optional [`ryft-xla-sys`][ryft-xla-sys] compiler worker generated the [vector addition][vector] and [IEEE matrix
multiplication][dot] fixtures for `gfx942` with XLA `eb6b90ed013f511eca088c52f541f3c0819f919e`, JAX
`a7606f995e1a92707cbeb257e487fa53e7abe84b`, and Triton `a77e7c793abc0d0c923a9afb275058e2fe57a198`. Both have three
global pointers, a 256-thread workgroup and zero static LDS. Matrix multiplication additionally requires 4096 bytes of
dynamic LDS, supplied by the compiler's launch metadata. The native target spelling
`amdgcn-unknown-amdhsa-amdgiz-gfx942` comes from the pinned XLA AMDGPU target triple.

## Verification

From a Ryft checkout, run the host tests without HIP or an AMD GPU. The second command also runs the CPU PJRT
integration tests.

```sh
cargo test -p ryft-rocm
cargo test -p ryft-rocm --features xla
```

## Roadmap

The first milestone is a verified path from a kernel compiled by Ryft's Triton backend to the same numerical result
through both a direct HIP launch and an XLA custom call. Kernel compilation stays in [`ryft-triton`][ryft-triton]. This
crate owns the contract between the code object, the launch arguments and the runtime that submits the work.

1. **Qualify Execution on AMD Hardware:** Start with the two `gfx942` fixtures on HIP 7.17, which the Triton adapter
   currently requires. Test the direct launcher separately on HIP 7.13. Compare vector addition and matrix
   multiplication with reference results, including the matrix kernel's dynamic shared memory. Repeat with freshly
   compiled kernels and restored XLA executables. Check registration conflicts and first use with static managed globals
   and blocking streams under a timeout. Exercise explicit cache limits, multiple streams, device switches, clearing and
   shutdown with outstanding work. Verify device restoration and buffer reuse under memory pressure after XLA reports an
   error with work in flight. Test failures before and after an unload takes effect, including whether HIP can reuse the
   handle without a reset. Record the GPU, HIP version and PJRT plugin for each passing configuration. Generate matching
   images for `gfx90a`. Qualify prebuilt `gfx908` images separately until Triton can compile for that processor.
2. **Cover the Remaining Triton Buffer Contracts:** Extend the XLA adapter beyond `F32` to the `F16`, `BF16`, `I32`,
   `I64` and `U32` buffers supported by the compiler. Preserve input and output layouts through serialization. Support
   sequential axes lowered to loops inside a kernel and read-write parameters with an explicit input and output alias.
   Check the actual buffer addresses at execution. Add scalar arguments and ordered assertions only once the compiler
   and runtime agree on their representation and ordering.
3. **Measure Repeated Launches and Qualify Graph Replay:** Measure first use, CPU submission and device time separately
   for direct and XLA calls. Vary the number of streams and isolate XLA payload decoding and artifact validation on
   cache hits. Use those measurements to decide which validation and module preparation to reuse. Before enabling HIP
   graph capture, retain every referenced module through the final replay, test changes of buffer addresses and verify
   cleanup after replay failures. Keep ordinary launches independent of graph support.

[dot]: https://docs.rs/crate/ryft-rocm/latest/source/tests/fixtures/dot-gfx942.hsaco
[driver]: https://docs.rs/crate/ryft-rocm/latest/source/src/drivers.rs
[ffi]: https://docs.rs/crate/ryft-rocm/latest/source/src/ffi.rs
[guide]: https://platanios.ai/ryft/
[guide-using-kernels-in-programs]: https://platanios.ai/ryft/kernels/using-kernels-in-programs.html
[hip-archive]: https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx908-7.13.0.tar.gz
[hip-package]:
  https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/pool/main/amdrocm-runtime-dev10.2_10.2.0-2_amd64.deb
[hip-source]:
  https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1/projects/hip/include/hip/hip_runtime_api.h
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-triton]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md
[ryft-xla-sys]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md
[session]: https://docs.rs/crate/ryft-rocm/latest/source/src/xla.rs
[vector]: https://docs.rs/crate/ryft-rocm/latest/source/tests/fixtures/vector-gfx942.hsaco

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
