<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm-wordmark.svg"
    alt="ryft-rocm" width="407">
</p>

---

<p align="center">
  Loading and Launching Kernels on AMD GPUs with HIP
</p>

---

`ryft-rocm` validates AMD HSA code objects (HSACO) and submits kernels to HIP. Use the compiler's image and launch
dimensions to [launch a kernel directly](#launching-a-kernel) or [embed it in an XLA program](#xla-integration).
The embedding runtime owns the primary contexts, streams, buffers and completion fences.

Native execution requires **HIP 7.13 or 7.17 on 64-bit Linux**. The launcher checks the runtime version before using
versioned properties or loading a module. Host tests exercise the driver contract with injected functions. Execution on
AMD hardware remains unqualified.

## Launching a kernel

Run `cargo add ryft-rocm` to use the launcher on its own. If you use Ryft through the `ryft` crate, run
`cargo add ryft --no-default-features --features rocm` and replace `ryft_rocm` with `ryft::rocm` in the import below.
Both options work without PJRT or XLA.

The [packaged vector addition fixture][vector] takes two input pointers and one output pointer on `gfx942`. Pass its
complete HSACO bytes as `image`. Its compiler selected a single block of 256 threads with no dynamic shared memory. This
example runs it once using a stream and allocations borrowed from the embedding runtime.

```rust,no_run
use std::sync::Arc;

use ryft_rocm::{
    Error, RocmDevicePointer, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions,
    RocmKernelLauncher, RocmStream,
};

/// # Safety
///
/// Supply the trusted vector fixture and three distinct, aligned buffers of 256 `F32` values on the stream's device.
/// Use the same HIP runtime as the launcher. Make both inputs ready on the stream and keep resources live through
/// completion, even on error. Exclude capture and device reset. All streams must be able to finish during cleanup.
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

A successful `shutdown` waits for completion before unloading the module. For repeated submissions, reuse the launcher
and use the runtime's completion fence to decide when to read or release each buffer. Raw addresses passed to
`RocmDevicePointer::from_c_api` and `RocmStream::from_c_api` carry no lifetime information. The caller must ensure that
the borrows and pending work finish before the underlying resources are released.

The launcher selects the stream's device for submission and restores the caller's device afterward. It retains the exact
image allocation used to load each module, even if the caller drops the artifact. The default limits are 128 modules and
256 MiB of source images across all devices. For example, with a one-module cache, launching the same image on a second
device returns `Error::Unavailable` before submission. Existing entries remain usable. The launcher avoids eviction
because waiting on another device could block the very submission that device needs to finish.

If HIP loads a module but its function lookup or validation fails, the launcher tries to unload that module. If
unloading fails, the next cache miss retries cleanup. Use [trusted images](#artifact-admission-and-fixtures) that
require no automatic work on load or unload.

Use `clear_cache` between workloads to release the modules while keeping the launcher open. Clearing, shutting down and
dropping the launcher can wait for **all streams on each affected device**. Schedule cleanup when they can finish
without another submission or callback into this launcher. Keep the devices and primary contexts valid without reset
through cleanup. Exclude HIP graph capture throughout the process during launch and cleanup. Device synchronization can
invalidate captures even on other devices. No graph may refer to a cached module.

`Error::Submission` means HIP may already have queued work. Wait for device completion before reusing resources and
avoid retrying a kernel that may have written its outputs. A failed device restoration or cache clear closes the
launcher to submissions. Call `shutdown` again to retry incomplete cleanup. Some device errors prevent recovery.
`Error::take_cleanup_errors` returns secondary errors and destructor failures. If HIP returns a module handle together
with a load error, the launcher closes and preserves the image and library for the life of the process because
ownership is uncertain. The same retention applies if the launcher cannot safely unload a module during destruction.

## XLA integration

Enable `rocm-10` on `ryft` to select the ROCm PJRT plugin. This feature enables `rocm` and `xla`, even with default
features disabled. To build the adapter without selecting a plugin, enable `rocm` and `xla` directly.

`ryft::rocm::xla::RocmKernelCustomCallAdapter` accepts non-empty, static, dense row-major `F32` device arrays, a
static parallel grid and local effects. Inputs and outputs are separate.
Specialize scalar prefetch before constructing the call. The JSON payload and the raw image each have a 64 MiB limit.
Decimal encoding of the image can exceed the payload limit even if the image fits.

For the built-in `ryft.kernel.rocm` target, add `unsafe { ryft::rocm::xla::runtime_provider() }` to the session
with `RuntimeExtensions::with_provider` as shown in the [session example][session]. The plugin must support the FFI
and typed GPU custom call extensions and share the launcher's HIP runtime. A conflicting handler registration fails
during initialization. Every submitting session, including one restoring an executable, must trust the code and ABI.
Each invocation retains the launcher through its completion fence. Keep external resources alive through actual
device completion even if execution returns an error.

A session retains its modules until teardown. Keep the working set within the default cache limits. To switch to another
set, finish outstanding work and release the session and its clones before creating a fresh session. During
qualification, set `XLA_FLAGS=--xla_gpu_enable_command_buffer=` before initializing XLA and coordinate other HIP users
to prevent concurrent capture, including during teardown.

## Native source contract

Headers were read from AMD's configured
[`therock-dist-linux-gfx908-7.13.0.tar.gz`](https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx908-7.13.0.tar.gz)
archive. The inspected headers identify HIP `7.13.99004`, source revision `3309c6114a`. Only the archive prefix needed
for the headers was downloaded. The following hashes cover the headers only.

- `hip_runtime_api.h`: `2b10f6e53712d7d6fdc09ad74f1b8eb7feb7bbb0a71598d60ee408d19446df07`
- `hip_version.h`: `1b328b56af5a6779c8d0c1bdbd5deaa060e81aea574d28a25630bbdead9348e4`

TheRock 10.2.0 ships HIP 7.17. AMD's Ubuntu 24.04 [`amdrocm-runtime-dev10.2` package][hip-package] reports HIP
`7.17.26434`. Its `hip_runtime_api.h` matches the [10.2 release source][hip-source] and has SHA-256
`06d7c70c870d4306087291d5559f3077a78719863470e6348e309fc62028bfed`. Both versions declare the same device properties
fields and [HIP entry points][driver] used by this crate.

The effective properties symbol is `hipGetDevicePropertiesR0600`. A native Linux AArch64 probe checked its layout. C
assertions against both headers for Linux AArch64 and x86-64 also checked the structure size, alignment and each field's
offset and width against the [Rust declaration][ffi]. These checks run without loading HIP.

## Artifact admission and fixtures

The loader accepts the XLA subset of little-endian ELF64 AMD HSA code objects v5. Pass the base architecture
(i.e., `gfx908`, `gfx90a` or `gfx942`) to the constructor. AMDGPU metadata version 1.2 must use the target prefix
`amdgcn-unknown-amdhsa-amdgiz-`. Explicit XNACK and SRAM ECC requirements must match the ELF flags and device.

The metadata must describe one wave64 kernel with `.kind` absent or set to `normal`, an explicit
`.uses_dynamic_stack` of `false` and 1 to 64 global pointer arguments. Hidden arguments and scalars are unsupported.
HIP can run initializers and finalizers independently of the caller's stream and arguments. Managed globals can also
introduce default-stream work and device waits. The loader rejects these kernel kinds and the `.managed` marker in
object symbols.

The reader checks the global function and its 64-byte `.kd` descriptor against their sections and load segments,
including alignment, permissions and relative entry address. When both the program and section tables describe
AMDGPU metadata, the payloads must agree. The reader checks argument offsets, resource fields, block constraints
and optional per-axis grid limits. The LLVM spelling `.max_num_workgroups_x` and the documented spelling
`.max_num_work_groups_x` must agree when both occur. The same rule applies to the other axes.

The image may specify only a maximum thread count and omit the required dynamic shared memory. Use the compiler's actual
grid, block and memory requirements. Only execute trusted code whose accesses meet the bounds, alignment, permissions
and aliasing rules of the supplied buffers.

The `src/fixtures` vector and IEEE matrix multiplication HSACO files were generated for `gfx942` by the optional
`ryft-xla-sys` compiler worker with XLA `eb6b90ed013f511eca088c52f541f3c0819f919e`, JAX
`a7606f995e1a92707cbeb257e487fa53e7abe84b`, and Triton `a77e7c793abc0d0c923a9afb275058e2fe57a198`. Both have three
global pointers, a 256-thread workgroup and zero static LDS. Matrix multiplication additionally requires 4096 bytes of
dynamic LDS, supplied by the compiler's launch metadata. The native target spelling
`amdgcn-unknown-amdhsa-amdgiz-gfx942` comes from the pinned XLA AMDGPU target triple.

Run the host tests without HIP or an AMD GPU. The second command includes the CPU PJRT integration tests.

```sh
cargo test -p ryft-rocm
cargo test -p ryft-rocm --features xla
```

[driver]: https://docs.rs/crate/ryft-rocm/latest/source/src/drivers.rs
[ffi]: https://docs.rs/crate/ryft-rocm/latest/source/src/ffi.rs
[session]: https://docs.rs/crate/ryft-rocm/latest/source/src/xla.rs
[vector]: https://docs.rs/crate/ryft-rocm/latest/source/src/fixtures/vector-gfx942.hsaco
[hip-package]:
  https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/pool/main/amdrocm-runtime-dev10.2_10.2.0-2_amd64.deb
[hip-source]:
  https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip/include/hip/hip_runtime_api.h

## Roadmap to feature completeness

The first milestone is a verified path from a kernel compiled by Ryft's Triton backend to the same numerical result
through both a direct HIP launch and an XLA custom call. Kernel compilation stays in `ryft-triton`. This crate owns the
contract between the code object, the launch arguments and the runtime that submits the work.

1. **Qualify execution on AMD hardware.** Start with the two `gfx942` fixtures on HIP 7.17, which the Triton adapter
   currently requires. Test the direct launcher separately on HIP 7.13. Compare vector addition and matrix
   multiplication with reference results, including the matrix kernel's dynamic shared memory. Repeat with freshly
   compiled kernels and restored XLA executables. Exercise multiple streams, device switches, cache pressure, explicit
   clearing and shutdown with outstanding work. Verify device restoration and XLA buffer lifetimes on submission errors.
   Include errors after enqueue and during unload. Record the GPU, HIP version and PJRT plugin for each passing
   configuration. Generate matching images for `gfx90a`. Qualify prebuilt `gfx908` images separately until Triton can
   compile for that processor.
2. **Cover the remaining Triton buffer contracts.** Extend the XLA adapter beyond `F32` to the `F16`, `BF16`, `I32` and
   `U32` buffers supported by the compiler. Preserve input and output layouts through serialization. Support sequential
   axes lowered to loops inside a kernel and read-write parameters with an explicit input and output alias. Check the
   actual buffer addresses at execution. Add scalar arguments and ordered assertions only once the compiler and runtime
   agree on their representation and ordering.
3. **Measure repeated launches and qualify graph replay.** Measure first use, CPU submission and device time separately
   for direct and XLA calls. Vary the number of streams and isolate XLA payload decoding and artifact validation on
   cache hits. Use those measurements to decide which validation and module preparation to reuse. Before enabling HIP
   graph capture, retain every referenced module through the final replay, test changes of buffer addresses and verify
   cleanup after replay failures. Keep ordinary launches independent of graph support.
