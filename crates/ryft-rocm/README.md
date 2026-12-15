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

`ryft-rocm` validates AMD HSA code objects (HSACO) and submits kernels to HIP. Ryft's Triton adapter supplies the
image and launch dimensions. The embedding runtime owns the primary contexts, streams, buffers and completion fences.

Native execution requires **HIP 7.13 or 7.17 on 64-bit Linux**. The launcher checks the runtime version before
using versioned properties or loading a module. Host tests exercise the driver contract with injected functions.
Execution on AMD hardware remains unqualified.

## Launching a kernel

The vector addition fixture takes two input pointers and one output pointer on `gfx942`. Its compiler selected a
single block of 256 threads with no dynamic shared memory. This example runs it once using an explicit stream and
allocations borrowed from the embedding runtime.

```rust,no_run
use std::sync::Arc;

use ryft_rocm::{
    Error, RocmDevicePointer, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions,
    RocmKernelLauncher, RocmStream,
};

/// # Safety
///
/// Supply the trusted vector fixture and three distinct, aligned buffers of 256 F32 values on the stream's
/// device. Make both inputs ready on that stream. Keep all resources live until completion, even on error,
/// and exclude capture and device reset through teardown.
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

A successful `shutdown` waits for completion before unloading the module. For repeated submissions, reuse the
launcher and use the runtime's normal completion fence to decide when to read or release each buffer. Raw addresses
passed to `RocmDevicePointer::from_raw` and `RocmStream::from_raw` carry no lifetime information. The caller must
ensure that the borrows and any pending work finish before the underlying resources are released.

The launcher caches up to 128 modules and 256 MiB of source images by default. It selects the stream's device for
submission and restores the caller's device afterward. Eviction and shutdown wait on each affected device before
unloading its modules. Keep the devices and their primary contexts valid without reset through cleanup, including
drop. Exclude HIP graph capture throughout the process during launch and cleanup. Device synchronization can
invalidate captures even on other devices. No graph may refer to cached modules.

`Error::Submission` means HIP may already have queued work. Wait for completion before reusing resources and avoid
retrying a kernel that may have written its outputs. A failed device restoration closes the launcher to submissions.
Shutdown closes it before the first wait and can be retried after a cleanup failure. `Error::take_cleanup_errors`
returns secondary errors and destructor failures. If drop cannot safely release a module, the HIP library stays loaded.

## XLA integration

The default build has no PJRT or XLA dependency. The `xla` feature adds `ryft_rocm::xla`. Its
`RocmKernelCustomCallAdapter` accepts nonempty, static, dense row-major `F32` device arrays, a static parallel grid
and local effects. Inputs and outputs are separate. Specialize scalar prefetch before constructing the call.
The JSON payload and the raw image each have a 64 MiB limit. Decimal encoding of the image can exceed the payload
limit even if the image fits.

For the built-in `ryft.kernel.rocm` target, add `ryft_rocm::xla::runtime_provider()` to the session's
`RuntimeExtensions` with `RuntimeExtensions::with_provider`. The provider is unsafe because the caller must trust
the code and ABI in every submitting session, including restored executables, and coordinate capture exclusion
through teardown. Each invocation retains the launcher through its completion fence. The `rocm-10` feature includes `xla`
and selects the ROCm PJRT plugin.

## Native source contract

Headers were read from AMD's configured
[`therock-dist-linux-gfx908-7.13.0.tar.gz`](https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx908-7.13.0.tar.gz)
archive. The inspected headers identify HIP `7.13.99004`, source revision `3309c6114a`. Only the archive prefix needed
for the headers was downloaded. The following hashes cover the headers only.

- `hip_runtime_api.h`: `2b10f6e53712d7d6fdc09ad74f1b8eb7feb7bbb0a71598d60ee408d19446df07`
- `hip_version.h`: `1b328b56af5a6779c8d0c1bdbd5deaa060e81aea574d28a25630bbdead9348e4`

TheRock 10.2.0 ships HIP 7.17. AMD's Ubuntu 24.04
[`amdrocm-runtime-dev10.2` package](https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/pool/main/amdrocm-runtime-dev10.2_10.2.0-2_amd64.deb)
reports HIP `7.17.26434`. Its `hip_runtime_api.h` matches the
[10.2 release source](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip/include/hip/hip_runtime_api.h)
and has SHA-256 `06d7c70c870d4306087291d5559f3077a78719863470e6348e309fc62028bfed`.
Both versions declare the same device properties fields and [HIP entry points](src/drivers.rs) used by this crate.

The effective properties symbol is `hipGetDevicePropertiesR0600`. A native Linux AArch64 probe checked its layout.
C assertions against both headers for Linux AArch64 and x86-64 also checked the structure size, alignment and
each field's offset and width against the [Rust declaration](src/ffi.rs). These checks run without loading HIP.

## Artifact admission and fixtures

The supported format is a little-endian ELF64 AMD HSA code object v5 with one kernel in the AMDGPU metadata.
The reader checks the selected global function and its 64-byte `.kd` descriptor against their sections and load
segments, including alignment, permissions and relative entry address. It checks argument offsets, resource fields,
wavefront size, and workgroup constraints. It accepts 1 to 64 global pointers and rejects hidden arguments, dynamic
stack use and scalar arguments. The supported base architectures are `gfx908`, `gfx90a` and `gfx942`. Explicit
XNACK and SRAM ECC requirements must match the device.

The image may specify only a maximum thread count and omit the required dynamic shared memory. Use the compiler's
actual grid, block and memory requirements. Only execute trusted code whose accesses meet the bounds, alignment,
permissions and aliasing rules of the supplied buffers.

The `src/fixtures` vector and IEEE matrix multiplication HSACO files were generated for `gfx942` by the optional
`ryft-xla-sys` compiler worker with XLA `eb6b90ed013f511eca088c52f541f3c0819f919e`, JAX
`a7606f995e1a92707cbeb257e487fa53e7abe84b`, and Triton `a77e7c793abc0d0c923a9afb275058e2fe57a198`.
Both have three global pointers, a 256-thread workgroup and zero static LDS. Matrix multiplication additionally
requires 4096 bytes of dynamic LDS, supplied by the compiler's launch metadata. The native target spelling
`amdgcn-unknown-amdhsa-amdgiz-gfx942` comes from the pinned XLA AMDGPU target triple.

Run the host tests without HIP or an AMD GPU. The second command includes the CPU PJRT integration tests.

```sh
cargo test -p ryft-rocm
cargo test -p ryft-rocm --features xla
```

## Roadmap to feature completeness

The first milestone is a verified path from a kernel compiled by Ryft's Triton backend to the same numerical result
through both a direct HIP launch and an XLA custom call. Kernel compilation stays in `ryft-triton`. This crate owns
the contract between the code object, the launch arguments and the runtime that submits the work.

1. **Qualify execution on AMD hardware.** Start with the two `gfx942` fixtures on HIP 7.17, which the Triton
   adapter currently requires. Test the direct launcher separately on HIP 7.13. Compare vector addition and
   matrix multiplication with reference results, including the matrix kernel's dynamic shared memory. Repeat with
   freshly compiled kernels and restored XLA executables. Exercise multiple streams, device switches, eviction and
   shutdown with outstanding work. Verify device restoration and XLA buffer lifetimes on submission errors.
   Record the GPU, HIP version and PJRT plugin for each passing configuration. Generate matching images for
   `gfx90a` and `gfx908` before qualifying those devices.
2. **Cover the remaining Triton buffer contracts.** Extend the XLA adapter beyond `F32` to the `F16`, `BF16`,
   `I32` and `U32` buffers supported by the compiler. Preserve input and output layouts through serialization.
   Support sequential axes lowered to loops inside a kernel and read-write parameters with an explicit input and
   output alias. Check the actual buffer addresses at execution. Add scalar arguments and ordered assertions only
   once the compiler and runtime agree on their representation and ordering.
3. **Measure repeated launches and qualify graph replay.** Measure first use, CPU submission and device time
   separately for direct and XLA calls. Use those measurements to decide which validation and module preparation
   to reuse. Before enabling HIP graph capture, retain every referenced module through the final replay, test
   changes of buffer addresses and verify cleanup after replay failures. Keep ordinary launches independent of
   graph support.
