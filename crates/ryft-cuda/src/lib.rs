#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda.svg"
)]

//! Producer-neutral CUDA cubin, fatbin, and PTX artifact loading and kernel launch support.
//!
//! For a step-by-step introduction, read [CUDA][guide-cuda] in the [Ryft guide][guide].
//!
//! This crate launches producer-independent CUDA artifacts on streams borrowed from external runtimes. By default, it
//! does not depend on PJRT or XLA, and default features require neither a CUDA toolkit nor compiler dependencies.
//! Enable `cutile` for lowering, ahead-of-time compilation, and artifact validation in `kernels::cutile`. Compiling a
//! local kernel requires `tileiras` from CUDA 13.3 or newer. Kernels that read or write peer buffers on two NVLink
//! devices use Tile IR 13.5 and the `collectives::CudaPeerKernel` launcher. Restoring a cubin needs no toolkit.
//!
//! Enable `ptx` to write CUDA kernels in Rust, at the level of PTX instructions. A kernel controls its warps, copies,
//! tensor memory and synchronization directly. `kernels::ptx` checks it and prints it as PTX without a toolkit.
//! Assembling it requires `ptxas`. Together with `ptx`, the `kernels` feature adds `kernels::ptx::Elementwise`, which
//! turns elementwise formulas of a verified portable kernel definition into PTX instructions. It also enables
//! `kernels::ptx::attention` for grouped-query attention on B200 and DGX Spark. `collectives` includes `kernels`.
//!
//! On 64-bit Linux, `collectives` enables a two-device `BF16` all-gather and matrix product. Both `cutile` and `xla`
//! include `collectives`. The provider owns its storage and streams and loads NCCL 2 and cuBLAS 13 on first use.
//!
//! The `xla` feature adds the `xla` module, which embeds CUDA artifacts in XLA programs, provides their session
//! runtime, and adapts PJRT clients and XLA FFI resources to [`CudaKernelLauncher`]. The `cuda-12` and `cuda-13`
//! features include `xla` and select its PJRT plugin.
//!
//! # Type and Ownership Model
//!
//! - [`CudaKernelArtifact`] represents immutable, shareable producer output. It owns cubin, fatbin, or PTX bytes
//!   classified by [`CudaArtifactFormat`], a kernel symbol, a target architecture, default
//!   [`CudaKernelLaunchDimensions`], and a versioned [`CudaKernelAbi`]. The ABI is a flattened sequence of
//!   [`CudaKernelParameterType`] values whose scalar cases use [`CudaScalarType`]. Cubin and fatbin headers are
//!   inspected statically, and a cubin's ELF64 header must describe an NVIDIA CUDA executable whose SM number agrees
//!   with any recorded `sm_<N>` target as described on [`CudaKernelArtifact::cubin_architecture`].
//! - [`CudaKernelLaunch`] represents one execution frame. It borrows an external [`CudaStream`] and contains ordered
//!   [`CudaKernelArgument`] values. Device pointer arguments borrow [`CudaDevicePointer`] values, while scalar
//!   arguments own [`CudaScalarValue`] storage bits. A [`CudaTensorMap`] argument owns an encoded descriptor of tiles
//!   and borrows the array that the descriptor addresses. [`CudaTensorMapLayout`] describes the tiles and
//!   [`CudaKernelLauncher::encode_tensor_map`] encodes them.
//! - [`CudaKernelResources`] pairs the resources that an artifact requests with those that the driver reports for the
//!   loaded function, including registers, spills and the required cluster. See [`CudaKernelLauncher::resources`].
//! - [`CudaKernelLauncher`] is configured with a required [`CudaVersion`] and optional [`CudaKernelCacheLimits`], loads
//!   a compatible NVIDIA driver API, validates artifacts and launch frames, checks the artifact target against the
//!   [`CudaComputeCapability`] of the current device on every [`CudaKernelLauncher::preload`],
//!   [`CudaKernelLauncher::prepare`] and [`CudaKernelLauncher::launch`], caches loaded modules per context and device,
//!   and exposes cumulative [`CudaKernelCacheStatistics`]. It never owns external CUDA contexts, streams, or device
//!   allocations.
//! - [`CudaKernelGraph`] records a sequence of commands on one stream. It privately owns the loaded modules, source
//!   graph, uploaded executable and any temporary storage used to preserve overlapping inputs. Device addresses and
//!   scalar values are fixed for its lifetime. The integration retains the context, stream and original device
//!   allocations through graph teardown.
//!
//! CUDA 12 and CUDA 13 use the same canonical system driver (i.e., `libcuda.so.1` on 64-bit Linux or `nvcuda.dll`
//! on 64-bit Windows). Each launcher retains its required CUDA version and rejects an older driver before resolving
//! operational entry points through `cuGetProcAddress_v2`. The optional multicast API uses the CUDA 12.3 ABI.
//! Other driver calls use the CUDA 12.0 ABI.
//!
//! # Supported Launches
//!
//! Ordinary cubins support devices with the same major and a greater or equal minor compute capability. Architecture
//! accelerated `a` targets require the exact SM revision, family `f` targets require the same major revision and at
//! least the recorded minor revision, ordinary PTX targets require at least the recorded compute capability and support
//! forward Just-In-Time (JIT) compilation, and fatbins follow the target architecture contract declared on their
//! [`CudaKernelArtifact`]. The launcher treats legacy PTX targets `sm_101`, `sm_101a`, and `sm_101f` as members of the
//! `sm_110` family. The artifact retains the producer's target string. Header and parameter metadata checks do not
//! establish the safety of executable code or verify its actual kernel signature.
//! [`CudaKernelArtifact::with_launch_dimensions`] changes launch resources without copying or rehashing the image, so
//! grid and thread block changes reuse the same cached function while a different dynamic shared memory size selects
//! its own configured function.
//!
//! Launches accept explicitly owned non-default streams, non-null device pointers, the listed scalar types and tensor
//! maps. A kernel that runs in clusters must fix their shape with the PTX `.reqnctapercluster` directive. Declare the
//! same shape with [`CudaKernelArtifact::with_cluster`] to have launches checked against it. Such a kernel can also
//! claim further clusters of its grid with cluster launch control. Null and default stream handles, optional null
//! pointer arguments, other by-value aggregates, cooperative launches, and clusters configured at launch are outside
//! this API. The launcher rejects a capturing stream before cache mutation. Callers must keep launcher-managed modules
//! out of their own graphs and prevent stream capture throughout a context while loading or unloading modules,
//! including during explicit cleanup and destruction.
//!
//! For direct CUDA graph replay, use [`CudaKernelGraph::capture`] with a non-capturing stream. It validates and
//! prepares every launch before it begins its own capture. [`CudaKernelGraph::launch`] submits the sequence again
//! without touching the launcher cache. The XLA provider uses only the ordinary launcher.
//!
//! # Resource Lifetime and Completion
//!
//! The following integration function assumes the artifact has an output pointer parameter followed by a `u32`
//! parameter and that its kernel writes within the supplied allocation. The framework owns the context, stream, and
//! allocation throughout this function. Its synchronization callback must wait for the submitted work and report
//! asynchronous [`Error`] failures. Calling code must satisfy every requirement of [`CudaKernelLauncher::launch`]. If
//! synchronization fails, the owner must retain the resources until it confirms completion or tears down the context.
//! Retrying a launch after [`Error::Submission`] could repeat its writes.
//!
//! ```no_run
//! use ryft_cuda::{
//!     CudaDevicePointer, CudaKernelArgument, CudaKernelArtifact, CudaKernelLaunch,
//!     CudaKernelLauncher, CudaStream, CudaVersion, Error,
//! };
//!
//! unsafe fn run<'o>(
//!     artifact: &CudaKernelArtifact,
//!     stream: CudaStream<'o>,
//!     output: CudaDevicePointer<'o>,
//!     synchronize: impl FnOnce() -> Result<(), Error>,
//! ) -> Result<(), Error> {
//!     let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0)?;
//!     let launch = CudaKernelLaunch::new(stream, [
//!         CudaKernelArgument::from(output),
//!         CudaKernelArgument::from(41u32),
//!     ]);
//!
//!     // An error recording the completion event can follow a successful enqueue. Wait in either case.
//!     let submission = unsafe { launcher.launch(artifact, &launch) };
//!     match (submission, synchronize()) {
//!         (Ok(()), Ok(())) => unsafe { launcher.shutdown() },
//!         (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
//!         (Err(launch), Err(wait)) => Err(Error::Multiple { errors: vec![launch, wait] }),
//!     }
//! }
//! ```
//!
//! Explicit cleanup via [`CudaKernelLauncher::clear`], [`CudaKernelLauncher::clear_context`],
//! [`CudaKernelLauncher::clear_current_context`], or [`CudaKernelLauncher::shutdown`] returns every failure to its
//! caller. Context activation and synchronization failures allow a retry while the context remains live. If the driver
//! fails to destroy a private section graph or unload its module, the launcher retires the module and leaves remaining
//! resources for context teardown. Call [`Error::take_cleanup_errors`] to observe destructor failures.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-cuda]: https://platanios.ai/ryft/kernels/cuda.html

pub mod artifacts;
pub mod drivers;
pub mod errors;
pub mod ffi;
pub mod graphs;
pub mod kernels;
pub mod launchers;
pub mod launches;
pub mod versions;

#[cfg(feature = "collectives")]
pub mod collectives;

#[cfg(feature = "xla")]
pub mod xla;

pub use artifacts::{
    CudaArtifactFormat, CudaComputeCapability, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions,
    CudaKernelParameterType, CudaKernelResources, CudaScalarType,
};
pub use errors::Error;
pub use graphs::CudaKernelGraph;
pub use launchers::{CudaKernelCacheLimits, CudaKernelCacheStatistics, CudaKernelLauncher};
pub use launches::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaScalarValue, CudaStream, CudaTensorMap,
    CudaTensorMapFill, CudaTensorMapL2Promotion, CudaTensorMapLayout, CudaTensorMapSwizzle,
};
pub use versions::CudaVersion;

#[cfg(any(feature = "cutile", feature = "xla"))]
pub use artifacts::CudaKernelParameterBinding;

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Serializes tests that drain process-wide cleanup errors while allowing other tests to record failures.
    pub(super) static CLEANUP_ERROR_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Creates an artifact with the standard test symbol, resources, and supplied cubin image and ABI.
    pub(super) fn test_artifact_with_bytes(
        bytes: Vec<u8>,
        parameters: Vec<CudaKernelParameterType>,
    ) -> CudaKernelArtifact {
        CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            bytes,
            "test_kernel",
            "sm_100",
            CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap(),
            CudaKernelAbi::new("ryft.test", 1, parameters).unwrap(),
        )
        .unwrap()
    }

    /// Creates the standard synthetic cubin artifact with the supplied flattened parameters.
    pub(super) fn test_artifact(parameters: Vec<CudaKernelParameterType>) -> CudaKernelArtifact {
        test_artifact_with_bytes(test_cubin(100, &[1, 2, 3]), parameters)
    }

    /// Supplies typical driver-reported resources for a synthetic function that requires clusters of `cluster` blocks.
    pub(super) fn test_resources(artifact: &CudaKernelArtifact, cluster: Option<[u32; 3]>) -> CudaKernelResources {
        CudaKernelResources::new(artifact, 16, 1_024, 64, 256, cluster)
    }

    /// Creates a synthetic CUDA ELF64 image with the supplied `payload`. Its ABI v7 header records `architecture` in
    /// the low byte of `e_flags` and uses NVIDIA CUDA machine number 190.
    pub(super) fn test_cubin(architecture: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[6] = 1;
        bytes[7] = 51;
        bytes[8] = 7;
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes());
        bytes[18..20].copy_from_slice(&190u16.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[48..52].copy_from_slice(&(architecture & 0xff).to_le_bytes());
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    /// Creates a synthetic CUDA fatbin container with a valid 16-byte header followed by `payload`.
    pub(super) fn test_fatbin(payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(&0xba55_ed50u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }
}
