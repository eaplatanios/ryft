//! CUDA compilers for verified Ryft kernels.
//!
//! A compiler produces a [`CudaKernelArtifact`](crate::CudaKernelArtifact) and the physical parameter bindings
//! needed to launch it. Compilation owns no CUDA contexts, streams, or device allocations.
//! [`CudaKernelLauncher`](crate::CudaKernelLauncher) loads and executes the artifact independently of the compiler.
//!
//! Enable the `cutile` feature to lower kernels to Tile IR, assemble cubins with the CUDA toolkit's `tileiras`,
//! or validate an existing cubin against the lowering without invoking the assembler.

// TODO(eaplatanios): Review this module.

#[cfg(feature = "cutile")]
pub mod cutile;

/// Maximum number of elements per block of a subdivided cuTile map. Direct execution also needs this
/// geometry when extracting a compiled map from an XLA call without the compiler feature.
pub(crate) const CUTILE_BLOCK_ELEMENTS: usize = 1024;

/// Reviewed cuTile source digest. Keep it outside the hashed sources to avoid hashing the digest itself.
/// The historical digests and their use are part of the reviewed sources.
/// Replace it only after verifying that admission, code generation, the launch ABI and tuning behavior are unchanged.
#[cfg(feature = "cutile")]
const REVIEWED_CUTILE_LOWERING_SHA256: &str = "0df113555aacaa79f49175e217c3b271cb0d06d91165d30528ecc641f1c2343b";
