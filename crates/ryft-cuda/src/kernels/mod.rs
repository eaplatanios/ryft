//! CUDA compilers for verified Ryft kernels.
//!
//! A compiler produces a [`CudaKernelArtifact`](crate::CudaKernelArtifact) and the physical parameter bindings needed
//! to launch it. Compilation owns no CUDA contexts, streams, or device allocations.
//! [`CudaKernelLauncher`](crate::CudaKernelLauncher) loads and executes the artifact independently of the compiler.
//!
//! Enable the `cutile` feature to lower kernels to Tile IR, assemble cubins with the CUDA toolkit's `tileiras`, or
//! validate an existing cubin against the lowering without invoking the assembler. Enable `ptx` to write kernels in
//! Rust, at the level of PTX instructions. This crate verifies them and prints them as PTX without a toolkit.

#[cfg(feature = "cutile")]
pub mod cutile;

#[cfg(feature = "ptx")]
pub mod ptx;

#[cfg(any(feature = "cutile", feature = "ptx"))]
mod processes;

/// Maximum number of elements per block of a subdivided cuTile map. Direct execution also needs this geometry when
/// extracting a compiled map from an XLA call without the compiler feature.
pub(crate) const CUTILE_BLOCK_ELEMENTS: usize = 1024;
