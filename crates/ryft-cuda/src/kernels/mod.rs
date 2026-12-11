//! CUDA kernel compiler adapters over canonical Ryft kernels.
//!
//! Each submodule implements a [`KernelCompiler`](ryft_kernels::KernelCompiler) that lowers a portable
//! [`VerifiedKernel`](ryft_kernels::VerifiedKernel) into a producer-independent
//! [`CudaKernelArtifact`](crate::CudaKernelArtifact) together with the physical parameter bindings required to launch
//! it through [`CudaKernelLauncher`](crate::CudaKernelLauncher). Compilation owns no CUDA runtime contexts, streams, or
//! device allocations, while artifact loading and execution remain with the runtime APIs at the crate root.
//!
//! Currently, [`cutile`] lowers verified kernels directly to Tile IR bytecode and optionally assembles cubin images
//! with the CUDA toolkit's `tileiras` compiler when the `cutile-compiler` feature is enabled.

// TODO(eaplatanios): Review this module.

pub mod cutile;
