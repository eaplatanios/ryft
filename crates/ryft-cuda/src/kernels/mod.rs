//! CUDA kernel compilers over canonical Ryft kernels.
//!
//! Each submodule implements a [`KernelCompiler`](ryft_kernels::KernelCompiler) that lowers a portable
//! [`VerifiedKernel`](ryft_kernels::VerifiedKernel) into a producer-independent
//! [`CudaKernelArtifact`](crate::CudaKernelArtifact) together with the physical parameter bindings required to launch
//! it through [`CudaKernelLauncher`](crate::CudaKernelLauncher). Compilation owns no CUDA runtime contexts, streams, or
//! device allocations, while artifact loading and execution remain with the runtime APIs at the crate root.
//!
//! [`cutile`] lowers verified kernels directly to Tile IR bytecode. [`cutile::Compiler`] invokes the CUDA toolkit's
//! `tileiras` assembler to produce a cubin. [`cutile::CompiledKernel::from_manifest`] validates an existing cubin
//! against the lowering without invoking the assembler.

// TODO(eaplatanios): Review this module.

pub mod cutile;

/// Reviewed cuTile source digest after merging the compiler feature and the corresponding digest from before
/// the merge (`58b1b8668`). Keep this pair outside the hashed sources to avoid hashing the digest itself.
/// Replace it only after verifying that admission, code generation, the launch ABI and tuning behavior are unchanged.
const CUTILE_LOWERING_COMPATIBILITY: (&str, &str) = (
    "71948b2521b7dfeab29d47fab0322d2ab568fcfe7579f7e20647f3aac538c202",
    "231aa1243c34a2bb9b4800a564436f269912a82c454c0c2d08b971d2ed6ed9fa",
);
