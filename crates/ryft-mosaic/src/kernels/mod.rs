//! Target-specific Mosaic lowering of portable kernel programs.
//!
//! Choose a [GPU target](gpu::Target) and pass a [verified kernel](ryft_kernels::VerifiedKernel) to the
//! [compiler](gpu::Compiler) to inspect the generated MLIR or produce binary Mosaic GPU source.
#![cfg_attr(
    feature = "xla",
    doc = "Use the [XLA adapter](crate::xla::MosaicGpuCustomCallAdapter) to embed that source."
)]

// TODO(eaplatanios): Review this module.

pub mod gpu;
