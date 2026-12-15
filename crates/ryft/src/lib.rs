#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
)]

//! Facade crate for Ryft, providing tracing, automatic differentiation, portable kernels, and compiler and runtime
//! integrations through a single entry point. This crate unconditionally re-exports the root APIs of [`core`] and
//! [`macros`], together with the [`core`], [`kernels`], and [`macros`] module namespaces.
//!
//! The default `xla` feature exposes `ryft::xla`, `ryft::mlir`, and `ryft::pjrt`. To use the CUDA launcher through
//! `ryft::cuda` without XLA, disable default features and enable `cuda`. The `cutile` feature enables both `cuda` and
//! `xla` and adds the cuTile compiler and its XLA integration. The `mosaic` and `triton` features expose their
//! compilers and XLA integrations through `ryft::mosaic` and `ryft::triton`, respectively.

pub use ryft_core as core;
pub use ryft_kernels as kernels;
pub use ryft_macros as macros;

pub use ryft_core::*;
pub use ryft_macros::*;

#[cfg(feature = "ryft-mlir")]
pub use ryft_mlir as mlir;

#[cfg(feature = "ryft-pjrt")]
pub use ryft_pjrt as pjrt;

#[cfg(feature = "xla")]
pub use ryft_xla as xla;

#[cfg(feature = "cuda")]
pub use ryft_cuda as cuda;

#[cfg(feature = "mosaic")]
pub use ryft_mosaic as mosaic;

#[cfg(feature = "triton")]
pub use ryft_triton as triton;
