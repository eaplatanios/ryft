#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
)]

//! Facade crate for Ryft, providing tracing, automatic differentiation, portable kernels, and compiler and runtime
//! integrations through a single entry point. This crate unconditionally re-exports the root APIs of [`core`] and
//! [`macros`], together with the [`core`], [`kernels`], and [`macros`] module namespaces.
//!
//! The `cuda` feature exposes the CUDA launcher through `ryft::cuda`. Disable default features to use the launcher
//! without XLA. The default `xla` feature exposes `ryft::xla`, `ryft::mlir`, and `ryft::pjrt` and adds the XLA adapter
//! when `cuda` is enabled.
//!
//! The `cuda-12` and `cuda-13` features enable `cuda` and `xla` and select the corresponding CUDA PJRT plugin.
//! The `cutile` feature enables `cuda` and `xla` and adds the cuTile compiler.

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
