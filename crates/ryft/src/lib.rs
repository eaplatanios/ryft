#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-mark.svg"
)]

//! Facade crate for Ryft, providing tracing, automatic differentiation, portable kernels, and compiler and runtime
//! integrations through a single entry point. This crate unconditionally re-exports the root APIs of [`core`] and
//! [`macros`], together with the [`core`], [`kernels`], and [`macros`] module namespaces. The `xla` Cargo feature
//! additionally exposes the `ryft::xla`, `ryft::mlir`, and `ryft::pjrt` namespaces, and the `cutile` feature exposes
//! `ryft::cuda` with its cuTile kernel compiler and XLA integration.

pub use ryft_core as core;
pub use ryft_kernels as kernels;
pub use ryft_macros as macros;

pub use ryft_core::*;
pub use ryft_macros::*;

#[cfg(feature = "cutile")]
pub use ryft_cuda as cuda;

#[cfg(feature = "ryft-mlir")]
pub use ryft_mlir as mlir;

#[cfg(feature = "ryft-pjrt")]
pub use ryft_pjrt as pjrt;

#[cfg(feature = "xla")]
pub use ryft_xla as xla;
