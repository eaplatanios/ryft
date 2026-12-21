#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
)]

//! Facade crate for Ryft, providing tracing, automatic differentiation, portable kernels, and compiler and runtime
//! integrations through a single entry point. This crate unconditionally re-exports the root APIs of [`core`] and
//! [`macros`], together with the [`core`], [`kernels`], and [`macros`] module namespaces.
//!
//! The [Ryft guide][guide] teaches the framework step by step. Start with [Installation][guide-installation] and the
//! [Quickstart][guide-quickstart].
//!
//! Ryft enables `xla`, `checkpoints`, `optimizers`, `tokenizers` and `renderers` by default. Use `ryft::tokenizers` to
//! encode text and decode token sequences, and `ryft::renderers` to turn conversations into tokens for a language
//! model. The `ryft::optimizers` module provides gradient transformations and optimizers.
//!
//! Use `ryft::checkpoints` to save and restore training state with safetensors. With `xla`, you can save and restore
//! device arrays directly. The `object-store` and `zarr` features enable `checkpoints` and add object storage and Zarr
//! support, respectively. Enable `zstd` to compress Zarr chunks with Zstandard.
//!
//! The `cuda` and `rocm` features expose the GPU launchers through `ryft::cuda` and `ryft::rocm`. Disable default
//! features to use either launcher without XLA. The `xla` feature exposes `ryft::xla`, `ryft::mlir` and `ryft::pjrt`
//! and adds the XLA adapters for the enabled launchers.
//!
//! The `cuda-12` and `cuda-13` features enable `cuda` and `xla` and select the corresponding CUDA PJRT plugin.
//! The `rocm-10` feature enables `rocm` and `xla` and selects the ROCm PJRT plugin. The `cutile` feature enables
//! `cuda` and `xla` and adds the cuTile compiler. The `mosaic` feature enables XLA and exposes `ryft::mosaic`.
//!
//! The `triton` feature exposes `ryft::triton`. Enable `cuda`, `rocm` or both to select the artifact backends and
//! `xla` for their XLA integration. For example, `triton,cuda-13,rocm` lets the CUDA 13 archive compile both NVIDIA
//! and AMD kernels without installing the ROCm PJRT plugin.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-installation]: https://platanios.ai/ryft/getting-started/installation.html
//! [guide-quickstart]: https://platanios.ai/ryft/getting-started/quickstart.html

pub use ryft_core as core;
pub use ryft_kernels as kernels;
pub use ryft_macros as macros;

pub use ryft_core::*;
pub use ryft_macros::*;

#[cfg(feature = "checkpoints")]
pub use ryft_checkpoints::{self as checkpoints, Checkpointable};

#[cfg(feature = "optimizers")]
pub use ryft_optimizers as optimizers;

#[cfg(feature = "tokenizers")]
pub use ryft_tokenizers as tokenizers;

#[cfg(feature = "renderers")]
pub use ryft_renderers as renderers;

#[cfg(feature = "ryft-mlir")]
pub use ryft_mlir as mlir;

#[cfg(feature = "ryft-pjrt")]
pub use ryft_pjrt as pjrt;

#[cfg(feature = "xla")]
pub use ryft_xla as xla;

#[cfg(feature = "cuda")]
pub use ryft_cuda as cuda;

#[cfg(feature = "rocm")]
pub use ryft_rocm as rocm;

#[cfg(feature = "mosaic")]
pub use ryft_mosaic as mosaic;

#[cfg(feature = "triton")]
pub use ryft_triton as triton;
