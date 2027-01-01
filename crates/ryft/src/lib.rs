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
//! Ryft enables only `xla` by default. The `optimizers` feature exposes gradient transformations and optimizers
//! through `ryft::optimizers`.
//!
//! The `checkpoints` feature exposes `ryft::checkpoints`, which saves and restores training state with safetensors.
//! With `xla`, you can save and restore device arrays directly. The `zarr` feature enables `checkpoints` and adds
//! Zarr support. Enable `zstd` to compress Zarr chunks with Zstandard. The `object-store` feature exposes
//! `ryft::ObjectStoreFileSystem`, which stores files and checkpoints in object stores such as S3. Enable `s3` to open
//! `s3://` URLs with [`FileSystemPath::parse`]. The `hugging-face` feature exposes `ryft::HuggingFaceFileSystem`, which
//! reads and writes models and datasets on the Hugging Face Hub. Enable `checkpoints` separately for checkpointing.
//!
//! The `datasets` feature exposes `ryft::datasets`, which shuffles, packs and loads training examples. It reads JSON
//! Lines, Parquet and Arrow files. With `hugging-face`, it also opens datasets on the Hugging Face Hub by their names.
//! With `xla`, it places batches on devices, and with `checkpoints`, it saves the position of a loader.
//!
//! The `sequences` feature exposes `ryft::sequences`, which encodes and decodes text with the tokenizer of a language
//! model and renders conversations in the format that a chat model expects. It needs no native library.
//!
//! The `models` feature exposes `ryft::models` for training and running language models. Enable `mosaic` as well
//! to select the Mosaic GPU kernels for grouped `NVFP4` projections.
//!
//! The `cuda` and `rocm` features expose the GPU launchers through `ryft::cuda` and `ryft::rocm`. Disable default
//! features to use either launcher without XLA. The `xla` feature exposes `ryft::xla`, `ryft::mlir` and `ryft::pjrt`
//! and adds the XLA adapters for the enabled launchers.
//!
//! The `cuda-12` and `cuda-13` features enable `cuda` and `xla` and select the corresponding CUDA PJRT plugin. The
//! `rocm-10` feature enables `rocm` and `xla` and selects the ROCm PJRT plugin. The `cutile` feature enables `cuda` and
//! `xla` and adds the cuTile compiler. The `ptx` feature enables `cuda` and adds `ryft::cuda::kernels::ptx` for writing
//! CUDA kernels in Rust, at the level of PTX instructions. The `mosaic` feature enables XLA and exposes `ryft::mosaic`,
//! including builders for scheduling individual loops.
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

#[cfg(feature = "datasets")]
pub use ryft_datasets as datasets;

#[cfg(feature = "sequences")]
pub use ryft_sequences as sequences;

#[cfg(feature = "models")]
pub use ryft_models as models;

#[cfg(feature = "optimizers")]
pub use ryft_optimizers as optimizers;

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
