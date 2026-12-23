#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg"
)]

#[cfg(any(
    feature = "cuda-12",
    feature = "cuda-13",
    feature = "rocm-10",
    feature = "tpu",
    feature = "neuron",
    feature = "metal",
    feature = "mps",
))]
use std::path::PathBuf;

// Resolve the native archive's Zstandard references even when no other Rust dependency uses Zstandard.
use zstd_sys as _;

/// Returns the path of the CUDA 12 PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_CUDA_12_LIB`, a download or a source build. In a documentation build, where `DOCS_RS` is set,
/// this is a non-existent placeholder path and loading it fails.
#[cfg(feature = "cuda-12")]
pub fn pjrt_cuda_12_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_CUDA_12"))
}

/// Returns the path of the CUDA 13 PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_CUDA_13_LIB`, a download or a source build. In a documentation build, where `DOCS_RS` is set,
/// this is a non-existent placeholder path and loading it fails.
#[cfg(feature = "cuda-13")]
pub fn pjrt_cuda_13_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_CUDA_13"))
}

/// Returns the path of the ROCm 10 PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_ROCM_10_LIB`, a download or a source build. In a documentation build, where `DOCS_RS` is set,
/// this is a non-existent placeholder path and loading it fails.
#[cfg(feature = "rocm-10")]
pub fn pjrt_rocm_10_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_ROCM_10"))
}

/// Returns the path of the TPU PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_TPU_LIB` or a download. In a documentation build, where `DOCS_RS` is set, this is a non-existent
/// placeholder path and loading it fails.
#[cfg(feature = "tpu")]
pub fn pjrt_tpu_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_TPU"))
}

/// Returns the path of the AWS Neuron PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_NEURON_LIB` or a download. In a documentation build, where `DOCS_RS` is set, this is a non-existent
/// placeholder path and loading it fails.
#[cfg(feature = "neuron")]
pub fn pjrt_neuron_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_NEURON"))
}

/// Returns the path of the Metal PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_METAL_LIB` or a download. In a documentation build, where `DOCS_RS` is set, this is a non-existent
/// placeholder path and loading it fails.
#[cfg(feature = "metal")]
pub fn pjrt_metal_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_METAL"))
}

/// Returns the path of the MPS PJRT plugin shared library that the build script resolved from
/// `PJRT_PLUGIN_MPS_LIB` or a download. In a documentation build, where `DOCS_RS` is set, this is a non-existent
/// placeholder path and loading it fails.
#[cfg(feature = "mps")]
pub fn pjrt_mps_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_MPS"))
}

pub mod bindings;
pub mod distributed;
pub mod mlir;
pub mod profiler;
pub mod protos;
pub mod triton;

/// OpenXLA source revision used to build this crate's native XLA and PJRT artifacts.
pub const XLA_COMMIT: &str = env!("RYFT_XLA_COMMIT");

/// Number of the native build for [`XLA_COMMIT`]. It changes when the artifacts are rebuilt from the same revision with
/// different contents, for example because of a new patch.
pub const XLA_BUILD: &str = env!("RYFT_XLA_BUILD");

/// JAX source revision paired with [`XLA_COMMIT`] by this crate's native build.
pub const JAX_COMMIT: &str = env!("RYFT_JAX_COMMIT");

/// Expected Triton source revision for [`XLA_COMMIT`]. The native build verifies this pin against the OpenXLA source
/// tree and uses the verified revision in [`triton::RYFT_XLA_Triton_Get_Versions`].
pub const TRITON_COMMIT: &str = env!("RYFT_TRITON_COMMIT");
