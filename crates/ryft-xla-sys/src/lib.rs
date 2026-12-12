#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-sys.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-xla-sys.svg"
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

#[cfg(feature = "cuda-12")]
pub fn pjrt_cuda_12_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_CUDA_12"))
}

#[cfg(feature = "cuda-13")]
pub fn pjrt_cuda_13_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_CUDA_13"))
}

#[cfg(feature = "rocm-10")]
pub fn pjrt_rocm_10_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_ROCM_10"))
}

#[cfg(feature = "tpu")]
pub fn pjrt_tpu_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_TPU"))
}

#[cfg(feature = "neuron")]
pub fn pjrt_neuron_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_NEURON"))
}

#[cfg(feature = "metal")]
pub fn pjrt_metal_plugin_path() -> PathBuf {
    PathBuf::from(env!("RYFT_PJRT_PLUGIN_METAL"))
}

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

/// JAX source revision paired with [`XLA_COMMIT`] by this crate's native build.
pub const JAX_COMMIT: &str = env!("RYFT_JAX_COMMIT");

/// Expected Triton source revision for [`XLA_COMMIT`]. The native build verifies this pin against the OpenXLA source
/// tree and uses the verified revision in [`triton::RYFT_XLA_Triton_Get_Versions`].
pub const TRITON_COMMIT: &str = env!("RYFT_TRITON_COMMIT");
