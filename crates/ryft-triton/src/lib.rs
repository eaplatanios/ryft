#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg"
)]

//! Triton compilation of verified Ryft kernels.
//!
//! [`kernels`] owns typed TTIR lowering and the linked `ryft-xla-sys` native compiler bridge. Compilation does not
//! create a GPU context. Enable `cuda` for PTX, `rocm` for AMD HSA code objects or both for cross-compilation.
//! With neither feature, you can still inspect compiler reports and recorded configurations.
//!
//! The `xla` feature adds XLA integration for the selected backends. The `cuda-12`, `cuda-13` and `rocm-10` features
//! enable the corresponding backend, XLA integration and PJRT plugin. On Linux they also select a native archive.

pub mod kernels;

#[cfg(feature = "xla")]
pub mod xla;
