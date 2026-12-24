#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg"
)]

//! Triton compilation of verified Ryft kernels.
//!
//! For a step-by-step introduction, read [Triton][guide-triton] in the [Ryft guide][guide].
//!
//! [`kernels`] owns typed TTIR lowering and the linked `ryft-xla-sys` native compiler bridge. Compilation
//! does not create a GPU context. Enable `cuda` for PTX and cubins, `rocm` for AMD HSA code objects or both for
//! cross-compilation. With neither feature, you can still inspect compiler reports and recorded configurations.
//!
//! The `xla` feature adds XLA integration for the selected backends. The `cuda-12`, `cuda-13` and `rocm-10` features
//! enable the corresponding backend, XLA integration and PJRT plugin. On Linux they also select a native archive.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-triton]: https://platanios.ai/ryft/kernels/triton.html

pub mod kernels;

#[cfg(feature = "xla")]
pub mod xla;
