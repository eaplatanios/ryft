#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-triton.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-triton.svg"
)]

//! Direct Triton compilation of verified Ryft kernels.
//!
//! [`kernels`] owns typed TTIR lowering and the linked `ryft-xla-sys` native compiler bridge. Compilation does not
//! create a GPU context. Concrete platform artifacts retain their existing launcher and ownership contracts. The
//! optional `xla` feature adds the XLA integration in the `xla` module, which embeds compiled kernels in XLA programs
//! through the CUDA and ROCm artifact embeddings.

// TODO(eaplatanios): Review this module.

pub mod kernels;
#[cfg(feature = "xla")]
pub mod xla;
