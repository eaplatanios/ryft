#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg"
)]

//! Mosaic compiler adapters over backend-independent Ryft kernel definitions.
//!
//! The GPU adapter emits checked compiler input. Execution, buffers, native compilation caches, and executable
//! persistence belong to the execution integration. The optional `xla` feature adds the XLA integration in the `xla`
//! module. Without it, this crate does not depend on XLA execution or PJRT.

// TODO(eaplatanios): Review this module.

pub mod kernels;
#[cfg(feature = "xla")]
pub mod xla;
