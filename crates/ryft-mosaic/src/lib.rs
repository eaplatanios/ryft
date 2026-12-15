#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg"
)]

//! Mosaic compilers over backend-independent Ryft kernel definitions.
//!
//! Use the GPU [compiler](kernels::gpu::Compiler) to lower a [verified kernel](ryft_kernels::VerifiedKernel)
//! for a specific [target](kernels::gpu::Target). The execution integration owns device buffers, native compilation
//! caches and executable persistence. The default build has no dependency on XLA execution or PJRT.
#![cfg_attr(
    feature = "xla",
    doc = "The `xla` feature provides the [custom call adapter](xla::MosaicGpuCustomCallAdapter)."
)]

// TODO(eaplatanios): Review this module.

pub mod kernels;
#[cfg(feature = "xla")]
pub mod xla;
