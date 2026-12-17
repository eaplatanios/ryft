//! Convert between the block-scaled bytes in a checkpoint and `f32` values on the host.
//!
//! To import a weight array, read the element bytes and the scale bytes in the same block order. Each scale applies to
//! a fixed number of consecutive elements. The checkpoint format determines how to combine them.
//!
//! - In [`NVFP4`](nvfp4), eight packed bytes hold 16 elements. Each block has one scale byte. A group of blocks, such
//!   as the weights of one expert or the activations of one token, also shares an `f32` outer scale. Pass one group at
//!   a time to [`decode_nvfp4`] to compute `(element · block_scale) · outer_scale`.
//! - In [`MXFP8`](mxfp8), each block holds 32 element bytes and one biased exponent byte. [`decode_mxfp8`] computes
//!   `element · 2^(exponent − 127)` for each element in the block.
//!
//! To export trained weights, use [`encode_nvfp4`] or [`encode_mxfp8`] to produce separate vectors of element and scale
//! bytes. Keep the outer scale for each `NVFP4` group alongside those vectors. Quantization can lose precision even
//! when a block fits in the available range.
//!
//! For `NVFP4` weights, [`Nvfp4ScaleSelection::Six`] targets a maximum element magnitude of `6`. For activations,
//! [`Nvfp4ScaleSelection::FourOverSix`] also tries `4` and keeps it only if it reduces the reconstruction error. For
//! `MXFP8`, the encoder rounds the scale up to the smallest power of two that fits the block.
//!
//! The encoders follow the native reference kernels' `f32` operation order. This makes them useful for checking
//! [`BlockQuantize`](ryft_core::BlockQuantize) and [`block_scaled_dot`](ryft_core::block_scaled_dot) in compiled
//! programs. The scale rules reproduce the bytes of the Inkling 2 Mini release. The tests decode blocks from both
//! expert projections and check that encoding them again reproduces every element and scale byte.

use std::sync::LazyLock;

use ryft_core::f8e4m3fn;
use thiserror::Error;

pub mod mxfp8;
pub mod nvfp4;

pub use mxfp8::{MXFP8_BLOCK_SIZE, decode_mxfp8, encode_mxfp8};
pub use nvfp4::{
    NVFP4_BLOCK_SIZE, Nvfp4OuterScale, Nvfp4ScaleSelection, decode_nvfp4, encode_nvfp4, pack_nvfp4_elements,
    unpack_nvfp4_elements,
};

// TODO(eaplatanios): Review this module.

/// Describes a mismatch in block lengths, an invalid byte encoding or a value the codec cannot represent.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CodecError {
    #[error("invalid block-scaled layout: {message}")]
    InvalidLayout { message: String },

    #[error("invalid block-scaled encoding: {message}")]
    InvalidEncoding { message: String },

    #[error("invalid value for block-scaled quantization: {message}")]
    InvalidValue { message: String },
}

/// Largest finite `F8E4M3FN` magnitude for both `NVFP4` block scales and `MXFP8` elements.
const E4M3_MAXIMUM: f32 = 448.0;

/// Maps each `F8E4M3FN` byte to its `f32` value. Both `0x7f` and `0xff` map to NaN.
static E4M3_VALUES: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|byte| f8e4m3fn::from_bits(byte as u8).to_f32()));
