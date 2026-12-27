//! Encode and decode block-scaled checkpoint arrays on the host.
//!
//! To save `f32` weights, use [`encode_nvfp4`], [`encode_mxfp8`] or [`encode_mxfp4`]. Each encoder returns two byte
//! vectors, one for the elements and one for the block scales. Keep both in the same block order. Quantization can lose
//! precision even when every value fits in the available range.
//!
//! - In [`NVFP4`](nvfp4), each block packs 16 elements into eight bytes and stores one scale byte. Pass one group of
//!   blocks at a time to [`encode_nvfp4`] and save the group's `f32` outer scale alongside the two vectors. A group
//!   typically holds the weights of one expert or the activations of one token. Both support either rule for choosing
//!   the block scales. [`Six`](ryft_core::Nvfp4ScaleSelection::Six) targets a maximum element magnitude of `6`, as in
//!   the released Inkling 2 Mini weights. [`FourOverSix`](ryft_core::Nvfp4ScaleSelection::FourOverSix) also tries `4`
//!   and keeps it only if it reduces the reconstruction error.
//! - In [`MXFP8`](mxfp8), each block stores 32 element bytes and one biased exponent byte. The encoder rounds the scale
//!   up to the smallest power of two that fits the block.
//! - In [`MXFP4`](mxfp4), each block packs 32 `F4E2M1FN` elements into 16 bytes and stores one biased exponent byte.
//!   The encoder chooses the scale the same way as for `MXFP8`.
//!
//! To load weights as `f32`, pass both vectors to the matching decoder. [`decode_nvfp4`] also takes the group's outer
//! scale and computes `(element · block_scale) · outer_scale`. [`decode_mxfp8`] and [`decode_mxfp4`] compute
//! `element · 2^(exponent − 127)` for each element in the block.
//!
//! The encoders follow the native reference kernels' `f32` operation order. This makes them useful for checking
//! [`BlockQuantize`](ryft_core::BlockQuantize) and [`block_scaled_dot`](ryft_core::block_scaled_dot) in compiled
//! programs. The tests decode blocks from both expert projections in the Inkling 2 Mini release and check that encoding
//! them again reproduces every element and scale byte.

use std::sync::LazyLock;

use thiserror::Error;

use ryft_core::{f4e2m1fn, f8e4m3fn};

pub mod mxfp4;
pub mod mxfp8;
pub mod nvfp4;

pub use mxfp4::{MXFP4_BLOCK_SIZE, decode_mxfp4, encode_mxfp4};
pub use mxfp8::{MXFP8_BLOCK_SIZE, decode_mxfp8, encode_mxfp8};
pub use nvfp4::{NVFP4_BLOCK_SIZE, Nvfp4OuterScale, decode_nvfp4, encode_nvfp4};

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

/// Maps all 16 `F4E2M1FN` codes of `NVFP4` and `MXFP4` elements to their `f32` values, including both signs of zero.
static E2M1_VALUES: LazyLock<[f32; 16]> =
    LazyLock::new(|| std::array::from_fn(|code| f4e2m1fn::from_bits(code as u8).unwrap().to_f32()));
