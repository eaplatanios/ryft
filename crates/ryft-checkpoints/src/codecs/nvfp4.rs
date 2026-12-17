//! Encode and decode [block-scaled](super) `NVFP4` arrays on the host.
//!
//! Each block packs 16 [`F4E2M1FN`](ryft_core::DataType::F4E2M1FN) elements into eight bytes, with the first element in
//! the low nibble of each byte. Bit 3 of each code gives the sign. The other three bits select a magnitude from
//! `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. Each block has one [`F8E4M3FN`](ryft_core::DataType::F8E4M3FN) scale. Several blocks
//! can share an additional `f32` outer scale, typically one per expert for weights or one per token for activations.
//!
//! Use [`decode_nvfp4`] to apply both scales. For example, the packed byte `0xba` contains `-1` followed by `-1.5`.
//! With a block scale of `1` and an outer scale of `0.5`, the decoded values are `-0.5` and `-0.75`. To keep the
//! elements quantized and change only their storage layout, use [`unpack_nvfp4_elements`] or [`pack_nvfp4_elements`].
//!
//! To encode a group, construct its [`Nvfp4OuterScale`] and pass it to [`encode_nvfp4`]. The [`Nvfp4ScaleSelection`]
//! rule determines how the encoder chooses a scale for each block within that group.

use std::sync::LazyLock;

use ryft_core::{f4e2m1fn, f8e4m3fn};

use crate::codecs::{CodecError, E4M3_MAXIMUM, E4M3_VALUES};

// TODO(eaplatanios): Review this module.

/// Number of values that share one block scale in the `NVFP4` format.
pub const NVFP4_BLOCK_SIZE: usize = 16;

/// Chooses how [`encode_nvfp4`] fits the largest magnitude of each block to the available element range. The target is
/// approximate because the block scale itself rounds to `F8E4M3FN`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4ScaleSelection {
    /// Target `6`, the largest element magnitude. The released Inkling 2 Mini weights use this rule.
    Six,

    /// Try targets `6` and `4`. Choose `4` only if it gives a strictly smaller sum of absolute reconstruction errors
    /// over the block. A tie keeps `6`. This implements the mean absolute error criterion used by the native activation
    /// kernels because both candidates cover the same 16 values.
    FourOverSix,
}

/// The outer scale shared by one group of `NVFP4` blocks and the factors needed to encode that group.
///
/// Use [`Self::for_weights`] for one expert or [`Self::for_activations`] for one token. Pass the result to
/// [`encode_nvfp4`] and its [`scale`](Self::scale) to [`decode_nvfp4`]. The reference kernels round the factors
/// separately in `f32`. Taking the reciprocal of the stored outer scale can produce different element bytes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Nvfp4OuterScale {
    /// Multiplies each element after applying the block scale during reconstruction.
    scale: f32,

    /// Scales the block maximum when choosing the block scale. This reciprocal rounds independently of `scale`.
    encoder_scale: f32,

    /// Reciprocal of `encoder_scale`, used to convert a rounded block scale back into the original units.
    decoder_scale: f32,
}

impl Nvfp4OuterScale {
    /// Computes the outer scale of a group of weights as `amax / denominator`, where `amax` is the group's largest
    /// magnitude. Inkling 2 Mini uses `2688 = 6 · 448`, the product of the largest element magnitude and the largest
    /// block scale. For an all-zero group, either sign of zero gives a positive zero outer scale and an encoder factor
    /// of `f32::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidValue`] unless `amax` is finite and nonnegative and `denominator` is finite and
    /// positive. The same error applies if the outer scale or the reciprocal of the encoder factor overflows.
    pub fn for_weights(amax: f32, denominator: f32) -> Result<Self, CodecError> {
        if !amax.is_finite() || amax < 0.0 || !denominator.is_finite() || denominator <= 0.0 {
            return Err(CodecError::InvalidValue {
                message: format!(
                    "NVFP4 weight outer scales need a finite non-negative `amax` and a finite positive denominator \
                     but got {amax} and {denominator}",
                ),
            });
        }

        // Normalize negative zero before dividing so an all-zero group saturates at `f32::MAX` for either sign.
        let amax = amax.abs();
        let scale = amax / denominator;
        let encoder_scale = (denominator / amax).min(f32::MAX);
        let decoder_scale = 1.0 / encoder_scale;
        if !scale.is_finite() || !decoder_scale.is_finite() {
            return Err(CodecError::InvalidValue {
                message: "NVFP4 weight outer scale exceeds the finite `f32` range".to_string(),
            });
        }
        Ok(Self { scale, encoder_scale, decoder_scale })
    }

    /// Computes the outer scale for one token's activations as `amax · (1 / 1536)`, where `amax` is the largest
    /// magnitude in `values`. Like the native activation kernels, this uses `1536 = 6 · 256`, leaving the upper part of
    /// the block scale range unused.
    ///
    /// The maximum ignores NaNs and starts at zero, so an empty slice or a slice of only NaNs gives a zero scale. An
    /// infinite magnitude gives an infinite scale. [`encode_nvfp4`] rejects NaN inputs and infinite outer scales.
    pub fn for_activations(values: &[f32]) -> Self {
        let amax = values.iter().fold(0.0f32, |amax, value| amax.max(value.abs()));
        let encoder_scale = (1536.0 / amax).min(f32::MAX);
        Self { scale: amax * (1.0 / 1536.0), encoder_scale, decoder_scale: 1.0 / encoder_scale }
    }

    /// Returns the outer factor that [`decode_nvfp4`] applies after the block scale.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

/// Expands each packed byte into two 4-bit codes, low nibble first. For example, `0xba` becomes `[0x0a, 0x0b]`. The
/// result uses one byte per code, the host layout of an [`F4E2M1FN`](ryft_core::DataType::F4E2M1FN) array. The codes
/// retain their original bits, including the sign of zero. No scales are applied.
pub fn unpack_nvfp4_elements(packed: &[u8]) -> Vec<u8> {
    packed.iter().flat_map(|&byte| [byte & 0x0f, byte >> 4]).collect()
}

/// Packs each pair of `NVFP4` codes into one byte, putting the first code in the low nibble. This reverses
/// [`unpack_nvfp4_elements`] without changing the element values or requiring scales.
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] for an odd number of codes and [`CodecError::InvalidEncoding`] if any code
/// exceeds `0x0f`.
pub fn pack_nvfp4_elements(codes: &[u8]) -> Result<Vec<u8>, CodecError> {
    if !codes.len().is_multiple_of(2) {
        return Err(CodecError::InvalidLayout {
            message: format!("cannot pack an odd number of 4-bit codes ({})", codes.len()),
        });
    }
    if let Some(code) = codes.iter().find(|&&code| code > 0x0f) {
        return Err(CodecError::InvalidEncoding { message: format!("code {code:#04x} does not fit in 4 bits") });
    }
    Ok(codes.as_chunks::<2>().0.iter().map(|pair| pair[0] | (pair[1] << 4)).collect())
}

/// Decodes one group of `NVFP4` blocks, returning the `f32` values in element order.
///
/// Each value is `(element · block_scale) · outer_scale`. Performing both multiplications in this order in `f32`
/// reproduces the reference checkpoint adapter's results bit for bit.
///
/// # Parameters
///
///   - `packed`: Two elements per byte, with the first in the low nibble.
///   - `block_scales`: One `F8E4M3FN` scale byte per 16 elements (eight packed bytes).
///   - `outer_scale`: Factor shared by all blocks in `packed`, as returned by [`Nvfp4OuterScale::scale`].
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] unless each scale has exactly eight packed bytes.
/// [`CodecError::InvalidEncoding`] indicates a nonfinite block scale or one with the sign bit set, including negative
/// zero. [`CodecError::InvalidValue`] indicates a negative or nonfinite outer scale. Both signs of zero are valid for
/// the outer scale.
pub fn decode_nvfp4(packed: &[u8], block_scales: &[u8], outer_scale: f32) -> Result<Vec<f32>, CodecError> {
    if block_scales.len().checked_mul(NVFP4_BLOCK_SIZE / 2) != Some(packed.len()) {
        return Err(CodecError::InvalidLayout {
            message: format!(
                "{} packed NVFP4 bytes hold {} values, which do not match {} block scales of {NVFP4_BLOCK_SIZE} values",
                packed.len(),
                packed.len() * 2,
                block_scales.len(),
            ),
        });
    }
    if !outer_scale.is_finite() || outer_scale < 0.0 {
        return Err(CodecError::InvalidValue {
            message: format!("NVFP4 outer scale must be finite and non-negative but got {outer_scale}"),
        });
    }

    let mut values = Vec::with_capacity(packed.len() * 2);
    for (block, &scale_byte) in packed.as_chunks::<{ NVFP4_BLOCK_SIZE / 2 }>().0.iter().zip(block_scales) {
        let scale = E4M3_VALUES[scale_byte as usize];
        if !scale.is_finite() || scale.is_sign_negative() {
            return Err(CodecError::InvalidEncoding {
                message: format!("NVFP4 block scale byte {scale_byte:#04x} is negative or not finite"),
            });
        }

        for &byte in block {
            values.push(E2M1_VALUES[(byte & 0x0f) as usize] * scale * outer_scale);
            values.push(E2M1_VALUES[(byte >> 4) as usize] * scale * outer_scale);
        }
    }
    Ok(values)
}

/// Quantizes one group of `f32` values into `NVFP4` blocks. Returns the packed element bytes and the block scale bytes
/// in separate vectors. Save the value of [`Nvfp4OuterScale::scale`] for use with [`decode_nvfp4`].
///
/// Each block produces eight packed bytes and one `F8E4M3FN` scale byte. Elements round to the nearest `F4E2M1FN` value
/// with ties to even, saturate at `±6` and retain the sign of zero. The encoder follows the native reference kernels'
/// `f32` operation order, including the pairwise sums used by [`Nvfp4ScaleSelection::FourOverSix`].
///
/// # Parameters
///
///   - `values`: Consecutive blocks of 16 values, all from the same group.
///   - `outer_scale`: Scale computed for the entire group.
///   - `scale_selection`: Rule for choosing each block's scale.
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] if the number of values is not a multiple of 16. Returns
/// [`CodecError::InvalidValue`] if the outer scale is nonfinite or an element is NaN before or after scaling.
pub fn encode_nvfp4(
    values: &[f32],
    outer_scale: Nvfp4OuterScale,
    scale_selection: Nvfp4ScaleSelection,
) -> Result<(Vec<u8>, Vec<u8>), CodecError> {
    if !values.len().is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(CodecError::InvalidLayout {
            message: format!("{} values do not form NVFP4 blocks of {NVFP4_BLOCK_SIZE} values", values.len()),
        });
    }
    if !outer_scale.scale.is_finite() {
        return Err(CodecError::InvalidValue { message: "NVFP4 outer scale must be finite".to_string() });
    }

    // Skip the reconstruction and reduction when only the target of 6 is in use.
    let compare_errors = scale_selection == Nvfp4ScaleSelection::FourOverSix;
    let candidate = |block: &[f32], maximum: f32, target_reciprocal: f32| -> Result<_, CodecError> {
        let scale =
            f8e4m3fn::from_f32((maximum * (outer_scale.encoder_scale * target_reciprocal)).min(E4M3_MAXIMUM)).unwrap();
        let scale_value = scale.to_f32();
        let inverse = (1.0 / (scale_value * outer_scale.decoder_scale)).min(f32::MAX);

        let mut codes = [0u8; NVFP4_BLOCK_SIZE];
        let mut errors = [0.0f32; NVFP4_BLOCK_SIZE];
        for (index, &value) in block.iter().enumerate() {
            // An overflowing scale product gives a zero reciprocal. Multiplying infinity by it produces NaN.
            let element = f4e2m1fn::from_f32(value * inverse)
                .map_err(|_| CodecError::InvalidValue { message: "NVFP4 cannot encode NaN values".to_string() })?;
            codes[index] = element.to_bits();
            if compare_errors {
                errors[index] = ((element.to_f32() * scale_value) * outer_scale.scale - value).abs();
            }
        }

        if compare_errors {
            // A different sum order can change the winning scale. Pair adjacent errors as the native kernel does.
            let mut width = NVFP4_BLOCK_SIZE;
            while width > 1 {
                width /= 2;
                for index in 0..width {
                    errors[index] = errors[2 * index] + errors[2 * index + 1];
                }
            }
        }
        Ok((scale.to_bits(), codes, errors[0]))
    };

    let mut packed = Vec::with_capacity(values.len() / 2);
    let mut block_scales = Vec::with_capacity(values.len() / NVFP4_BLOCK_SIZE);
    for block in values.as_chunks::<NVFP4_BLOCK_SIZE>().0 {
        let maximum = block.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
        let (mut scale, mut codes, error) = candidate(block, maximum, 1.0 / 6.0)?;
        if compare_errors {
            let (four_scale, four_codes, four_error) = candidate(block, maximum, 0.25)?;
            if four_error < error {
                (scale, codes) = (four_scale, four_codes);
            }
        }

        block_scales.push(scale);
        packed.extend(codes.as_chunks::<2>().0.iter().map(|pair| pair[0] | (pair[1] << 4)));
    }
    Ok((packed, block_scales))
}

/// Maps all 16 `F4E2M1FN` codes to their `f32` values, including both signs of zero.
static E2M1_VALUES: LazyLock<[f32; 16]> =
    LazyLock::new(|| std::array::from_fn(|code| f4e2m1fn::from_bits(code as u8).unwrap().to_f32()));

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    // The first two blocks of one output row from the first expert projection in Inkling 2 Mini, layer 0, expert 3.
    const NVFP4_W13_ROW: &[u8] =
        &[0xba, 0x02, 0x2e, 0x40, 0xf5, 0xbc, 0x4d, 0x54, 0x38, 0x1e, 0xd9, 0x64, 0xf8, 0x66, 0x6f, 0xb9];
    const NVFP4_W13_ROW_SCALES: &[u8] = &[0x72, 0x6f];

    // The corresponding row from the second projection uses its own block scales and expert maximum.
    const NVFP4_W2_ROW: &[u8] =
        &[0xcd, 0x36, 0xe1, 0x0a, 0x4a, 0x15, 0x7c, 0xb7, 0x74, 0xec, 0xdd, 0xa2, 0x7a, 0x23, 0xe0, 0x8b];
    const NVFP4_W2_ROW_SCALES: &[u8] = &[0x6b, 0x67];

    // Preserve the exact maxima of both projections for this expert and the denominator shared by the release.
    const NVFP4_W13_AMAX: f32 = f32::from_bits(0x3e28_6dc8);
    const NVFP4_W2_AMAX: f32 = f32::from_bits(0x3e9d_f977);
    const NVFP4_DENOMINATOR: f32 = 2688.0;

    #[test]
    fn test_nvfp4_outer_scale_for_weights() {
        let outer_scale = Nvfp4OuterScale::for_weights(2688.0, 2688.0).unwrap();
        assert_eq!(outer_scale.scale(), 1.0);
        assert_eq!(outer_scale, Nvfp4OuterScale { scale: 1.0, encoder_scale: 1.0, decoder_scale: 1.0 });

        // A zero maximum must leave the encoder factor finite so multiplying a zero weight cannot create NaN.
        assert_eq!(
            Nvfp4OuterScale::for_weights(0.0, 2688.0),
            Ok(Nvfp4OuterScale { scale: 0.0, encoder_scale: f32::MAX, decoder_scale: 1.0 / f32::MAX }),
        );

        assert_eq!(
            Nvfp4OuterScale::for_weights(-1.0, 2688.0),
            Err(CodecError::InvalidValue {
                message: "NVFP4 weight outer scales need a finite non-negative `amax` and a finite positive \
                          denominator but got -1 and 2688"
                    .to_string(),
            }),
        );
        assert_eq!(
            Nvfp4OuterScale::for_weights(1.0, 0.0),
            Err(CodecError::InvalidValue {
                message: "NVFP4 weight outer scales need a finite non-negative `amax` and a finite positive \
                          denominator but got 1 and 0"
                    .to_string(),
            }),
        );

        // A positive finite denominator can still produce an infinite outer scale.
        assert_eq!(
            Nvfp4OuterScale::for_weights(f32::MAX, 0.5),
            Err(CodecError::InvalidValue {
                message: "NVFP4 weight outer scale exceeds the finite `f32` range".to_string(),
            }),
        );
    }

    #[test]
    fn test_nvfp4_outer_scale_for_activations() {
        assert_eq!(
            Nvfp4OuterScale::for_activations(&[0.5, -1536.0, 3.0]),
            Nvfp4OuterScale { scale: 1536.0 * (1.0 / 1536.0), encoder_scale: 1.0, decoder_scale: 1.0 },
        );
        assert_eq!(
            Nvfp4OuterScale::for_activations(&[0.0, -0.0]),
            Nvfp4OuterScale { scale: 0.0, encoder_scale: f32::MAX, decoder_scale: 1.0 / f32::MAX },
        );
    }

    #[test]
    fn test_unpack_nvfp4_elements() {
        assert_eq!(unpack_nvfp4_elements(&[0xba, 0x02, 0x2e]), vec![0x0a, 0x0b, 0x02, 0x00, 0x0e, 0x02]);
        assert_eq!(unpack_nvfp4_elements(&[]), Vec::<u8>::new());
    }

    #[test]
    fn test_pack_nvfp4_elements() {
        assert_eq!(pack_nvfp4_elements(&[0x0a, 0x0b, 0x02, 0x00, 0x0e, 0x02]), Ok(vec![0xba, 0x02, 0x2e]));
        assert_eq!(pack_nvfp4_elements(&unpack_nvfp4_elements(NVFP4_W13_ROW)), Ok(NVFP4_W13_ROW.to_vec()));

        assert_eq!(
            pack_nvfp4_elements(&[1, 2, 3]),
            Err(CodecError::InvalidLayout { message: "cannot pack an odd number of 4-bit codes (3)".to_string() }),
        );
        assert_eq!(
            pack_nvfp4_elements(&[1, 0x10]),
            Err(CodecError::InvalidEncoding { message: "code 0x10 does not fit in 4 bits".to_string() }),
        );
    }

    #[test]
    fn test_decode_nvfp4() {
        // Read low nibbles first. The codes `a, b, 2, 0, e, 7, 8` give -1, -1.5, 1, 0, -4, 6 and negative zero. The
        // block scale `0x38` is 1, so the outer scale of 0.5 halves each value and preserves the sign of zero.
        let packed = [0xba, 0x02, 0x7e, 0x08, 0x00, 0x00, 0x00, 0x00];
        let values = decode_nvfp4(&packed, &[0x38], 0.5).unwrap();
        assert_eq!(values, [-0.5, -0.75, 0.5, 0.0, -2.0, 3.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(values[6].to_bits(), (-0f32).to_bits());

        assert_eq!(
            decode_nvfp4(&packed, &[0x38, 0x38], 0.5),
            Err(CodecError::InvalidLayout {
                message: "8 packed NVFP4 bytes hold 16 values, which do not match 2 block scales of 16 values"
                    .to_string(),
            }),
        );

        // Reject both a negative scale (`0xb8`) and a NaN scale (`0x7f`).
        assert_eq!(
            decode_nvfp4(&packed, &[0xb8], 0.5),
            Err(CodecError::InvalidEncoding {
                message: "NVFP4 block scale byte 0xb8 is negative or not finite".to_string(),
            }),
        );
        assert_eq!(
            decode_nvfp4(&packed, &[0x7f], 0.5),
            Err(CodecError::InvalidEncoding {
                message: "NVFP4 block scale byte 0x7f is negative or not finite".to_string(),
            }),
        );

        assert_eq!(
            decode_nvfp4(&packed, &[0x38], f32::INFINITY),
            Err(CodecError::InvalidValue {
                message: "NVFP4 outer scale must be finite and non-negative but got inf".to_string(),
            }),
        );
    }

    #[test]
    fn test_decode_nvfp4_released_weights() {
        let outer_scale = Nvfp4OuterScale::for_weights(NVFP4_W13_AMAX, NVFP4_DENOMINATOR).unwrap();
        let values = decode_nvfp4(NVFP4_W13_ROW, NVFP4_W13_ROW_SCALES, outer_scale.scale()).unwrap();
        assert_eq!(values.len(), 32);

        // The first byte `0xba` gives -1 and -1.5 in that order. The scale `0x72` multiplies both by 160 before the
        // decoder applies the expert's outer scale.
        assert_eq!(values[0], -160.0 * (NVFP4_W13_AMAX / 2688.0));
        assert_eq!(values[1], -1.5 * 160.0 * (NVFP4_W13_AMAX / 2688.0));
        assert!(values.iter().all(|value| value.abs() <= NVFP4_W13_AMAX));
    }

    #[test]
    fn test_encode_nvfp4() {
        // Both scales are 1, so the packed bytes expose ties to even and the sign of zero directly.
        let outer_scale = Nvfp4OuterScale::for_weights(2688.0, 2688.0).unwrap();
        let values = [6.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -5.5, 0.3, -0.2, 2.4, 3.6, 4.9, 0.0];
        assert_eq!(
            encode_nvfp4(&values, outer_scale, Nvfp4ScaleSelection::Six),
            Ok((vec![0x87, 0x20, 0x42, 0x64, 0xf6, 0x81, 0x64, 0x06], vec![0x38])),
        );

        // A zero scale is valid for an all-zero block, including when both candidate scales are zero.
        assert_eq!(
            encode_nvfp4(&[0.0; 16], Nvfp4OuterScale::for_activations(&[0.0; 16]), Nvfp4ScaleSelection::FourOverSix),
            Ok((vec![0x00; 8], vec![0x00])),
        );

        assert_eq!(
            encode_nvfp4(&values[..15], outer_scale, Nvfp4ScaleSelection::Six),
            Err(CodecError::InvalidLayout { message: "15 values do not form NVFP4 blocks of 16 values".to_string() }),
        );
        assert_eq!(
            encode_nvfp4(&[f32::NAN; 16], outer_scale, Nvfp4ScaleSelection::Six),
            Err(CodecError::InvalidValue { message: "NVFP4 cannot encode NaN values".to_string() }),
        );
    }

    #[test]
    fn test_encode_nvfp4_outer_scale() {
        // The sign of a zero magnitude does not affect the scale, but each element keeps its own sign.
        let scale = Nvfp4OuterScale::for_weights(-0.0, 2688.0).unwrap();
        assert_eq!(scale.scale().to_bits(), 0f32.to_bits());
        assert_eq!(encode_nvfp4(&[-0.0; 16], scale, Nvfp4ScaleSelection::Six), Ok((vec![0x88; 8], vec![0x00])));

        let values = [f32::INFINITY; 16];
        let scale = Nvfp4OuterScale::for_activations(&values);
        assert_eq!(
            encode_nvfp4(&values, scale, Nvfp4ScaleSelection::FourOverSix),
            Err(CodecError::InvalidValue { message: "NVFP4 outer scale must be finite".to_string() }),
        );

        // The scale product overflows, so the encoder multiplies infinity by zero and must reject the resulting NaN.
        let scale = Nvfp4OuterScale::for_weights(1e38, 1.0).unwrap();
        assert_eq!(
            encode_nvfp4(&values, scale, Nvfp4ScaleSelection::Six),
            Err(CodecError::InvalidValue { message: "NVFP4 cannot encode NaN values".to_string() }),
        );
    }

    #[test]
    fn test_encode_nvfp4_four_over_six() {
        // Target 4 gives a unit scale and reconstructs 4, 2 and 1 exactly. Target 6 rounds the scale up to 0.6875.
        let mut values = [0.0f32; 16];
        values[0] = 4.0;
        values[1] = 2.0;
        values[2] = 1.0;

        let outer_scale = Nvfp4OuterScale::for_weights(2688.0, 2688.0).unwrap();
        let (six_packed, six_scales) = encode_nvfp4(&values, outer_scale, Nvfp4ScaleSelection::Six).unwrap();
        let (four_packed, four_scales) = encode_nvfp4(&values, outer_scale, Nvfp4ScaleSelection::FourOverSix).unwrap();
        assert_eq!(decode_nvfp4(&four_packed, &four_scales, 1.0).unwrap()[..3], [4.0, 2.0, 1.0]);
        assert_eq!(four_scales, vec![0x38]);
        assert_eq!(six_scales, vec![0x33]);
        assert_eq!(decode_nvfp4(&six_packed, &six_scales, 1.0).unwrap()[..3], [4.125, 2.0625, 1.03125]);

        // Both scales encode 6 and 3 exactly. A tie favors the unit scale for target 6 over 1.5 for target 4.
        let mut values = [0.0f32; 16];
        values[0] = 6.0;
        values[1] = 3.0;
        let (_, scales) = encode_nvfp4(&values, outer_scale, Nvfp4ScaleSelection::FourOverSix).unwrap();
        assert_eq!(scales, [0x38]);
    }

    #[test]
    fn test_encode_nvfp4_released_weights() {
        // Reuse each projection's released outer scale. Both the packed bytes and the block scales must round-trip.
        for (packed, scales, amax) in
            [(NVFP4_W13_ROW, NVFP4_W13_ROW_SCALES, NVFP4_W13_AMAX), (NVFP4_W2_ROW, NVFP4_W2_ROW_SCALES, NVFP4_W2_AMAX)]
        {
            let outer_scale = Nvfp4OuterScale::for_weights(amax, NVFP4_DENOMINATOR).unwrap();
            let values = decode_nvfp4(packed, scales, outer_scale.scale()).unwrap();
            assert_eq!(
                encode_nvfp4(&values, outer_scale, Nvfp4ScaleSelection::Six),
                Ok((packed.to_vec(), scales.to_vec())),
            );
        }
    }
}
