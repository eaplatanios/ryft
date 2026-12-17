//! Encode and decode [block-scaled](super) `MXFP8` arrays on the host.
//!
//! Each block of 32 [`F8E4M3FN`](ryft_core::DataType::F8E4M3FN) elements shares one scale. [`encode_mxfp8`] stores the
//! scale as a single biased exponent byte. [`decode_mxfp8`] subtracts the bias of 127 and multiplies each element by
//! the resulting power of two. For example, a scale byte of `126` halves every element in the block.
//!
//! The encoder rounds the scale up to fit the largest magnitude in the block, as in
//! [`BlockScaleRule::RoundUp`](ryft_core::BlockScaleRule::RoundUp). For a maximum of `448` the scale is `1`. Raising
//! the maximum to `449` doubles the scale, even though the two maxima have the same exponent. Keeping only the exponent
//! of the maximum would miss that change.

use ryft_core::f8e4m3fn;

use crate::codecs::{CodecError, E4M3_MAXIMUM, E4M3_VALUES};

// TODO(eaplatanios): Review this module.

/// Number of values that share one block scale in the `MXFP8` format.
pub const MXFP8_BLOCK_SIZE: usize = 32;

/// Returns the decoded values in element order, computing `element · 2^(exponent − 127)` in `f32` for each value. A
/// valid element and scale can still produce infinity if their product overflows `f32`.
///
/// # Parameters
///
///   - `elements`: One `F8E4M3FN` byte per value.
///   - `scale_exponents`: One biased exponent byte per block of 32 values.
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] unless each scale has exactly 32 elements. Returns
/// [`CodecError::InvalidEncoding`] for a NaN element or the reserved NaN exponent byte `255`.
pub fn decode_mxfp8(elements: &[u8], scale_exponents: &[u8]) -> Result<Vec<f32>, CodecError> {
    if scale_exponents.len().checked_mul(MXFP8_BLOCK_SIZE) != Some(elements.len()) {
        return Err(CodecError::InvalidLayout {
            message: format!(
                "{} MXFP8 values do not match {} block scales of {MXFP8_BLOCK_SIZE} values",
                elements.len(),
                scale_exponents.len(),
            ),
        });
    }

    let mut values = Vec::with_capacity(elements.len());
    for (block, &exponent) in elements.as_chunks::<MXFP8_BLOCK_SIZE>().0.iter().zip(scale_exponents) {
        if exponent == 255 {
            return Err(CodecError::InvalidEncoding {
                message: "MXFP8 scale exponent byte 0xff encodes NaN".to_string(),
            });
        }

        let scale = (f32::from(exponent) - 127.0).exp2();
        for &byte in block {
            let element = E4M3_VALUES[byte as usize];
            if !element.is_finite() {
                return Err(CodecError::InvalidEncoding {
                    message: format!("MXFP8 element byte {byte:#04x} is not finite"),
                });
            }
            values.push(element * scale);
        }
    }
    Ok(values)
}

/// Quantizes `values` into `MXFP8` blocks. The first vector holds the element bytes and the second holds one biased
/// exponent per block.
///
/// For each block of 32 values, let `amax` be its largest magnitude. The scale is the smallest power of two at least as
/// large as `amax / 448`, clamped to `[2^-127, 2^127]`. An all-zero block uses `2^-127` (exponent byte `0`). A block
/// containing infinity uses `2^127` (exponent byte `254`).
///
/// The encoder multiplies each value by the reciprocal scale in `f32`, clamps the result to `[-448, 448]` and rounds to
/// the nearest `F8E4M3FN` element with ties to even.
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] if the number of values is not a multiple of 32 and
/// [`CodecError::InvalidValue`] if any value is NaN.
pub fn encode_mxfp8(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>), CodecError> {
    if !values.len().is_multiple_of(MXFP8_BLOCK_SIZE) {
        return Err(CodecError::InvalidLayout {
            message: format!("{} values do not form MXFP8 blocks of {MXFP8_BLOCK_SIZE} values", values.len()),
        });
    }
    if values.iter().any(|value| value.is_nan()) {
        return Err(CodecError::InvalidValue { message: "MXFP8 cannot encode NaN values".to_string() });
    }

    let minimum_scale = (-127.0f32).exp2();
    let mut elements = Vec::with_capacity(values.len());
    let mut scale_exponents = Vec::with_capacity(values.len() / MXFP8_BLOCK_SIZE);
    for block in values.as_chunks::<MXFP8_BLOCK_SIZE>().0 {
        let maximum = block.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
        let raw_scale = maximum * (1.0 / E4M3_MAXIMUM);

        // For a positive normal scale, adding the mantissa mask carries into the exponent only when the mantissa is
        // nonzero. Exact powers of two keep their exponent and all other scales round up.
        let exponent = ((raw_scale.to_bits().wrapping_add(0x007f_ffff)) & 0x7f80_0000) >> 23;

        // Exponent byte 255 encodes NaN. Byte 0 represents 2^-127, which is subnormal in `f32`, so constructing the
        // scale from the exponent bits alone would give zero and an infinite reciprocal.
        let exponent = if raw_scale <= minimum_scale { 0 } else { exponent.min(254) };
        let scale = f32::from_bits(exponent << 23).max(minimum_scale);
        let inverse = if exponent == 0 { 127.0f32.exp2() } else { 1.0 / scale };

        scale_exponents.push(exponent as u8);
        elements.extend(
            block.iter().map(|&value| {
                f8e4m3fn::from_f32((value * inverse).clamp(-E4M3_MAXIMUM, E4M3_MAXIMUM)).unwrap().to_bits()
            }),
        );
    }
    Ok((elements, scale_exponents))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    // The first two blocks of one output row from each expert projection in Inkling 2 Mini, layer 20, expert 3. Keep
    // the released element and scale bytes together so each projection can round-trip independently.
    const MXFP8_W13_ROW: &[u8] = &[
        0xc0, 0x67, 0xee, 0x6d, 0x67, 0xdc, 0xe8, 0x70, 0x66, 0x6a, 0xea, 0xd8, 0x6c, 0x69, 0x6a, 0x67, 0x63, 0xf4,
        0x68, 0x66, 0x64, 0x7a, 0x70, 0xd3, 0x5d, 0xe8, 0xe4, 0x6d, 0xf4, 0x68, 0xf3, 0x52, 0xf7, 0x66, 0xe3, 0xec,
        0xf9, 0x72, 0x5a, 0xc1, 0xf1, 0x79, 0xc1, 0x71, 0x7d, 0x68, 0x73, 0xe4, 0xe5, 0xf6, 0xf0, 0xf3, 0x77, 0x72,
        0xeb, 0x61, 0x6d, 0xf9, 0x5e, 0xe7, 0xf2, 0x79, 0xfa, 0xe8,
    ];
    const MXFP8_W13_ROW_SCALES: &[u8] = &[0x73, 0x72];

    const MXFP8_W2_ROW: &[u8] = &[
        0x5a, 0xf9, 0xdf, 0xeb, 0xf2, 0xef, 0xf8, 0x6c, 0x68, 0x69, 0xe0, 0xee, 0x5a, 0xfa, 0xf0, 0x6b, 0xbb, 0x74,
        0xd6, 0xf3, 0x4d, 0xdb, 0x70, 0xea, 0xeb, 0x48, 0xd4, 0x6b, 0xda, 0x39, 0x53, 0xde, 0xc1, 0xd2, 0xf1, 0xe8,
        0x50, 0x5a, 0x69, 0xd2, 0x79, 0xf2, 0x68, 0x72, 0xd9, 0x5c, 0xf1, 0xf3, 0x60, 0xdb, 0xe4, 0x70, 0x6c, 0xf0,
        0xe9, 0x73, 0x6f, 0xf5, 0xe9, 0x6b, 0xf2, 0x73, 0xf8, 0x6e,
    ];
    const MXFP8_W2_ROW_SCALES: &[u8] = &[0x73, 0x73];

    #[test]
    fn test_decode_mxfp8() {
        // Exponent 126 halves the values encoded by `0x38`, `0xc0` and `0x7e` (i.e., 1, -2 and 448).
        let mut elements = [0u8; 32];
        elements[..3].copy_from_slice(&[0x38, 0xc0, 0x7e]);
        let values = decode_mxfp8(&elements, &[126]).unwrap();
        assert_eq!(values[..4], [0.5, -1.0, 224.0, 0.0]);

        assert_eq!(
            decode_mxfp8(&elements[..31], &[126]),
            Err(CodecError::InvalidLayout {
                message: "31 MXFP8 values do not match 1 block scales of 32 values".to_string(),
            }),
        );
        assert_eq!(
            decode_mxfp8(&elements, &[255]),
            Err(CodecError::InvalidEncoding { message: "MXFP8 scale exponent byte 0xff encodes NaN".to_string() }),
        );

        elements[5] = 0x7f;
        assert_eq!(
            decode_mxfp8(&elements, &[126]),
            Err(CodecError::InvalidEncoding { message: "MXFP8 element byte 0x7f is not finite".to_string() }),
        );
    }

    #[test]
    fn test_decode_mxfp8_released_weights() {
        let values = decode_mxfp8(MXFP8_W13_ROW, MXFP8_W13_ROW_SCALES).unwrap();
        assert_eq!(values.len(), 64);

        // The first element, `0xc0`, encodes -2. The scale byte `0x73` gives an exponent of 115 - 127 = -12.
        assert_eq!(values[0], -2.0 * (-12.0f32).exp2());
    }

    #[test]
    fn test_encode_mxfp8() {
        // Crossing 448 doubles the scale even though 449 still rounds back to 448 on reconstruction.
        let mut values = [0.0f32; 64];
        values[..3].copy_from_slice(&[448.0, -1.0, 0.0625]);
        values[32..35].copy_from_slice(&[449.0, -2.0, 0.125]);
        let (elements, scale_exponents) = encode_mxfp8(&values).unwrap();
        assert_eq!(scale_exponents, vec![127, 128]);
        assert_eq!(elements[..3], [0x7e, 0xb8, 0x18]);
        assert_eq!(decode_mxfp8(&elements, &scale_exponents).unwrap()[32..35], [448.0, -2.0, 0.125]);

        // Exponent byte 0 selects the smallest scale even when every element is zero.
        assert_eq!(encode_mxfp8(&[0.0; 32]), Ok((vec![0x00; 32], vec![0])));

        assert_eq!(
            encode_mxfp8(&values[..33]),
            Err(CodecError::InvalidLayout { message: "33 values do not form MXFP8 blocks of 32 values".to_string() }),
        );
        assert_eq!(
            encode_mxfp8(&[f32::NAN; 32]),
            Err(CodecError::InvalidValue { message: "MXFP8 cannot encode NaN values".to_string() }),
        );
    }

    #[test]
    fn test_encode_mxfp8_released_weights() {
        // Compare both byte streams so a different scale cannot hide behind the same decoded values.
        for (elements, scale_exponents) in [(MXFP8_W13_ROW, MXFP8_W13_ROW_SCALES), (MXFP8_W2_ROW, MXFP8_W2_ROW_SCALES)]
        {
            let values = decode_mxfp8(elements, scale_exponents).unwrap();
            assert_eq!(encode_mxfp8(&values), Ok((elements.to_vec(), scale_exponents.to_vec())));
        }
    }
}
