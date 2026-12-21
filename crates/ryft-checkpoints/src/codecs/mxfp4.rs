//! Encode and decode [block-scaled](super) `MXFP4` arrays on the host.
//!
//! Each block packs 32 [`F4E2M1FN`](ryft_core::DataType::F4E2M1FN) elements into 16 bytes, with the first element in
//! the low nibble of each byte, and shares one scale. [`encode_mxfp4`] stores the scale as a single biased exponent
//! byte. [`decode_mxfp4`] subtracts the bias of 127 and multiplies each element by the resulting power of two. For
//! example, the packed byte `0xa1` contains `0.5` followed by `-1`, which a scale byte of `128` doubles to `1` and
//! `-2`.
//!
//! The encoder rounds the scale up to fit the largest magnitude in the block, as in
//! [`BlockScaleRule::RoundUp`](ryft_core::BlockScaleRule::RoundUp) and [`encode_mxfp8`](super::encode_mxfp8). For a
//! maximum of `6` the scale is `1`, and any larger maximum up to `12` doubles it. Decoded values always encode back to
//! themselves. The bytes are also the same when the largest element magnitude of the block is `4` or `6`. A block with
//! a smaller largest element comes back with a smaller scale and larger elements.

use ryft_core::f4e2m1fn;

use crate::codecs::{CodecError, E2M1_VALUES};

/// Number of values that share one block scale in the `MXFP4` format.
pub const MXFP4_BLOCK_SIZE: usize = 32;

/// Largest `F4E2M1FN` magnitude.
const E2M1_MAXIMUM: f32 = 6.0;

/// Quantizes `values` into `MXFP4` blocks. The first vector packs two elements per byte, with the first in the low
/// nibble, and the second holds one biased exponent per block.
///
/// For each block of 32 values, let `amax` be its largest magnitude. The scale is the smallest power of two at least as
/// large as `amax / 6`, clamped to `[2^-127, 2^127]`. An all-zero block uses `2^-127` (exponent byte `0`). A block
/// containing infinity uses `2^127` (exponent byte `254`).
///
/// The encoder multiplies each value by the reciprocal scale in `f32`, clamps the result to `[-6, 6]` and rounds to the
/// nearest `F4E2M1FN` element with ties to even.
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] if the number of values is not a multiple of 32 and
/// [`CodecError::InvalidValue`] if any value is NaN.
pub fn encode_mxfp4(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>), CodecError> {
    if !values.len().is_multiple_of(MXFP4_BLOCK_SIZE) {
        return Err(CodecError::InvalidLayout {
            message: format!("{} values do not form MXFP4 blocks of {} values", values.len(), MXFP4_BLOCK_SIZE),
        });
    }

    if values.iter().any(|value| value.is_nan()) {
        return Err(CodecError::InvalidValue { message: "cannot encode NaN values in MXFP4".to_string() });
    }

    let minimum_scale = (-127.0f32).exp2();
    let mut packed = Vec::with_capacity(values.len() / 2);
    let mut scale_exponents = Vec::with_capacity(values.len() / MXFP4_BLOCK_SIZE);
    for block in values.as_chunks::<MXFP4_BLOCK_SIZE>().0 {
        // Divide instead of multiplying by a rounded reciprocal, so that a maximum of exactly `6 · 2^k` gives `2^k`.
        let maximum = block.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
        let raw_scale = maximum / E2M1_MAXIMUM;

        // For a positive normal scale, adding the mantissa mask carries into the exponent only when the mantissa is
        // non-zero. Exact powers of two keep their exponent and all other scales round up.
        let exponent = ((raw_scale.to_bits().wrapping_add(0x007f_ffff)) & 0x7f80_0000) >> 23;

        // Exponent byte 255 encodes NaN. Byte 0 represents 2^-127, which is subnormal in `f32`, so constructing the
        // scale from the exponent bits alone would give zero and an infinite reciprocal.
        let exponent = if raw_scale <= minimum_scale { 0 } else { exponent.min(254) };
        let scale = f32::from_bits(exponent << 23).max(minimum_scale);
        let inverse = if exponent == 0 { 127.0f32.exp2() } else { 1.0 / scale };
        let code =
            |value: f32| f4e2m1fn::from_f32((value * inverse).clamp(-E2M1_MAXIMUM, E2M1_MAXIMUM)).unwrap().to_bits();

        scale_exponents.push(exponent as u8);
        packed.extend(block.as_chunks::<2>().0.iter().map(|&[low, high]| code(low) | (code(high) << 4)));
    }

    Ok((packed, scale_exponents))
}

/// Returns the decoded values in element order, computing `element · 2^(exponent − 127)` in `f32` for each value.
/// A valid element and scale can still produce infinity if their product overflows `f32`.
///
/// # Parameters
///
///   - `packed`: Two `F4E2M1FN` elements per byte, with the first in the low nibble.
///   - `scale_exponents`: One biased exponent byte per block of 32 values (16 packed bytes).
///
/// # Errors
///
/// Returns [`CodecError::InvalidLayout`] unless each scale has exactly 16 packed bytes. Returns
/// [`CodecError::InvalidEncoding`] for the reserved NaN exponent byte `255`.
pub fn decode_mxfp4(packed: &[u8], scale_exponents: &[u8]) -> Result<Vec<f32>, CodecError> {
    if scale_exponents.len().checked_mul(MXFP4_BLOCK_SIZE / 2) != Some(packed.len()) {
        return Err(CodecError::InvalidLayout {
            message: format!(
                "{} packed MXFP4 bytes hold {} values, which do not match {} block scales of {} values",
                packed.len(),
                packed.len() * 2,
                scale_exponents.len(),
                MXFP4_BLOCK_SIZE,
            ),
        });
    }

    let mut values = Vec::with_capacity(packed.len() * 2);
    for (block, &exponent) in packed.as_chunks::<{ MXFP4_BLOCK_SIZE / 2 }>().0.iter().zip(scale_exponents) {
        if exponent == 255 {
            return Err(CodecError::InvalidEncoding { message: "the MXFP4 scale byte `0xff` encodes NaN".to_string() });
        }

        let scale = (f32::from(exponent) - 127.0).exp2();
        for &byte in block {
            values.push(E2M1_VALUES[(byte & 0x0f) as usize] * scale);
            values.push(E2M1_VALUES[(byte >> 4) as usize] * scale);
        }
    }

    Ok(values)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_encode_mxfp4() {
        // Crossing 6 doubles the scale. The tie at 0.25 rounds to the even code of zero, and 6.5 / 2 rounds to 3.
        let mut values = [0.0f32; 64];
        values[..4].copy_from_slice(&[6.0, -1.0, 0.25, -0.0]);
        values[32..35].copy_from_slice(&[6.5, -2.0, 1.0]);
        let (packed, scale_exponents) = encode_mxfp4(&values).unwrap();
        assert_eq!(scale_exponents, vec![127, 128]);
        assert_eq!(packed[..2], [0xa7, 0x80]);
        assert_eq!(packed[16..18], [0xa5, 0x01]);
        assert_eq!(decode_mxfp4(&packed, &scale_exponents).unwrap()[32..35], [6.0, -2.0, 1.0]);

        // Exponent byte 0 selects the smallest scale even when every element is zero.
        assert_eq!(encode_mxfp4(&[0.0; 32]), Ok((vec![0x00; 16], vec![0])));

        // A block containing infinity uses the largest scale and clamps the infinite value to the largest element.
        let mut values = [1.0f32; 32];
        values[0] = f32::NEG_INFINITY;
        let (packed, scale_exponents) = encode_mxfp4(&values).unwrap();
        assert_eq!((packed[0], scale_exponents), (0x0f, vec![254]));

        assert_eq!(
            encode_mxfp4(&values[..31]),
            Err(CodecError::InvalidLayout { message: "31 values do not form MXFP4 blocks of 32 values".to_string() }),
        );
        assert_eq!(
            encode_mxfp4(&[f32::NAN; 32]),
            Err(CodecError::InvalidValue { message: "cannot encode NaN values in MXFP4".to_string() }),
        );
    }

    #[test]
    fn test_encode_mxfp4_round_trip() {
        // Every block holds an element of magnitude 4 or 6, so the encoder must choose the same scale and reproduce
        // both byte streams, including negative zeros. The exponent byte `252` is the largest for which the element 6
        // still decodes to a finite `f32`.
        let packed = (0..96).map(|index| ((index * 37 + 11) % 256) as u8).collect::<Vec<_>>();
        let scale_exponents = [1, 120, 127, 128, 131, 252];
        for block in packed.as_chunks::<16>().0 {
            assert!(block.iter().any(|byte| (byte & 0x06) == 0x06 || (byte & 0x60) == 0x60));
        }
        let values = decode_mxfp4(&packed, &scale_exponents).unwrap();
        assert_eq!(encode_mxfp4(&values), Ok((packed, scale_exponents.to_vec())));

        // A block whose largest element is 3 comes back with half the scale and doubled elements, and the same values.
        let mut packed = [0u8; 16];
        packed[..2].copy_from_slice(&[0xa5, 0x01]);
        let values = decode_mxfp4(&packed, &[128]).unwrap();
        let (packed, scale_exponents) = encode_mxfp4(&values).unwrap();
        assert_eq!((&packed[..2], &scale_exponents[..]), (&[0xc7, 0x02][..], &[127][..]));
        assert_eq!(decode_mxfp4(&packed, &scale_exponents).unwrap(), values);
    }

    #[test]
    fn test_decode_mxfp4() {
        // Read low nibbles first. The codes `1, a, 7, 0` give 0.5, -1, 6 and 0, which the scale byte `128` doubles.
        // The codes `6, f` of the second block give 4 and -6, which the scale byte `125` divides by four.
        let mut packed = [0u8; 32];
        packed[..2].copy_from_slice(&[0xa1, 0x07]);
        packed[16] = 0xf6;
        let values = decode_mxfp4(&packed, &[128, 125]).unwrap();
        assert_eq!(values[..4], [1.0, -2.0, 12.0, 0.0]);
        assert_eq!(values[32..34], [1.0, -1.5]);
        assert_eq!(values.iter().filter(|value| **value != 0.0).count(), 5);

        assert_eq!(
            decode_mxfp4(&packed[..31], &[128, 125]),
            Err(CodecError::InvalidLayout {
                message: "31 packed MXFP4 bytes hold 62 values, which do not match 2 block scales of 32 values"
                    .to_string(),
            }),
        );
        assert_eq!(
            decode_mxfp4(&packed[..16], &[255]),
            Err(CodecError::InvalidEncoding { message: "the MXFP4 scale byte `0xff` encodes NaN".to_string() }),
        );
    }
}
