//! Dense references for the FP8 and block-scaled products. Follow the parent links directly and round each matrix
//! independently along the contracting axis of each product.

use std::error::Error;
use std::iter::successors;

use ryft::{
    Array, BlockDequantize, BlockQuantize, BlockQuantizedValue, BlockScaleFormat, BlockScaleRule, ConvertElementType,
    DataType, Nvfp4GlobalScaling, ProgramError, Typed, bf16, f8e4m3fn, f8e5m2,
};

#[cfg(feature = "mosaic")]
use ryft::{ArrayType, Reshape};

use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, check_metrics, parent};

#[cfg(feature = "mosaic")]
use super::native::SIZE;

/// Checks the products with ordinary FP8 inputs. Round and immediately undo each gain on its own input,
/// independently of the kernel's factored correction and output scales.
pub(super) fn check_fp8<const CHANNELS: usize>(
    inputs: &[Array],
    outputs: &[Array],
    precision: Precision,
) -> Result<(), Box<dyn Error>> {
    let score_format = match precision {
        Precision::Balanced => None,
        Precision::Hybrid => {
            Some(BlockScaleFormat::nvfp4().with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice)))
        }
        Precision::Bf16 | Precision::Reconstructed | Precision::Mxfp8 | Precision::Nvfp4Fp8 | Precision::Nvfp4 => {
            unreachable!()
        }
    };
    let hybrid = precision == Precision::Hybrid;

    let round = |value: f32, gain: f32| -> Result<f32, ProgramError> {
        Ok(f8e4m3fn::from_f32((value * gain).clamp(-448.0, 448.0))?.to_f32() / gain)
    };
    let encode =
        |row: &[bf16], gain| row.iter().map(|value| round(value.to_f32(), gain)).collect::<Result<Vec<_>, _>>();

    let (query_rows, query_outer) = channel_rows(&inputs[0].convert_element_type(DataType::F32)?, HEADS, score_format)?;
    let (key_rows, key_outer) = channel_rows(&inputs[1].convert_element_type(DataType::F32)?, GROUPS, score_format)?;
    let queries = inputs[0].elements::<bf16>()?;
    let keys = inputs[1].elements::<bf16>()?;
    let values = inputs[2].elements::<bf16>()?;
    let cotangents = inputs[3].elements::<bf16>()?;
    let encoded_keys = encode(&keys, 512.0)?;
    let encoded_values = encode(&values, 512.0)?;

    let mut output = vec![0f32; queries.len()];
    let mut query_gradient = vec![0f32; queries.len()];
    let mut key_gradient = vec![0f32; keys.len()];
    let mut value_gradient = vec![0f32; values.len()];

    for token in 0..TOKENS {
        for head in 0..HEADS {
            let row = token * HEADS + head;
            let start = row * CHANNELS;
            let group = head / MEMBERS;
            let scores = successors(Some(token), |&key| parent(key))
                .map(|key| {
                    let column = key * GROUPS + group;
                    let offset = column * CHANNELS;
                    let score = (0..CHANNELS).map(|i| query_rows[start + i] * key_rows[offset + i]).sum::<f32>();
                    (key, score * query_outer[row] * key_outer[column])
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().map(|&(_, score)| score).fold(f32::NEG_INFINITY, f32::max);
            let sum = scores.iter().map(|&(_, score)| (score - maximum).exp()).sum::<f32>();

            // The forward pass rounds the numerator at each tile's reference. The hybrid forward pass uses the prefix
            // maximum. The `BF16` forward pass of the balanced mode moves its reference to the prefix maximum only once
            // it trails by more than 5.5. Rescale each contribution directly to the final maximum, independently of the
            // kernel's running sum.
            let lag = if hybrid { 0.0 } else { 5.5 };
            let mut prefix = f32::NEG_INFINITY;
            let mut reference = f32::NEG_INFINITY;
            for tile in scores.chunk_by(|a, b| a.0 / 64 == b.0 / 64).rev() {
                prefix = tile.iter().map(|&(_, score)| score).fold(prefix, f32::max);
                if prefix > reference + lag {
                    reference = prefix;
                }

                let factor = (reference - maximum).exp();
                for &(key, score) in tile {
                    let weight = (score - reference).exp();
                    let numerator = if hybrid { round(weight, 256.0)? } else { bf16::from_f32(weight).to_f32() };
                    let offset = (key * GROUPS + group) * CHANNELS;
                    for i in 0..CHANNELS {
                        let value = if hybrid { encoded_values[offset + i] } else { values[offset + i].to_f32() };
                        output[start + i] += numerator * value * factor;
                    }
                }
            }

            for value in &mut output[start..start + CHANNELS] {
                *value /= sum;
            }

            let inverse = sum.recip();
            let gain =
                if hybrid { 1.0 } else { 2f32.powi((-(f64::from(inverse).log2().floor() as i32) - 4).clamp(0, 5)) };
            let query = encode(&queries[start..start + CHANNELS], 512.0 / gain)?;
            let upstream = &cotangents[start..start + CHANNELS];
            let cotangent = if hybrid {
                upstream
                    .iter()
                    .map(|value| {
                        let scaled = (value.to_f32() * 512.0).clamp(-57344.0, 57344.0);
                        Ok(f8e5m2::from_f32(scaled)?.to_f32() / 512.0)
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?
            } else {
                encode(upstream, 512.0 / gain)?
            };

            // The correction uses the original cotangent and the rounded output even when dP uses E5M2.
            let correction = (0..CHANNELS)
                .map(|i| bf16::from_f32(output[start + i]).to_f32() * upstream[i].to_f32())
                .sum::<f32>();

            for (key, score) in scores {
                let offset = (key * GROUPS + group) * CHANNELS;
                let gradient = (0..CHANNELS).map(|i| cotangent[i] * encoded_values[offset + i]).sum::<f32>();
                let weight = (score - maximum).exp() * inverse;
                let derivative = if parent(token).is_none() { 0.0 } else { weight * (gradient - correction) };
                let derivative = round(derivative, 256.0 * gain)?;
                let probability = round(weight, 256.0 * gain)?;
                for i in 0..CHANNELS {
                    query_gradient[start + i] += derivative * encoded_keys[offset + i];
                    key_gradient[offset + i] += derivative * query[i];
                    value_gradient[offset + i] += probability * cotangent[i];
                }
            }
        }
    }

    let expected = [
        ("output", output, HEADS),
        ("query gradient", query_gradient, HEADS),
        ("key gradient", key_gradient, GROUPS),
        ("value gradient", value_gradient, GROUPS),
    ];
    assert_eq!(outputs.len(), expected.len());
    for (actual, (name, expected, heads)) in outputs.iter().zip(expected) {
        assert_eq!(actual.r#type().static_dimensions().unwrap(), [TOKENS, heads, CHANNELS]);
        let expected = expected.into_iter().map(|value| bf16::from_f32(value).to_f64()).collect::<Vec<_>>();
        check_metrics(actual, &expected, name)?;
    }

    check_roots::<CHANNELS>(inputs, outputs)
}

/// Checks the output and all three gradients using the same rounding points as the native kernels.
#[cfg(feature = "mosaic")]
pub(super) fn check(
    inputs: &[Array],
    outputs: &[Array],
    precision: Precision,
    online: bool,
    fused: bool,
) -> Result<(), Box<dyn Error>> {
    let nvfp4 = BlockScaleFormat::nvfp4().with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice));
    let mxfp8 = BlockScaleFormat::mxfp8();
    let (score_format, format) = match precision {
        Precision::Nvfp4 => (nvfp4, nvfp4),
        Precision::Mxfp8 => (mxfp8, mxfp8),
        Precision::Nvfp4Fp8 => (nvfp4, mxfp8),
        Precision::Bf16 | Precision::Balanced | Precision::Hybrid | Precision::Reconstructed => unreachable!(),
    };

    let width = precision.gradient_width();
    let tiles = TOKENS / width;
    let matrices = |input: &Array, heads, channels| -> Result<_, ProgramError> {
        let matrix = input.convert_element_type(DataType::F32)?.reshape([tiles, width, heads, SIZE])?;
        let (rows, outer) = channel_rows(&matrix, heads, Some(channels))?;
        Ok((rows, outer, decode(&matrix, 1, format)?))
    };
    let (queries, query_outer, query_columns) = matrices(&inputs[0], HEADS, score_format)?;
    let (keys, key_outer, key_columns) = matrices(&inputs[1], GROUPS, score_format)?;
    let (values, value_outer, value_columns) = matrices(&inputs[2], GROUPS, format)?;
    let (cotangents, cotangent_outer, cotangent_columns) = matrices(&inputs[3], HEADS, format)?;

    // Invisible positions stay zero in both orientations.
    let mut probabilities = vec![0f32; TOKENS * HEADS * TOKENS];
    let mut derivatives = vec![0f32; probabilities.len()];
    let mut numerator = online.then(|| (vec![0f32; probabilities.len()], vec![0f32; probabilities.len() / 64]));
    for token in 0..TOKENS {
        for head in 0..HEADS {
            let row = token * HEADS + head;
            let start = row * SIZE;
            let scores = successors(Some(token), |&key| parent(key))
                .map(|key| {
                    let column = key * GROUPS + head / MEMBERS;
                    let offset = column * SIZE;
                    let score = (0..SIZE).map(|i| queries[start + i] * keys[offset + i]).sum::<f32>();
                    let gradient = (0..SIZE).map(|i| cotangents[start + i] * values[offset + i]).sum::<f32>();
                    let score = score * query_outer[row] * key_outer[column];
                    let gradient = gradient * cotangent_outer[row] * value_outer[column];
                    (key, score, gradient)
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().map(|&(_, score, _)| score).fold(f32::NEG_INFINITY, f32::max);
            let sum = scores.iter().map(|&(_, score, _)| (score - maximum).exp()).sum::<f32>();

            // The numerator in a tile uses its prefix maximum. Express its final contribution directly
            // in terms of the full row maximum, independently of the kernel's rescaling recurrence.
            let projection = if let Some((values, factors)) = &mut numerator {
                let mut prefix = f32::NEG_INFINITY;
                for tile in scores.chunk_by(|a, b| a.0 / 64 == b.0 / 64).rev() {
                    prefix = tile.iter().map(|&(_, score, _)| score).fold(prefix, f32::max);
                    for &(key, score, _) in tile {
                        let index = row * TOKENS + key;
                        values[index] = (score - prefix).exp();
                        factors[index / 64] = (prefix - maximum).exp() / sum;
                    }
                }
                0.0
            } else {
                scores.iter().map(|&(_, score, gradient)| (score - maximum).exp() * gradient / sum).sum::<f32>()
            };

            for (key, score, gradient) in scores {
                let index = row * TOKENS + key;
                let numerator = (score - maximum).exp();
                probabilities[index] = if fused { numerator * sum.recip() } else { numerator / sum };
                derivatives[index] = if online { gradient } else { probabilities[index] * (gradient - projection) };
            }
        }
    }

    // Group keys and queries separately so each contraction uses its own tile boundaries.
    let matrix = |data: &[f32]| {
        let shape = ArrayType::new_static(DataType::F32, [tiles, width, HEADS, tiles, width]);
        Array::from_elements(shape, data)
    };
    let distribution = matrix(&probabilities)?;
    let weight_columns = decode(&distribution, 1, format)?;
    let weights = if let Some((values, factors)) = numerator {
        let mut weights = decode(&matrix(&values)?, -1, format)?;
        for (tile, factor) in weights.as_chunks_mut::<64>().0.iter_mut().zip(factors) {
            for weight in tile {
                *weight *= factor;
            }
        }
        weights
    } else {
        decode(&distribution, -1, format)?
    };

    let mut output = vec![0f32; queries.len()];
    let upstream = inputs[3].elements::<bf16>()?;
    for row in 0..TOKENS * HEADS {
        let token = row / HEADS;
        let group = row % HEADS / MEMBERS;
        let range = row * SIZE..(row + 1) * SIZE;
        let result = &mut output[range.clone()];
        for key in successors(Some(token), |&key| parent(key)) {
            let offset = (key * GROUPS + group) * SIZE;
            for i in 0..SIZE {
                result[i] += weights[row * TOKENS + key] * value_columns[offset + i];
            }
        }

        if online {
            let projection = result
                .iter()
                .zip(&upstream[range])
                .map(|(&value, gradient)| bf16::from_f32(value).to_f32() * gradient.to_f32())
                .sum::<f32>();
            for key in successors(Some(token), |&key| parent(key)) {
                let index = row * TOKENS + key;
                let weight = probabilities[index];
                derivatives[index] =
                    if parent(token).is_none() { 0.0 } else { weight * (derivatives[index] - projection) };
            }
        }
    }

    let derivatives = matrix(&derivatives)?;
    let derivative_columns = decode(&derivatives, 1, format)?;
    let derivatives = decode(&derivatives, -1, format)?;
    let mut value_gradient = vec![0f32; queries.len()];
    let mut query_gradient = vec![0f32; queries.len()];
    let mut key_gradient = vec![0f32; queries.len()];
    for token in 0..TOKENS {
        for head in 0..HEADS {
            let row = token * HEADS + head;
            for key in successors(Some(token), |&key| parent(key)) {
                let index = row * TOKENS + key;
                let offset = (key * GROUPS + head / MEMBERS) * SIZE;
                let partial = (key * HEADS + head) * SIZE;
                for i in 0..SIZE {
                    value_gradient[partial + i] += weight_columns[index] * cotangent_columns[row * SIZE + i];
                    query_gradient[row * SIZE + i] += derivatives[index] * key_columns[offset + i];
                    key_gradient[partial + i] += derivative_columns[index] * query_columns[row * SIZE + i];
                }
            }
        }
    }

    let expected = [
        ("output", output, HEADS),
        ("query gradient", query_gradient, HEADS),
        ("key gradient", key_gradient, GROUPS),
        ("value gradient", value_gradient, GROUPS),
    ];
    assert_eq!(outputs.len(), expected.len());
    for (actual, (name, partials, heads)) in outputs.iter().zip(expected) {
        assert_eq!(actual.r#type().static_dimensions().unwrap(), [TOKENS, heads, SIZE]);

        // Only the separate traversals round each head before adding the partials of a group in F32.
        let mut expected = Vec::with_capacity(TOKENS * heads * SIZE);
        for group in partials.chunks_exact(HEADS / heads * SIZE) {
            let (rows, _) = group.as_chunks::<SIZE>();
            for i in 0..SIZE {
                let sum =
                    rows.iter().map(|row| if fused { row[i] } else { bf16::from_f32(row[i]).to_f32() }).sum::<f32>();
                expected.push(bf16::from_f32(sum).to_f64());
            }
        }

        check_metrics(actual, &expected, name)?;
    }

    check_roots::<SIZE>(inputs, outputs)
}

/// The attention distribution at a root is constant. Its query gradient must vanish exactly.
fn check_roots<const CHANNELS: usize>(inputs: &[Array], outputs: &[Array]) -> Result<(), Box<dyn Error>> {
    let gradient = outputs[1].elements::<bf16>()?;
    let keys = outputs[2].elements::<bf16>()?;
    let ends = inputs[4].elements::<u32>()?;
    for token in (0..TOKENS).filter(|&token| parent(token).is_none()) {
        let start = token * HEADS * CHANNELS;
        assert!(gradient[start..start + HEADS * CHANNELS].iter().all(|&value| value == bf16::ZERO));
        if ends[token] as usize == token + 1 {
            let start = token * GROUPS * CHANNELS;
            assert!(keys[start..start + GROUPS * CHANNELS].iter().all(|&value| value == bf16::ZERO));
        }
    }
    Ok(())
}

/// Keep each row's outer factor separate until the channel contraction is complete. Reversing the two
/// multiplications or applying the factors per element can change rounding before softmax.
fn channel_rows(
    matrix: &Array,
    heads: usize,
    format: Option<BlockScaleFormat>,
) -> Result<(Vec<f32>, Vec<f32>), ProgramError> {
    let Some(format) = format else {
        return Ok((matrix.elements::<f32>()?, vec![1.0; TOKENS * heads]));
    };

    let mut packed = quantize(matrix, -1, format)?;
    let outer = match packed.global_scale.take() {
        Some(scale) => scale.elements::<f32>()?,
        None => vec![1.0; TOKENS * heads],
    };
    let rows = packed.block_dequantize(-1, DataType::F32)?.elements::<f32>()?;
    Ok((rows, outer))
}

/// The last axis holds channels or keys and the second axis holds the tokens of one tile.
fn quantize(input: &Array, axis: i32, format: BlockScaleFormat) -> Result<BlockQuantizedValue<Array>, ProgramError> {
    input.block_quantize_with_options(
        format.block_size(),
        format.element_type(),
        format.scale_type(),
        format.scale_rule(),
        axis,
        None,
        None,
    )
}

/// Rounds the input in blocks along the contraction axis and returns the reconstructed values.
#[cfg(feature = "mosaic")]
fn decode(input: &Array, axis: i32, format: BlockScaleFormat) -> Result<Vec<f32>, ProgramError> {
    quantize(input, axis, format)?.block_dequantize(axis, DataType::F32)?.elements::<f32>()
}
