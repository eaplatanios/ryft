//! Dense reference for the native block-scaled products. Follow the parent links directly and round each matrix
//! independently along the contracting axis of each product.

use std::error::Error;
use std::iter::successors;

use ryft::{
    Array, ArrayType, BlockDequantize, BlockQuantize, BlockScaleFormat, BlockScaleRule, ConvertElementType, DataType,
    Nvfp4GlobalScaling, ProgramError, Reshape, Typed, bf16,
};

use super::native::SIZE;
use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, check_metrics, parent};

/// Checks the output and all three gradients using the same rounding points as the native kernels.
pub(super) fn check(
    inputs: &[Array],
    outputs: &[Array],
    precision: Precision,
    online: bool,
) -> Result<(), Box<dyn Error>> {
    let nvfp4 = BlockScaleFormat::nvfp4().with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice));
    let mxfp8 = BlockScaleFormat::mxfp8();
    let (score_format, format) = match precision {
        Precision::Nvfp4 => (nvfp4, nvfp4),
        Precision::Mxfp8 => (mxfp8, mxfp8),
        Precision::Nvfp4Fp8 => (nvfp4, mxfp8),
        Precision::Bf16 | Precision::Reconstructed => unreachable!(),
    };

    // Only the score product contracts the queries and keys along their channels.
    let width = precision.gradient_width();
    let tiles = TOKENS / width;
    let operands = |input: &Array, heads, channels| {
        let matrix = input.convert_element_type(DataType::F32)?.reshape([tiles, width, heads, SIZE])?;
        orientations(&matrix, channels, format)
    };
    let (queries, query_columns) = operands(&inputs[0], HEADS, score_format)?;
    let (keys, key_columns) = operands(&inputs[1], GROUPS, score_format)?;
    let (values, value_columns) = operands(&inputs[2], GROUPS, format)?;
    let (cotangents, cotangent_columns) = operands(&inputs[3], HEADS, format)?;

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
                    let offset = (key * GROUPS + head / MEMBERS) * SIZE;
                    let score = (0..SIZE).map(|i| queries[start + i] * keys[offset + i]).sum::<f32>();
                    let gradient = (0..SIZE).map(|i| cotangents[start + i] * values[offset + i]).sum::<f32>();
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
                probabilities[index] = (score - maximum).exp() / sum;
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

    let (derivatives, derivative_columns) = orientations(&matrix(&derivatives)?, format, format)?;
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

        // Round each head to BF16 before adding the partials of a group in F32.
        let mut expected = Vec::with_capacity(TOKENS * heads * SIZE);
        for group in partials.chunks_exact(HEADS / heads * SIZE) {
            let (rows, _) = group.as_chunks::<SIZE>();
            for i in 0..SIZE {
                let sum = rows.iter().map(|row| bf16::from_f32(row[i]).to_f32()).sum::<f32>();
                expected.push(bf16::from_f32(sum).to_f64());
            }
        }

        check_metrics(actual, &expected, name)?;
    }

    // The attention distribution at a root is constant. Its query gradient must vanish exactly.
    let gradient = outputs[1].elements::<bf16>()?;
    let keys = outputs[2].elements::<bf16>()?;
    let ends = inputs[4].elements::<u32>()?;
    for token in (0..TOKENS).filter(|&token| parent(token).is_none()) {
        let start = token * HEADS * SIZE;
        assert!(gradient[start..start + HEADS * SIZE].iter().all(|&value| value == bf16::ZERO));
        if ends[token] as usize == token + 1 {
            let start = token * GROUPS * SIZE;
            assert!(keys[start..start + GROUPS * SIZE].iter().all(|&value| value == bf16::ZERO));
        }
    }
    Ok(())
}

/// Decodes the matrix twice in its original order. The last axis holds channels or keys and the second
/// axis holds the tokens of one tile for products that contract over tokens.
fn orientations(
    input: &Array,
    rows: BlockScaleFormat,
    columns: BlockScaleFormat,
) -> Result<(Vec<f32>, Vec<f32>), ProgramError> {
    Ok((decode(input, -1, rows)?, decode(input, 1, columns)?))
}

/// Rounds the input in blocks along the contraction axis and returns the reconstructed values.
fn decode(input: &Array, axis: i32, format: BlockScaleFormat) -> Result<Vec<f32>, ProgramError> {
    let quantized = input.block_quantize_with_options(
        format.block_size(),
        format.element_type(),
        format.scale_type(),
        format.scale_rule(),
        axis,
        None,
        None,
    )?;
    quantized.block_dequantize(axis, DataType::F32)?.elements::<f32>()
}
