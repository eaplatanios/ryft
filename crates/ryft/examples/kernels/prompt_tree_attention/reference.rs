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
pub(super) fn check(inputs: &[Array], outputs: &[Array], precision: Precision) -> Result<(), Box<dyn Error>> {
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
    let decode = |input: &Array, heads, channels| {
        let matrix = input.convert_element_type(DataType::F32)?.reshape([tiles, width, heads, SIZE])?;
        orientations(&matrix, channels, format)
    };
    let (queries, query_columns) = decode(&inputs[0], HEADS, score_format)?;
    let (keys, key_columns) = decode(&inputs[1], GROUPS, score_format)?;
    let (values, value_columns) = decode(&inputs[2], GROUPS, format)?;
    let (cotangents, cotangent_columns) = decode(&inputs[3], HEADS, format)?;

    // Invisible positions stay zero in both orientations.
    let mut probabilities = vec![0f32; TOKENS * HEADS * TOKENS];
    let mut derivatives = vec![0f32; probabilities.len()];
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
            let projection =
                scores.iter().map(|&(_, score, gradient)| (score - maximum).exp() * gradient / sum).sum::<f32>();

            for (key, score, gradient) in scores {
                let index = row * TOKENS + key;
                probabilities[index] = (score - maximum).exp() / sum;
                derivatives[index] = probabilities[index] * (gradient - projection);
            }
        }
    }

    // Group keys and queries separately so each contraction uses its own tile boundaries.
    let decode = |data: &[f32]| {
        let shape = ArrayType::new_static(DataType::F32, [tiles, width, HEADS, tiles, width]);
        orientations(&Array::from_elements(shape, data)?, format, format)
    };
    let (weights, weight_columns) = decode(&probabilities)?;
    let (derivatives, derivative_columns) = decode(&derivatives)?;
    let mut output = vec![0f32; queries.len()];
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
                    output[row * SIZE + i] += weights[index] * value_columns[offset + i];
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
    for token in (0..TOKENS).filter(|&token| parent(token).is_none()) {
        let start = token * HEADS * SIZE;
        assert!(gradient[start..start + HEADS * SIZE].iter().all(|&value| value == bf16::ZERO));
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
    let decode = |axis: i32, format: BlockScaleFormat| {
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
    };
    Ok((decode(-1, rows)?, decode(1, columns)?))
}
