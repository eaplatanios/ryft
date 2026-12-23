//! Dense reference for the native NVFP4 products. Follow the parent links directly and round each matrix
//! independently along the contracting axis of each product.

use std::error::Error;
use std::iter::successors;

use ryft::{
    Array, ArrayType, BlockDequantize, BlockQuantize, BlockScaleRule, ConvertElementType, DataType, ProgramError,
    Reshape, Typed, bf16,
};

use super::native::{SIZE, WIDTH};
use super::{GROUPS, HEADS, MEMBERS, TOKENS, check_metrics, parent};

/// Checks the output and all three gradients using the same rounding points as the native kernels.
pub(super) fn check(inputs: &[Array], outputs: &[Array]) -> Result<(), Box<dyn Error>> {
    let tiles = TOKENS / WIDTH;
    let decode = |input: &Array, heads| {
        let matrix = input.convert_element_type(DataType::F32)?.reshape([tiles, WIDTH, heads, SIZE])?;
        orientations(&matrix)
    };
    let (queries, query_columns) = decode(&inputs[0], HEADS)?;
    let (keys, key_columns) = decode(&inputs[1], GROUPS)?;
    let (values, value_columns) = decode(&inputs[2], GROUPS)?;
    let (cotangents, cotangent_columns) = decode(&inputs[3], HEADS)?;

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
            for (key, score, gradient) in scores {
                let index = row * TOKENS + key;
                probabilities[index] = (score - maximum).exp() / sum;
                derivatives[index] = gradient;
            }
        }
    }

    // Group keys and queries separately so each outer scale spans one tile.
    let decode = |data: &[f32]| {
        let shape = ArrayType::new_static(DataType::F32, [tiles, WIDTH, HEADS, tiles, WIDTH]);
        orientations(&Array::from_elements(shape, data)?)
    };
    let (weights, weight_columns) = decode(&probabilities)?;
    let mut output = vec![0f32; queries.len()];
    let mut value_gradient = vec![0f32; queries.len()];
    let original = inputs[3].elements::<bf16>()?;
    for token in 0..TOKENS {
        for head in 0..HEADS {
            let row = token * HEADS + head;
            let start = row * SIZE;
            for key in successors(Some(token), |&key| parent(key)) {
                let index = row * TOKENS + key;
                let offset = (key * GROUPS + head / MEMBERS) * SIZE;
                let partial = (key * HEADS + head) * SIZE;
                for i in 0..SIZE {
                    output[start + i] += weights[index] * value_columns[offset + i];
                    value_gradient[partial + i] += weight_columns[index] * cotangent_columns[start + i];
                }
            }

            // Form the projection from our own rounded output and the original output cotangent. The
            // softmax derivative uses the probability before quantization.
            let correction = (start..start + SIZE)
                .map(|i| bf16::from_f32(output[i]).to_f32() * original[i].to_f32())
                .sum::<f32>();
            for i in row * TOKENS..(row + 1) * TOKENS {
                derivatives[i] = probabilities[i] * (derivatives[i] - correction);
            }
        }
    }

    let (derivatives, derivative_columns) = decode(&derivatives)?;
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

    Ok(())
}

/// Decodes the matrix twice in its original order. The last axis holds channels or keys and the second
/// axis holds the tokens of one tile for products that contract over tokens.
fn orientations(input: &Array) -> Result<(Vec<f32>, Vec<f32>), ProgramError> {
    let decode = |axis: i32| {
        let quantized = input.block_quantize_with_options(
            16,
            DataType::F4E2M1FN,
            DataType::F8E4M3FN,
            BlockScaleRule::FourOverSixPerSlice,
            axis,
            None,
            None,
        )?;
        quantized.block_dequantize(axis, DataType::F32)?.elements::<f32>()
    };
    Ok((decode(-1)?, decode(1)?))
}
