//! Runs grouped-query attention and its backward pass on two prompts that share a prefix, an unrelated prompt
//! and a single token. Each query attends to itself and its ancestors. The queries already include any desired
//! scaling, so the attention formula is `softmax(Q Kᵀ) V` over the visible keys.
//!
//! ```text
//!  0 ── … ── 15 ─┬─ 16 ── … ── 98
//!                └─ 99 ── … ── 191
//!  192 ── … ── 254
//!  255
//! ```
//!
//! Numbering tokens in depth-first order puts each subtree in a contiguous interval. For instance, token 99 can
//! see token 15 because its subtree ends at 192. It cannot see token 16 because that subtree ends at 99, exclusive.
//! By default, tables skip tiles with no visible pairs. The kernels check visibility inside each remaining tile.
//!
//! Add `--mixed` to quantize queries, keys and values to NVFP4 and reconstruct them once in BF16 before the
//! forward pass. The GPU packs and decodes the rows in shared memory. Both passes multiply the same reconstructed
//! BF16 inputs, accumulate in F32 and keep the output cotangents in BF16.
//!
//! By default, three separate kernels compute the gradients in a fixed order. Add `--fused` with BF16, `--mixed`, or
//! `--online` to compute all three gradients in one traversal. Each program owns 128 keys shared by both query heads.
//! The largest subtree end tells it how far to scan from its first key, so only the forward pass needs a table.
//! Two GPU blocks cooperate on each group of 256 output channels. Each program accumulates the key and value
//! gradients across both heads in F32 before rounding to BF16. Programs reduce partial query gradients in F32.
//! The GPU can add the contributions in a different order on each run and flush subnormals to zero.
//!
//! Use `--balanced` to keep the `BF16` forward pass and replay its scores in `BF16`, then use `E4M3` for the remaining
//! four products in the fused backward pass. A power of two from 1 to 32 lifts small probabilities and score
//! derivatives before rounding. Each query chooses this multiplier from its own saved normalizer. The kernel
//! compensates in the other inputs and in the final query gradient, without sharing scales across tokens.
//!
//! On a B200, `--cuda --hybrid` packs queries and keys once in `NVFP4` and reuses those rows for score replay.
//! The online forward pass also saves `E4M3` copies of queries, keys and values. The fused backward pass rounds
//! the output cotangent to `E5M2` for its wider exponent range and uses `E4M3` for probabilities and score
//! derivatives. It computes the softmax correction from the original `BF16` cotangent and saved output. The fixed
//! gains let the kernel prepare all three `E4M3` matrices before the backward pass.
//!
//! The balanced and hybrid recipes are experimental. Their reference checks reproduce the chosen rounding.
//! To assess training quality, also compare the gradients and optimizer updates against `BF16` at the same weights.
//! Rounding the scores can change which keys receive most of the probability. Even with identical forward results,
//! errors in the backward pass can accumulate across layers. Use `--cuda --fused` for a `BF16` baseline.
//!
//! The synthetic inputs use fixed gains of 512 for the four `FP8` input matrices and 256 for probability
//! numerators, probabilities and score derivatives.
//! Values outside the `FP8` range saturate. Recalibrate before changing the data or loss reduction. For example,
//! multiplying the loss by 256 calls for dividing both the output and score cotangent gains by 256 and adjusting
//! the compensating factors accordingly.
//!
//! On a B200, combine `--cuda` with one of these options to use block-scaled tensor core products.
//!
//! - `--mxfp8` uses E4M3 elements with an E8M0 scale per 32 elements in every product.
//! - `--nvfp4-fp8` uses NVFP4 for `Q Kᵀ` and its recomputation, and MXFP8 for the remaining products.
//! - `--nvfp4` uses NVFP4 throughout. Each block of 16 elements has an E4M3 scale chosen by FourOverSix.
//!
//! The kernels pack inputs independently along channels and tokens. The output and separate value gradient visit
//! 64 tokens at a time, preserving one MXFP8 scale for each half. The kernels compute softmax in F32 and quantize
//! the probabilities or score cotangents before multiplying them. The backward pass treats rounding as the identity
//! and uses the encoding along each product's contracting axis. To differentiate softmax, it subtracts the
//! probability-weighted mean of the same packed `dO Vᵀ` products. The two encodings of V can differ, so `dO · O`
//! would give a different mean.
//!
//! By default, the block-scaled kernels take the output cotangent up front and reuse row statistics across both
//! passes. Add `--split` to run forward without the cotangent and keep the channel encodings of Q and K on the
//! GPU. Backward recomputes the row statistics while accumulating the correction for the softmax derivative.
//!
//! With `--online`, MXFP8 and mixed NVFP4/FP8 run split calls and accumulate the numerator while computing row
//! statistics. Backward uses the inner product of the BF16 output and cotangent as an approximate correction.
//! Compared with `--split`, this saves one traversal in each pass. It changes the rounding of the output and
//! the query and key gradients.
//!
//! With `--online --fused`, the query and key gradients share one tile of score derivatives. Each visit encodes
//! that tile twice in MXFP8, once along queries and once along keys. The value gradient uses the probabilities,
//! including the unit probability at each root where the score derivative is zero.
//!
//! The mask excludes invisible keys from softmax. Packing V along tokens still lets a later token or a sibling in the
//! same block influence the scale used to round a visible value. `BF16`, reconstructed, balanced and hybrid modes keep
//! each output independent of invisible inputs.
//!
//! The host interpreter uses 16 channels per head. With the CUDA 13 PJRT plugin, `--cuda` uses 256 channels. Add
//! `--global` to try 512 channels with `BF16` or `--balanced` on the same tree with the same two query heads. The
//! output and separate value gradient visit 64 tokens at a time. The separate query and key gradients visit 16.
//! With `--cuda --global --wide-query`, the BF16 query gradient visits 32 keys at a time. Two blocks each handle
//! 64 query rows and all 512 channels. The key gradient still visits 16 queries at a time.
//!
//! Each mode checks every output and gradient by following parent pointers. The `BF16` and reconstructed modes use an
//! `f64` reference on the original or reconstructed inputs. Other references use `F32` with the same quantization
//! axes and `BF16` output boundaries. They compute each row's normalizer directly, so the summation order can differ
//! from the kernel's. These checks measure implementation error within each mode. Quantizing the scores can change
//! both the output and the gradient direction relative to `BF16`.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention
//! cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention -- --mixed
//! cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention -- --balanced
//! cargo test -p ryft --no-default-features --example kernels_prompt_tree_attention
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --fused
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --global
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --global --wide-query
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --balanced
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --hybrid
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --mixed
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --mxfp8
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --nvfp4-fp8
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda --nvfp4
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --mxfp8 --split
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --nvfp4-fp8 --online
//! cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention \
//!   -- --cuda --mxfp8 --online --fused
//! ```

use std::error::Error;
use std::iter::successors;

use ryft::kernels::KernelCall;
use ryft::{
    And, Array, ArrayElement, ArrayType, BlockDequantize, BlockQuantize, BlockScaleRule, Clamp, ConvertElementType,
    DataType, Div, FillLike, Mul, Nvfp4GlobalScaling, OneLike, ProgramError, Reduce, ReductionKind, Reshape, Transpose,
    Typed, ZeroLike, bf16,
};

use self::kernels::{ROWS, forward, key_gradients, query_gradients, value_gradients};

// The macro generates a separate input for each matrix, statistic and visit table.
#[allow(clippy::too_many_arguments)]
mod kernels;

// The fused backward pass takes all four matrices and the saved row statistics in one call.
#[allow(clippy::too_many_arguments)]
mod fused;

// The `E4M3` backward pass also takes the two `BF16` inputs for replaying the scores.
#[allow(clippy::too_many_arguments)]
mod balanced;

// Each packed matrix contributes its elements, block scales and, for NVFP4, outer factors.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "mosaic")]
mod native;

mod reference;

/// Number of tokens across all trees, a multiple of the output tile size.
const TOKENS: usize = 256;

/// Number of key/value heads.
const GROUPS: usize = 1;

/// Number of query heads sharing one key/value head.
const MEMBERS: usize = 2;

/// Number of query heads.
const HEADS: usize = GROUPS * MEMBERS;

/// Number of tiles that an unsigned byte can address in one window.
const WINDOW_TILES: usize = 256;

/// Arithmetic used for the matrix products in both traversals.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Precision {
    Bf16,
    Balanced,
    Hybrid,
    Reconstructed,
    Mxfp8,
    Nvfp4Fp8,
    Nvfp4,
}

impl Precision {
    /// Whether the products consume block scales directly on the tensor cores.
    fn is_native(self) -> bool {
        matches!(self, Self::Hybrid | Self::Mxfp8 | Self::Nvfp4Fp8 | Self::Nvfp4)
    }

    /// Default tile width for the local query and key gradients.
    fn gradient_width(self) -> usize {
        if self == Self::Nvfp4 { 64 } else { 32 }
    }
}

/// Returns the previous token on the same path, including the jump back to the shared prefix at token 99.
fn parent(token: usize) -> Option<usize> {
    match token {
        0 | 192 | 255 => None,
        99 => Some(15),
        _ => Some(token - 1),
    }
}

/// Builds a list of visible tiles per output tile. Absolute indices use one counted loop. Byte indices restart at zero
/// every 256 tiles, with a separate count for each window.
fn visits(ends: &[u32], width: usize, query_major: bool, index_type: DataType) -> Result<[Array; 2], Box<dyn Error>> {
    let rows = ends.len() / ROWS;
    let columns = ends.len() / width;
    let capacity = if index_type == DataType::U8 { WINDOW_TILES } else { columns };
    let windows = columns.div_ceil(capacity);
    let mut slots = vec![0u32; rows * windows * capacity];
    let mut counts = vec![0u32; rows * windows];
    for row in 0..rows {
        for column in 0..columns {
            let output = row * ROWS..(row + 1) * ROWS;
            let input = column * width..(column + 1) * width;
            let (queries, keys) = if query_major { (output, input) } else { (input, output) };
            if keys.start >= queries.end
                || !ends[keys.start..keys.end.min(queries.end)].iter().any(|&end| end as usize > queries.start)
            {
                continue;
            }

            let window = row * windows + column / capacity;
            slots[window * capacity + counts[window] as usize] = (column % capacity) as u32;
            counts[window] += 1;
        }
    }

    let tiles = Array::matrix(rows, windows * capacity, slots)?.convert_element_type(index_type)?;
    Ok([tiles, Array::matrix(rows, windows, counts)?])
}

/// Generates distinct, reproducible rows of queries, keys, values and output cotangents.
fn matrix<const SIZE: usize>(heads: usize, mut state: u32) -> Result<Array, Box<dyn Error>> {
    let data = (0..TOKENS * heads * SIZE)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            bf16::from_f32((state >> 16) as f32 / 262144.0 - 0.125)
        })
        .collect::<Vec<_>>();
    Ok(Array::from_elements(ArrayType::new_static(DataType::BF16, [TOKENS, heads, SIZE]), &data)?)
}

/// Computes subtree ends from leaves to roots and builds the visit tables for the selected kernels.
fn example<const SIZE: usize, const QUERY_WIDTH: usize>(
    precision: Precision,
    fused: bool,
) -> Result<Vec<Array>, Box<dyn Error>> {
    let mut ends = (1..=TOKENS as u32).collect::<Vec<_>>();
    for token in (0..TOKENS).rev() {
        if let Some(parent) = parent(token) {
            ends[parent] = ends[parent].max(ends[token]);
        }
    }

    let mut inputs = vec![
        matrix::<SIZE>(HEADS, 1)?,
        matrix::<SIZE>(GROUPS, 2)?,
        matrix::<SIZE>(GROUPS, 3)?,
        matrix::<SIZE>(HEADS, 4)?,
        Array::vector(ends.clone())?,
    ];

    // A single loop avoids unrolling every 256-tile window of a long global sequence.
    let index_type = if SIZE == 512 || precision.is_native() { DataType::U32 } else { DataType::U8 };
    inputs.extend(visits(&ends, 64, true, index_type)?);
    if matches!(precision, Precision::Balanced | Precision::Hybrid) {
        let mask = (0..TOKENS).map(|token| if parent(token).is_some() { 1.0f32 } else { 0.0 }).collect::<Vec<_>>();
        inputs.push(Array::vector(mask)?);
    } else if !fused {
        let key_width = if SIZE == 512 { 16 } else { precision.gradient_width() };
        if key_width != 64 {
            inputs.extend(visits(&ends, QUERY_WIDTH, true, index_type)?);
            inputs.extend(visits(&ends, key_width, false, index_type)?);
        }
        inputs.extend(visits(&ends, 64, false, index_type)?);
    }

    Ok(inputs)
}

/// Adapts the [Humans& recipe](https://humansand.ai/blog/nvfp4-rl) to queries, keys and values. Each token and
/// head has its own outer scale. Choosing between four and six as the target magnitude for each block of 16
/// channels reduces reconstruction error. Reconstructing once lets both traversals reuse the same BF16 rows.
/// The backward pass treats the quantizer as the identity when returning gradients to the caller.
fn reconstruct(inputs: &mut [Array]) -> Result<(), ProgramError> {
    for input in &mut inputs[..3] {
        let quantized = input.convert_element_type(DataType::F32)?.block_quantize_with_options(
            16,
            DataType::F4E2M1FN,
            DataType::F8E4M3FN,
            BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
            -1,
            None,
            None,
        )?;

        *input = quantized.block_dequantize(-1, DataType::F32)?.convert_element_type(DataType::BF16)?;
    }

    Ok(())
}

/// Sums the partial gradients from the query heads that share a key/value head.
fn sum_heads<const SIZE: usize, V: Reshape + ConvertElementType + Reduce>(input: &V) -> Result<V, ProgramError> {
    input
        .reshape([TOKENS, GROUPS, MEMBERS, SIZE])?
        .convert_element_type(DataType::F32)?
        .reduce(&[2], ReductionKind::Sum)?
        .convert_element_type(DataType::BF16)
}

/// Computes attention and the cotangents of the three inputs. The backward pass reconstructs probabilities
/// from the saved row maxima and normalizers, so the full matrix of attention weights never leaves a kernel.
fn attention<
    Index: ArrayElement,
    const SIZE: usize,
    const QUERY_WIDTH: usize,
    const KEY_WIDTH: usize,
    const STAGES: usize,
    V,
>(
    inputs: &[V],
) -> Result<[V; 4], ProgramError>
where
    V: KernelCall
        + ZeroLike
        + OneLike
        + ConvertElementType
        + Div
        + Reshape
        + Transpose
        + Mul
        + Reduce
        + And
        + Clamp
        + FillLike,
{
    let [queries, keys, values, cotangents, ends, tiles, counts, backward @ ..] = inputs else {
        return Err(ProgramError::InvalidArgument {
            message: "expected matrices, subtree ends and visit tables".into(),
        });
    };

    // Flatten the heads into the channel axis so that every pass can read the same token-major matrices.
    let queries = queries.reshape([TOKENS, HEADS * SIZE])?;
    let keys = keys.reshape([TOKENS, GROUPS * SIZE])?;
    let values = values.reshape([TOKENS, GROUPS * SIZE])?;
    let end_rows = ends.reshape([1, TOKENS])?;
    let (output, maxima, normalizers) =
        forward::<Index, 64, SIZE, _>(&queries, &keys, &values, &end_rows, tiles, counts)?;

    // Subtracting this inner product from every weight cotangent gives the softmax derivative after
    // multiplication by the normalized probability. Both score gradients read these inner products by head.
    let output = output.reshape([TOKENS, HEADS, SIZE])?;
    let projections = cotangents
        .convert_element_type(DataType::F32)?
        .mul(&output.convert_element_type(DataType::F32)?)?
        .reduce(&[2], ReductionKind::Sum)?
        .transpose([1, 0])?;
    let cotangents = cotangents.reshape([TOKENS, HEADS * SIZE])?;

    let (query_gradient, key_gradient, value_gradient) = match backward {
        [] => fused::backward::<SIZE, MEMBERS, _>(
            &queries,
            &keys,
            &values,
            &cotangents,
            &maxima,
            &normalizers,
            &projections,
            ends,
        )?,
        [mask] => balanced::backward::<SIZE, MEMBERS, _>(
            &queries,
            &keys,
            &values,
            &cotangents,
            &maxima,
            &normalizers,
            &projections,
            ends,
            mask,
        )?,
        [query_tiles, query_counts, key_tiles, key_counts, value_tiles, value_counts] => {
            let query_gradient = query_gradients::<Index, QUERY_WIDTH, SIZE, STAGES, _>(
                &queries,
                &keys,
                &values,
                &cotangents,
                &maxima,
                &normalizers,
                &projections,
                &end_rows,
                query_tiles,
                query_counts,
            )?;
            let key_gradient = key_gradients::<Index, KEY_WIDTH, SIZE, STAGES, _>(
                &queries,
                &keys,
                &values,
                &cotangents,
                &maxima,
                &normalizers,
                &projections,
                ends,
                key_tiles,
                key_counts,
            )?;
            let value_gradient = value_gradients::<Index, 64, SIZE, _>(
                &queries,
                &keys,
                &cotangents,
                &maxima,
                &normalizers,
                ends,
                value_tiles,
                value_counts,
            )?;
            (query_gradient, sum_heads::<SIZE, _>(&key_gradient)?, sum_heads::<SIZE, _>(&value_gradient)?)
        }
        _ => {
            return Err(ProgramError::InvalidArgument {
                message: "expected a root mask, three backward visit tables or no additional inputs".into(),
            });
        }
    };

    Ok([
        output,
        query_gradient.reshape([TOKENS, HEADS, SIZE])?,
        key_gradient.reshape([TOKENS, GROUPS, SIZE])?,
        value_gradient.reshape([TOKENS, GROUPS, SIZE])?,
    ])
}

/// Checks all channels of the output and gradients using the ancestor path of each query, independently of
/// tile selection, the subtree mask, the running softmax and the saved statistics.
fn check<const SIZE: usize>(inputs: &[Array], outputs: &[Array]) -> Result<(), Box<dyn Error>> {
    let queries = inputs[0].elements::<bf16>()?;
    let keys = inputs[1].elements::<bf16>()?;
    let values = inputs[2].elements::<bf16>()?;
    let cotangents = inputs[3].elements::<bf16>()?;
    let mut output = vec![0f64; queries.len()];
    let mut query_gradient = vec![0f64; queries.len()];
    let mut key_gradient = vec![0f64; keys.len()];
    let mut value_gradient = vec![0f64; values.len()];

    for token in 0..TOKENS {
        for head in 0..HEADS {
            let start = (token * HEADS + head) * SIZE;
            let scores = successors(Some(token), |&key| parent(key))
                .map(|key| {
                    let offset = (key * GROUPS + head / MEMBERS) * SIZE;
                    let score = (0..SIZE).map(|i| queries[start + i].to_f64() * keys[offset + i].to_f64()).sum::<f64>();
                    let gradient =
                        (0..SIZE).map(|i| cotangents[start + i].to_f64() * values[offset + i].to_f64()).sum::<f64>();
                    (offset, score, gradient)
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().map(|&(_, score, _)| score).fold(f64::NEG_INFINITY, f64::max);
            let sum = scores.iter().map(|&(_, score, _)| (score - maximum).exp()).sum::<f64>();
            let correction =
                scores.iter().map(|&(_, score, gradient)| (score - maximum).exp() * gradient / sum).sum::<f64>();
            for (offset, score, gradient) in scores {
                let weight = (score - maximum).exp() / sum;
                let derivative = weight * (gradient - correction);
                for i in 0..SIZE {
                    output[start + i] += weight * values[offset + i].to_f64();
                    query_gradient[start + i] += derivative * keys[offset + i].to_f64();
                    key_gradient[offset + i] += derivative * queries[start + i].to_f64();
                    value_gradient[offset + i] += weight * cotangents[start + i].to_f64();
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
        assert_eq!(actual.r#type().static_dimensions().unwrap(), [TOKENS, heads, SIZE]);
        check_metrics(actual, &expected, name)?;
    }
    Ok(())
}

/// Bounds the relative error of the entire tensor, including small entries near zero.
fn check_metrics(actual: &Array, expected: &[f64], name: &str) -> Result<(), Box<dyn Error>> {
    let actual = actual.elements::<bf16>()?;
    assert_eq!(actual.len(), expected.len());
    let error = actual.iter().zip(expected).map(|(a, &b)| (a.to_f64() - b).powi(2)).sum::<f64>();
    let norm = expected.iter().map(|value| value * value).sum::<f64>();
    let relative = if norm == 0.0 {
        assert_eq!(error, 0.0);
        0.0
    } else {
        (error / norm).sqrt()
    };
    println!("{name} relative L2 error against the reference = {relative:.6}");
    assert!(relative < 0.01);
    Ok(())
}

/// Runs the forward and backward passes and checks the results.
fn main() -> Result<(), Box<dyn Error>> {
    let mut precision = Precision::Bf16;
    let mut cuda = false;
    let mut global = false;
    let mut wide_query = false;
    let mut split = false;
    let mut online = false;
    let mut fused = false;
    for option in std::env::args().skip(1) {
        let selected = match option.as_str() {
            "--cuda" => {
                cuda = true;
                continue;
            }
            "--global" => {
                global = true;
                continue;
            }
            "--wide-query" => {
                wide_query = true;
                continue;
            }
            "--split" => {
                split = true;
                continue;
            }
            "--online" => {
                online = true;
                continue;
            }
            "--fused" => {
                fused = true;
                continue;
            }
            "--balanced" => Precision::Balanced,
            "--hybrid" => {
                online = true;
                fused = true;
                Precision::Hybrid
            }
            "--mixed" => Precision::Reconstructed,
            "--mxfp8" => Precision::Mxfp8,
            "--nvfp4-fp8" => Precision::Nvfp4Fp8,
            "--nvfp4" => Precision::Nvfp4,
            _ => {
                return Err(
                    "expected `--cuda`, `--global`, `--wide-query`, `--fused`, `--split`, `--online`, `--balanced`, \
                     `--hybrid`, `--mixed`, `--mxfp8`, `--nvfp4-fp8` or `--nvfp4`"
                        .into(),
                );
            }
        };

        if precision != Precision::Bf16 {
            return Err("choose at most one precision option".into());
        }

        precision = selected;
    }

    if wide_query && (!cuda || !global || fused || precision != Precision::Bf16) {
        return Err("`--wide-query` requires `--cuda --global` with separate BF16 gradients".into());
    }

    if global && (!cuda || !matches!(precision, Precision::Bf16 | Precision::Balanced)) {
        return Err("`--global` requires `--cuda` with BF16 or `--balanced`".into());
    }

    if fused && precision.is_native() && !online {
        return Err("`--fused` with block-scaled products requires `--online`".into());
    }

    if online && !matches!(precision, Precision::Mxfp8 | Precision::Nvfp4Fp8 | Precision::Hybrid) {
        return Err("`--online` requires `--hybrid`, `--mxfp8` or `--nvfp4-fp8`".into());
    }

    if split && !precision.is_native() {
        return Err("`--split` requires a block-scaled precision".into());
    }

    if cuda {
        #[cfg(feature = "mosaic")]
        return if wide_query {
            cuda::run::<512, 32>(precision, split, online, fused)
        } else if global {
            cuda::run::<512, 16>(precision, split, online, fused)
        } else {
            cuda::run::<256, 32>(precision, split, online, fused)
        };

        #[cfg(not(feature = "mosaic"))]
        return Err("use --features mosaic,cuda-13 for the B200 example".into());
    }

    if precision.is_native() {
        return Err("native block-scaled products require `--cuda`".into());
    }

    let mut inputs = example::<16, 32>(precision, fused)?;
    if precision == Precision::Reconstructed {
        reconstruct(&mut inputs)?;
    }

    let outputs = attention::<u8, 16, 32, 32, 4, _>(&inputs)?;
    if precision == Precision::Balanced {
        return reference::check_fp8::<16>(&inputs, &outputs, precision);
    }
    check::<16>(&inputs, &outputs)
}

/// Runs the attention kernels, including layout changes and any saved encodings, on the GPU.
#[cfg(feature = "mosaic")]
mod cuda {
    use std::error::Error;
    use std::num::NonZeroUsize;

    use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCallContext, KernelSchedule};
    use ryft::mosaic::kernels::gpu::{
        Compiler, GpuOperation, Launch, Mma, Options, Target, nvfp4_dequantize, nvfp4_quantize,
    };
    use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
    use ryft::pjrt::Value as PjrtValue;
    use ryft::xla::{CompilationOptions, KernelCompilerBinding, PlacementOptions, Platform, Session, Type, Value};
    use ryft::{
        ArrayType, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ParameterProjection, ProgramError, Reshape, StagedFunction,
        Typed, kernel,
    };

    use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, attention, check, example, fused, reconstruct};

    /// Each warp rounds one head of one token. Packed values and scales stay in shared memory.
    #[kernel(
        extension = GpuOperation,
        grid(tile = input.shape()[0] / 4),
        requires = input.shape()[0] % 4 == 0 && input.shape()[1] == 256,
    )]
    fn reconstruct_rows(
        #[input(data_type = BF16, rank = 2, block = [4, 256], index = [tile, 0])] input: &Array,
        #[output(data_type = BF16, shape = [input.shape()[0], 256], block = [4, 256], index = [tile, 0])]
        output: &mut Array,
    ) {
        let (elements, scales, outer) =
            nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
        output.store(nvfp4_dequantize(elements, scales, outer));
    }

    /// A root sees only itself. Adding infinity to its row maximum masks the whole row when computing
    /// score derivatives. Each tree occupies the interval from its root to its exclusive subtree end.
    fn root_mask(ends: &[u32]) -> Vec<f32> {
        let mut mask = vec![0.0; ends.len()];
        let mut root = 0;
        for (token, &end) in ends.iter().enumerate() {
            if token == root {
                mask[token] = f32::INFINITY;
                root = end as usize;
            }
        }
        mask
    }

    /// Compiles for the selected GPU and copies only the four final results back to the host.
    pub(super) fn run<const SIZE: usize, const QUERY_WIDTH: usize>(
        precision: Precision,
        split: bool,
        online: bool,
        fused: bool,
    ) -> Result<(), Box<dyn Error>> {
        let session = Session::builder().platform(Platform::Cuda).build()?;
        let device = session.client().addressable_devices()?.into_iter().next().ok_or("no CUDA device")?;
        let PjrtValue::String(capability) = device.attribute("compute_capability")? else {
            return Err("the device does not report its compute capability".into());
        };
        let (major, minor) = capability.split_once('.').ok_or("malformed compute capability")?;
        let mut target = Target::new(major.parse()?, minor.parse()?)?;
        let attributes = device.attributes()?;
        if let Some(PjrtValue::I64(count)) = attributes.get("core_count")
            && let Ok(count) = usize::try_from(*count)
            && let Some(count) = NonZeroUsize::new(count)
        {
            target = target.with_multiprocessor_count(count);
        }
        if let Some(PjrtValue::I64(bytes)) = attributes.get("shared_memory_per_block_optin")
            && *bytes > 0
        {
            target = target.with_maximum_shared_memory_bytes(usize::try_from(*bytes)?)?;
        }

        // Four warps handle the rows and two issue copies and matrix instructions. For the wide query gradient,
        // each worker handles 16 rows across both channel halves. The fused backward kernel chooses its own launch.
        let stages = if SIZE == 512 || precision.is_native() { 2 } else { 3 };
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            target.clone(),
            Options::default().with_launch(Launch::new(192)?).with_mma(Mma::Tmem),
            KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap()),
            MosaicGpuCustomCallAdapter,
            DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
        )?;
        let binding = if precision == Precision::Balanced {
            super::balanced::with_backward::<SIZE, MEMBERS>(binding, target, TOKENS, HEADS)?
        } else if fused && precision.is_native() {
            super::native::with_backward(binding, target, precision)?
        } else if fused {
            fused::with_backward::<SIZE, MEMBERS>(binding, target, TOKENS, HEADS)?
        } else {
            binding
        };

        let mut inputs = example::<SIZE, QUERY_WIDTH>(precision, fused)?;
        if online && precision != Precision::Hybrid {
            inputs.push(ryft::Array::vector(root_mask(&inputs[4].elements::<u32>()?))?);
        }
        let options = CompilationOptions::new(session.mesh([])?).with_kernel_compiler_binding(binding);
        let mut arguments = session
            .place(inputs.clone(), PlacementOptions::default())?
            .into_iter()
            .map(Value::Array)
            .collect::<Vec<_>>();
        let count = arguments.len();
        let execute = |arguments: Vec<Value>, forward: bool| -> Result<Vec<Value>, Box<dyn Error>> {
            let types = arguments.iter().map(|value| value.r#type().into_owned()).collect();
            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                |_, _, inputs| {
                    let mut inputs = inputs.project_parameters::<ArrayType>()?;
                    if precision == Precision::Reconstructed {
                        for (input, heads) in inputs.iter_mut().zip([HEADS, GROUPS, GROUPS]) {
                            let rows = input.reshape([TOKENS * heads, 256])?;
                            let definition =
                                reconstruct_rows::definition(&rows.r#type()).map_err(ProgramError::custom)?;
                            let rounded = input.value().context().call_projected_kernel(&definition, &[rows])?;
                            *input = rounded[0].reshape([TOKENS, heads, 256])?;
                        }
                    }

                    let outputs = if forward {
                        super::native::forward(&inputs, precision, online)?
                    } else if precision.is_native() {
                        let (inputs, saved) = inputs.split_at(count);
                        super::native::attention(inputs, precision, saved, online)?
                    } else if SIZE == 512 {
                        Vec::from(attention::<u32, SIZE, QUERY_WIDTH, 16, 2, _>(&inputs)?)
                    } else {
                        Vec::from(attention::<u8, SIZE, QUERY_WIDTH, 32, 4, _>(&inputs)?)
                    };
                    Ok(outputs.into_iter().map(|output| output.into_value()).collect())
                },
                vec![],
                types,
                options.clone(),
            )?;
            let compiled = staged.lower(&session)?.compile(&session)?;
            Ok(compiled.into_executable().execute(&session, arguments)?)
        };

        let mut outputs = Vec::new();
        if split || online {
            // Only the separate statistics traversal needs the second query-major table. Online backward
            // reuses the output and both row statistics in addition to the channel encodings of Q and K.
            let end = if online || precision == Precision::Nvfp4 { 7 } else { 9 };
            let mut state = execute([&arguments[..3], &arguments[4..end]].concat(), true)?;
            outputs.push(if online { state[0].clone() } else { state.remove(0) });
            arguments.extend(state);
        }
        outputs.extend(execute(arguments, false)?);

        let mut host = Vec::new();
        for output in outputs {
            host.push(output.as_array().ok_or("expected an array output")?.copy_to_host()?);
        }

        if matches!(precision, Precision::Balanced | Precision::Hybrid) {
            return super::reference::check_fp8::<SIZE>(&inputs, &host, precision);
        }
        if precision.is_native() {
            return super::reference::check(&inputs, &host, precision, online, fused);
        }
        if precision == Precision::Reconstructed {
            reconstruct(&mut inputs)?;
        }
        check::<SIZE>(&inputs, &host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_visits() -> Result<(), Box<dyn Error>> {
        // Every token after the root is a leaf. The last query tile sees the root in the first window and
        // its own four key tiles in the next. In reverse, every query tile must visit the root.
        let tokens = WINDOW_TILES * 32 + ROWS;
        let mut ends = (1..=tokens as u32).collect::<Vec<_>>();
        ends[0] = tokens as u32;
        let [tiles, counts] = visits(&ends, 32, true, DataType::U8)?;
        let last = tokens / ROWS - 1;
        assert_eq!(&counts.elements::<u32>()?[last * 2..], &[1, 4]);
        let tiles = tiles.elements::<u8>()?;
        assert_eq!(tiles[last * 2 * WINDOW_TILES], 0);
        assert_eq!(&tiles[(last * 2 + 1) * WINDOW_TILES..][..4], &[0, 1, 2, 3]);

        let [tiles, counts] = visits(&ends, 32, false, DataType::U8)?;
        assert_eq!(&counts.elements::<u32>()?[..4], &[256, 4, 4, 0]);
        assert_eq!(&tiles.elements::<u8>()?[255..260], &[255, 0, 1, 2, 3]);

        // Absolute indices retain the high bits when a single traversal crosses a window boundary.
        let [tiles, counts] = visits(&ends, 16, true, DataType::U32)?;
        assert_eq!(counts.elements::<u32>()?[last], 9);
        let start = last * (tokens / 16);
        assert_eq!(&tiles.elements::<u32>()?[start..start + 9], &[0, 512, 513, 514, 515, 516, 517, 518, 519]);
        Ok(())
    }

    #[test]
    fn test_reconstruct() -> Result<(), Box<dyn Error>> {
        let inputs = example::<16, 32>(Precision::Bf16, false)?;
        let mut mixed = inputs.clone();
        reconstruct(&mut mixed)?;
        for (original, rounded) in inputs[..3].iter().zip(&mixed[..3]) {
            assert_eq!(original.r#type(), rounded.r#type());
            assert_ne!(original.storage_bytes(), rounded.storage_bytes());
        }
        assert_eq!(inputs[3..], mixed[3..]);
        Ok(())
    }

    #[test]
    fn test_attention_wide_query() -> Result<(), Box<dyn Error>> {
        let narrow = example::<512, 16>(Precision::Bf16, false)?;
        let wide = example::<512, 32>(Precision::Bf16, false)?;
        assert_eq!(narrow[8].elements::<u32>()?, [8, 11]);
        assert_eq!(wide[8].elements::<u32>()?, [4, 6]);
        assert_eq!(&wide[7].elements::<u32>()?[8..14], &[0, 3, 4, 5, 6, 7]);
        assert_eq!(wide[9..], narrow[9..]);

        // Interpret the global tables with fewer channels. The last key tile spans two trees.
        // Token 255 is a root and can see only itself.
        let mut inputs = example::<16, 32>(Precision::Bf16, false)?;
        inputs[5..].clone_from_slice(&wide[5..]);
        let outputs = attention::<u32, 16, 32, 16, 2, _>(&inputs)?;
        let values = inputs[2].elements::<bf16>()?;
        let output = outputs[0].elements::<bf16>()?;
        for row in output[(TOKENS - 1) * HEADS * 16..].chunks_exact(16) {
            assert_eq!(row, &values[(TOKENS - 1) * 16..]);
        }
        check::<16>(&inputs, &outputs)
    }

    #[cfg(feature = "mosaic")]
    #[test]
    fn test_attention_wide_query_placement() -> Result<(), Box<dyn Error>> {
        use std::num::NonZeroUsize;

        use ryft::kernels::{KernelCompiler, KernelSchedule, KernelSetting};
        use ryft::mosaic::kernels::gpu::{Compiler, Exponential, Launch, Mma, Options, Target};

        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let q = ArrayType::new_static(DataType::BF16, [TOKENS, HEADS * 512]);
        let k = ArrayType::new_static(DataType::BF16, [TOKENS, GROUPS * 512]);
        let stats = ArrayType::new_static(DataType::F32, [HEADS, TOKENS]);
        let ends = ArrayType::new_static(DataType::U32, [1, TOKENS]);
        let inputs = example::<512, 32>(Precision::Bf16, false)?;
        let tiles = inputs[7].r#type().into_owned();
        let counts = inputs[8].r#type().into_owned();
        let definition = kernels::query_gradients::definition::<u32, 32, 512, 2>(
            &q, &k, &k, &q, &stats, &stats, &stats, &ends, &tiles, &counts,
        )?;
        let kernel = definition.verify()?;
        for exponential in [Exponential::Default, Exponential::Approximate] {
            let options =
                Options::default().with_launch(Launch::new(192)?).with_mma(Mma::Tmem).with_exponential(exponential);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let KernelSetting::Applied(placement) = &report.settings()["product_placement"] else {
                panic!("missing product placement");
            };
            assert!(placement.contains("interleaved halves"), "{placement}");
            let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
            assert_eq!(compiled.launch().threads_per_block(), 192);
            assert_eq!(compiled.shared_memory_bytes(), 230660);
        }
        Ok(())
    }

    #[test]
    fn test_attention_fused() -> Result<(), Box<dyn Error>> {
        // The two query heads share a key/value head. The second branch crosses a tile boundary, so its last queries
        // receive contributions from both key tiles. The final padding token sees only itself.
        let inputs = example::<16, 32>(Precision::Bf16, true)?;
        let outputs = attention::<u8, 16, 32, 32, 4, _>(&inputs)?;
        check::<16>(&inputs, &outputs)
    }

    #[test]
    fn test_attention_fused_large_scores() -> Result<(), Box<dyn Error>> {
        // Queries that are 256 times larger spread the scores of a row over more than 5.5, so that a later key tile
        // moves the reference of the online softmax.
        let mut inputs = example::<16, 32>(Precision::Bf16, true)?;
        let queries = inputs[0].elements::<bf16>()?;
        let queries = queries.iter().map(|query| bf16::from_f32(query.to_f32() * 256.0)).collect::<Vec<_>>();
        inputs[0] = Array::from_elements(ArrayType::new_static(DataType::BF16, [TOKENS, HEADS, 16]), &queries)?;
        let outputs = attention::<u8, 16, 32, 32, 4, _>(&inputs)?;
        check::<16>(&inputs, &outputs)
    }

    #[test]
    fn test_attention_fused_head_accumulation() -> Result<(), Box<dyn Error>> {
        // Tokens 1 and 2 attend equally to themselves and token 0. Their values cancel the root's value, so the
        // output and its projection are zero at both tokens.
        let mut ends = (1..=ROWS as u32).collect::<Vec<_>>();
        ends[0] = 3;
        let mut values = vec![bf16::ONE; ROWS];
        values[1..3].fill(-bf16::ONE);
        let mut normalizers = [1f32; ROWS];
        normalizers[1..3].fill(2.0);
        let zeros = Array::matrix(8, ROWS, vec![0f32; 8 * ROWS])?;

        // The first and last heads contribute 1 + 1/256 and -1 to both root gradients. Rounding the first
        // contribution to BF16 before summing the heads would lose the residual.
        let mut cotangents = vec![bf16::ZERO; ROWS * 8];
        cotangents[8] = bf16::from_f32(2.0);
        cotangents[15] = bf16::from_f32(-2.0);
        cotangents[16] = bf16::from_f32(1.0 / 128.0);
        let (_, key, value) = fused::backward::<1, 8, _>(
            &Array::matrix(ROWS, 8, vec![bf16::ONE; ROWS * 8])?,
            &Array::matrix(ROWS, 1, vec![bf16::ZERO; ROWS])?,
            &Array::matrix(ROWS, 1, values)?,
            &Array::matrix(ROWS, 8, cotangents)?,
            &zeros,
            &Array::matrix(8, ROWS, normalizers.repeat(8))?,
            &zeros,
            &Array::vector(ends)?,
        )?;

        let mut expected = [bf16::ZERO; ROWS];
        expected[0] = bf16::from_f32(1.0 / 256.0);
        expected[2] = -expected[0];
        assert_eq!(key.elements::<bf16>()?, expected);
        expected[2] = expected[0];
        assert_eq!(value.elements::<bf16>()?, expected);
        Ok(())
    }

    #[test]
    fn test_attention_fused_empty_interval() -> Result<(), Box<dyn Error>> {
        // With no queries to visit, both accumulators and the shared query gradient retain their initial values.
        let matrix = Array::matrix(128, 256, vec![bf16::ONE; 128 * 256])?;
        let statistics = Array::matrix(1, 128, vec![1f32; 128])?;
        let ends = Array::vector(vec![0u32; 128])?;
        let (query, key, value) = fused::backward::<256, 1, _>(
            &matrix,
            &matrix,
            &matrix,
            &matrix,
            &statistics,
            &statistics,
            &statistics,
            &ends,
        )?;
        let zero = matrix.zero_like()?;
        assert_eq!(query, zero);
        assert_eq!(key, zero);
        assert_eq!(value, zero);
        Ok(())
    }

    #[test]
    fn test_attention_balanced() -> Result<(), Box<dyn Error>> {
        let mut inputs = example::<16, 32>(Precision::Balanced, true)?;
        let outputs = attention::<u8, 16, 32, 32, 4, _>(&inputs)?;
        reference::check_fp8::<16>(&inputs, &outputs, Precision::Balanced)?;

        // Token 99 starts a sibling branch in the same tile as token 98. Its cotangent cannot contribute to the keys
        // and values on the first branch, including through the scaling factors.
        let mut cotangents = inputs[3].elements::<bf16>()?;
        cotangents[99 * HEADS * 16..100 * HEADS * 16].fill(bf16::ZERO);
        inputs[3] = Array::from_elements(ArrayType::new_static(DataType::BF16, [TOKENS, HEADS, 16]), &cotangents)?;
        let changed = attention::<u8, 16, 32, 32, 4, _>(&inputs)?;
        for index in [2, 3] {
            let original = outputs[index].elements::<bf16>()?;
            let updated = changed[index].elements::<bf16>()?;
            let branch = 16 * GROUPS * 16..99 * GROUPS * 16;
            assert_eq!(original[branch.clone()], updated[branch]);
            assert_ne!(original, updated);
        }
        Ok(())
    }

    #[test]
    fn test_check_metrics_zero_gradient() -> Result<(), Box<dyn Error>> {
        check_metrics(&Array::vector(vec![bf16::ZERO; 2])?, &[0.0, 0.0], "query gradient")
    }
}
