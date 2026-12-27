//! Keep the forward pass and score replay in `BF16`. Use `E4M3` for the other four backward products. Each query has
//! its own multiplier so that its rounding cannot depend on unrelated branches.

#[cfg(feature = "mosaic")]
use std::error::Error;

use ryft::kernels::KernelCall;
use ryft::{
    And, Clamp, ConvertElementType, DataType, Div, FillLike, Mul, OneLike, ProgramError, Reshape, Transpose, ZeroLike,
    kernel,
};

#[cfg(feature = "mosaic")]
use ryft::ArrayType;
#[cfg(feature = "mosaic")]
use ryft::kernels::{KernelDefinition, KernelError};
#[cfg(feature = "mosaic")]
use ryft::mosaic::kernels::gpu::Target;
#[cfg(feature = "mosaic")]
use ryft::xla::KernelCompilerBinding;

use super::kernels::{ROWS, gradient_weights, query_visits, reverse_mask};

#[cfg(feature = "mosaic")]
use super::fused;

/// The example draws Q, K, V and dO from `[-0.125, 0.125]`. Their fixed gain maps that interval to `[-64, 64]`.
pub(super) const INPUT_GAIN: f32 = 512.0;

/// Both probabilities and score cotangents use the same fixed gain in addition to the multiplier for each query.
pub(super) const WEIGHT_GAIN: f32 = 256.0;

/// Undo the two fixed gains after accumulating the products in `F32`.
pub(super) const OUTPUT_SCALE: f32 = 1.0 / (INPUT_GAIN * WEIGHT_GAIN);

/// Replay the probabilities in `F32`. The two score gradients share one rounded tile, which the query gradient reads
/// transposed. The value gradient needs the probability even at roots where the score derivative is zero.
#[kernel(
    inline_helpers(query_visits, reverse_mask, gradient_weights),
    grid(
        group = grouped(keys.shape()[1] / SIZE, 2 - (keys.shape()[1] / SIZE) % 2),
        tile = keys.shape()[0] / ROWS,
    ),
    requires = (MEMBERS == 1 || MEMBERS == 2 || MEMBERS == 8)
        && keys.shape()[0] % ROWS == 0 && keys.shape()[1] % SIZE == 0
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && encoded_queries.shape()[0] == queries.shape()[0] && encoded_queries.shape()[1] == queries.shape()[1]
        && encoded_keys.shape()[0] == keys.shape()[0] && encoded_keys.shape()[1] == keys.shape()[1]
        && factors.shape()[0] == maxima.shape()[0] && factors.shape()[1] == maxima.shape()[1]
        && query_gradients.shape()[0] == queries.shape()[0] && query_gradients.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == queries.shape()[1] && maxima.shape()[1] == queries.shape()[0]
        && inverse_normalizers.shape()[0] == maxima.shape()[0] && inverse_normalizers.shape()[1] == maxima.shape()[1]
        && projections.shape()[0] == maxima.shape()[0] && projections.shape()[1] == maxima.shape()[1]
        && subtree_ends.shape()[0] == keys.shape()[0],
)]
fn gradients<const SIZE: usize, const MEMBERS: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE], index = [tile, group])] values: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] cotangents: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] encoded_queries: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE], index = [tile, group])] encoded_keys: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] inverse_normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = F32, rank = 2)] factors: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1]],
        block = [ROWS, SIZE],
        index = [tile, group],
    )]
    key_gradients: &mut Array,
    #[output(
        data_type = BF16,
        shape = [values.shape()[0], values.shape()[1]],
        block = [ROWS, SIZE],
        index = [tile, group],
    )]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    let encoded_key = encoded_keys.load();
    let ends = subtree_ends.load();
    let query_tiles = queries.tiles([ROWS, SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([ROWS, SIZE]).pad(0.0);
    let encoded_tiles = encoded_queries.tiles([ROWS, SIZE]).pad(0.0);
    let factor_tiles = factors.tiles([1, ROWS]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, ROWS]).pad(0.0);
    let inverse_normalizer_tiles = inverse_normalizers.tiles([1, ROWS]).pad(1.0);
    let projection_tiles = projections.tiles([1, ROWS]).pad(0.0);
    let updates = query_gradients.tiles([ROWS, SIZE]);
    let key_tile = tile as u32;
    let first_head = (group as u32) * scalar::<u32>(MEMBERS);

    let mut key_gradient = zeros::<f32>([ROWS, SIZE]);
    let mut value_gradient = zeros::<f32>([ROWS, SIZE]);

    let count = query_visits::<ROWS, MEMBERS>(ends, key_tile, scalar::<u32>(queries.shape()[0] / ROWS));
    let mut offset = 0u32;

    // Visit every head in the group before advancing to the next query tile. The supported group sizes are powers of
    // two, so the low bits of the offset select the head.
    #[bound(keys.shape()[0] / ROWS * MEMBERS)]
    while offset < count {
        let query_tile = key_tile + offset / scalar::<u32>(MEMBERS);
        let head = first_head + (offset & scalar::<u32>(MEMBERS - 1));
        let query = query_tiles.load([query_tile, head]);
        let cotangent = cotangent_tiles.load([query_tile, head]);
        let encoded_query = encoded_tiles.load([query_tile, head]);
        let factor = factor_tiles.load([head, query_tile]);
        let maximum = maximum_tiles.load([head, query_tile]);
        let inverse_normalizer = inverse_normalizer_tiles.load([head, query_tile]);
        let projection = projection_tiles.load([head, query_tile]);
        let allowed = reverse_mask::<ROWS, ROWS>(query_tile, key_tile, ends);

        let scores = key.dot::<f32>(query.transpose([1, 0]));
        let gradient = value.dot::<f32>(cotangent.transpose([1, 0]));
        let (score_cotangents, probabilities) =
            gradient_weights(scores, gradient, allowed, maximum, inverse_normalizer, factor, projection);

        key_gradient += score_cotangents.dot::<f32>(encoded_query);
        value_gradient += probabilities.dot::<f32>(cotangent);
        let partial = score_cotangents.transpose([1, 0]).dot::<f32>(encoded_key);
        updates.reduce_sum([query_tile, head], partial);
        offset += 1u32;
    }

    // The query multipliers cancel in both sums. Undo the two fixed gains with `OUTPUT_SCALE` (2⁻¹⁷).
    let output_scale = 7.629_394_5e-6f32;
    key_gradients.store((key_gradient * output_scale) as bf16);
    value_gradients.store((value_gradient * output_scale) as bf16);
}

/// Scale P and dS up by the same amount that Q and dO are scaled down. Restore the projection before subtracting the
/// original `BF16` output's inner product with dO. The mask zeroes both terms at roots.
pub(super) fn backward<const SIZE: usize, const MEMBERS: usize, V>(
    queries: &V,
    keys: &V,
    values: &V,
    cotangents: &V,
    maxima: &V,
    normalizers: &V,
    projections: &V,
    ends: &V,
    mask: &V,
) -> Result<(V, V, V), ProgramError>
where
    V: KernelCall + ZeroLike + OneLike + FillLike + ConvertElementType + Div + Mul + Reshape + Transpose + And + Clamp,
{
    let shape = maxima.r#type().static_dimensions().unwrap();
    let [heads, tokens] = [shape[0], shape[1]];
    let inverse = normalizers.one_like()?.div(normalizers)?;
    let gain = row_gain(&inverse)?;
    let weights = inverse.mul(&gain)?.mul(&inverse.fill_like(WEIGHT_GAIN)?)?;
    let factors = gain.mul(mask)?.mul(&gain.fill_like(1.0 / (INPUT_GAIN * INPUT_GAIN))?)?;
    let projections = projections.mul(mask)?;

    let rows = [tokens, heads, SIZE];
    let flat = [tokens, heads * SIZE];
    let gain = gain.transpose([1, 0])?.reshape([tokens, heads, 1])?;
    let multiplier = gain.fill_like(INPUT_GAIN)?.div(&gain)?;
    let query = encode(&queries.reshape(rows)?, &multiplier)?.reshape(flat)?;
    let cotangent = encode(&cotangents.reshape(rows)?, &multiplier)?.reshape(flat)?;
    let input_gain = keys.convert_element_type(DataType::F32)?.fill_like(INPUT_GAIN)?;
    let key = encode(keys, &input_gain)?;
    let value = encode(values, &input_gain)?;

    let initial = queries.convert_element_type(DataType::F32)?.zero_like()?;
    let (query, key, value) = gradients::<SIZE, MEMBERS, _>(
        queries,
        keys,
        &value,
        &cotangent,
        &query,
        &key,
        maxima,
        &weights,
        &projections,
        &factors,
        ends,
        &initial,
    )?;

    // Each call starts dQ from zero, so the query multiplier can be removed after the last reduction.
    let scale = gain.fill_like(OUTPUT_SCALE)?.div(&gain)?;
    let query = query.reshape(rows)?.mul(&scale)?.reshape(flat)?.convert_element_type(DataType::BF16)?;
    Ok((query, key, value))
}

/// Split products across blocks in the same way as the fused `BF16` backward pass.
#[cfg(feature = "mosaic")]
pub(super) fn with_backward<const SIZE: usize, const MEMBERS: usize>(
    binding: KernelCompilerBinding,
    target: Target,
    tokens: usize,
    heads: usize,
) -> Result<KernelCompilerBinding, Box<dyn Error>> {
    let definition = gradients_definition::<SIZE, MEMBERS>(tokens, heads)?;
    fused::attach(binding, target, &definition)
}

/// The saved reciprocal is the largest probability in its row. Strip its significand to choose the smallest power of
/// two that lifts that probability to at least 1/16, with a cap of 32 for very diffuse rows.
fn row_gain<V: And + Clamp + ConvertElementType + Div + FillLike + OneLike>(inverse: &V) -> Result<V, ProgramError> {
    let exponent = inverse
        .bitcast_element_type(DataType::U32)?
        .and(&inverse.fill_like(f32::INFINITY)?.bitcast_element_type(DataType::U32)?)?
        .bitcast_element_type(DataType::F32)?;
    inverse
        .fill_like(1.0f32 / 16.0)?
        .div(&exponent)?
        .clamp(&inverse.one_like()?, &inverse.fill_like(32.0f32)?)
}

/// Saturate before conversion. An out-of-range `E4M3` encoding can otherwise produce a NaN.
pub(super) fn encode<V: Clamp + ConvertElementType + FillLike + Mul>(input: &V, gain: &V) -> Result<V, ProgramError> {
    let scaled = input.convert_element_type(DataType::F32)?.mul(gain)?;
    scaled
        .clamp(&scaled.fill_like(-448.0f32)?, &scaled.fill_like(448.0f32)?)?
        .convert_element_type(DataType::F8E4M3FN)
}

#[cfg(feature = "mosaic")]
fn gradients_definition<const SIZE: usize, const MEMBERS: usize>(
    tokens: usize,
    heads: usize,
) -> Result<KernelDefinition, KernelError> {
    let queries = ArrayType::new_static(DataType::BF16, [tokens, heads * SIZE]);
    let keys = ArrayType::new_static(DataType::BF16, [tokens, heads / MEMBERS * SIZE]);
    let encoded_queries = ArrayType::new_static(DataType::F8E4M3FN, [tokens, heads * SIZE]);
    let encoded_keys = ArrayType::new_static(DataType::F8E4M3FN, [tokens, heads / MEMBERS * SIZE]);
    let statistics = ArrayType::new_static(DataType::F32, [heads, tokens]);
    gradients::definition::<SIZE, MEMBERS>(
        &queries,
        &keys,
        &encoded_keys,
        &encoded_queries,
        &encoded_queries,
        &encoded_keys,
        &statistics,
        &statistics,
        &statistics,
        &statistics,
        &ArrayType::new_static(DataType::U32, [tokens]),
        &ArrayType::new_static(DataType::F32, [tokens, heads * SIZE]),
    )
}

#[cfg(test)]
mod tests {
    use ryft::Array;
    #[cfg(feature = "mosaic")]
    use ryft::kernels::KernelCompiler;
    #[cfg(feature = "mosaic")]
    use ryft::mosaic::kernels::gpu::Compiler;

    use super::*;

    #[test]
    fn test_row_gain() -> Result<(), ProgramError> {
        let values = Array::vector(vec![1.0f32, 0.0625, 0.0625f32.next_down(), 0.03125, 1.0 / 60032.0])?;
        assert_eq!(row_gain(&values)?.elements::<f32>()?, [1.0, 1.0, 2.0, 2.0, 32.0]);
        Ok(())
    }

    #[cfg(feature = "mosaic")]
    #[test]
    fn test_gradients_definition() -> Result<(), Box<dyn Error>> {
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let (options, schedule) = fused::configuration();
        for definition in [gradients_definition::<256, 2>(60032, 32)?, gradients_definition::<512, 8>(60032, 32)?] {
            let kernel = definition.verify_with_limit(0)?;
            kernel.compile(&Compiler, &target, &options, &schedule)?;
            Compiler.report(&kernel, &target, &options, &schedule).require_applied("product_pipeline")?;
        }
        Ok(())
    }
}
