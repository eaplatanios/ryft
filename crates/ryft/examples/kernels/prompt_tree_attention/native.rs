//! Block-scaled NVFP4 attention for a B200. The first product in each visit contracts over channels. The last
//! contracts over tokens, so it needs independent blocks and scales along that axis. Only the visited tile of
//! probabilities or score cotangents is ever materialized.

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelError};
use ryft::mosaic::kernels::gpu::{GpuOperation, nvfp4_quantize, tmem_scaled_matmul};
use ryft::xla::ArrayCompilationTracer;
use ryft::{
    ArrayType, DataType, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ProgramError, Reshape, Transpose, Typed, kernel,
};

use super::kernels::{ROWS, reverse_mask, tree_mask};
use super::{GROUPS, HEADS, MEMBERS, TOKENS, sum_heads};

/// Number of channels in a head.
pub(super) const SIZE: usize = 256;

/// Number of tokens in one NVFP4 contraction.
pub(super) const WIDTH: usize = 64;

/// Number of output tiles per head. Keeping the stride constant lets Mosaic prove that each input window
/// is complete, so an invariant matrix operand can borrow its original storage.
const ROW_TILES: usize = TOKENS / ROWS;

/// Each row has one F32 outer factor and one E4M3 scale per block of 16 elements.
#[kernel(
    extension = GpuOperation,
    grid(tile = input.shape()[0] / 4),
    requires = input.shape()[0] % 4 == 0 && input.shape()[1] == K,
)]
fn pack<const K: usize>(
    #[input(data_type = BF16, rank = 2, block = [4, K], index = [tile, 0])] input: &Array,
    #[output(data_type = U8, shape = [input.shape()[0], K / 2], block = [4, K / 2], index = [tile, 0])]
    elements: &mut Array,
    #[output(data_type = F8E4M3FN, shape = [input.shape()[0], K / 16], block = [4, K / 16], index = [tile, 0])]
    scales: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0], 1], block = [4, 1], index = [tile, 0])] outer: &mut Array,
) {
    let (packed, blocks, factors) =
        nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(factors);
}

/// The hardware applies the block scales during accumulation. Keep the query-side factor first even when
/// recomputing transposed scores so that reversing a product preserves both F32 rounding steps.
#[kernel(inline, extension = GpuOperation)]
fn product<const SHARING: usize>(
    left: &Array,
    left_scales: &Array,
    left_outer: &Array,
    right: &Array,
    right_scales: &Array,
    right_outer: &Array,
) -> Array {
    let columns = right_outer.transpose([1, 0]);
    let result = tmem_scaled_matmul(left, right, left_scales, right_scales);

    #[specialize]
    let scaled = if SHARING == 1 { result * left_outer * columns } else { result * columns * left_outer };

    scaled
}

/// Compute the softmax statistics and the probability-weighted mean of each row of `dO Vᵀ`. The backward
/// pass must subtract the mean of the same products it uses for the derivative. Taking the inner product
/// of `dO` with the stored output would use a different encoding of V and rounded probabilities, giving
/// a spurious derivative even for a query with just one visible key.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask),
    grid(tile = ROW_TILES, head = HEADS),
)]
fn statistics(
    #[input(data_type = U8, rank = 2, block = [ROWS, SIZE / 2], index = [head * ROW_TILES + tile, 0])] queries: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE / 16], index = [head * ROW_TILES + tile, 0])]
    query_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [head * ROW_TILES + tile, 0])] query_outer: &Array,
    #[input(data_type = U8, rank = 2)] keys: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] key_scales: &Array,
    #[input(data_type = F32, rank = 2)] key_outer: &Array,
    #[input(data_type = U8, rank = 2, block = [ROWS, SIZE / 2], index = [head * ROW_TILES + tile, 0])]
    cotangents: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE / 16], index = [head * ROW_TILES + tile, 0])]
    cotangent_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [head * ROW_TILES + tile, 0])]
    cotangent_outer: &Array,
    #[input(data_type = U8, rank = 2)] values: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] value_scales: &Array,
    #[input(data_type = F32, rank = 2)] value_outer: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = U32, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2, block = [1, 1], index = [tile, 0])] counts: &Array,
    #[output(data_type = F32, shape = [HEADS, TOKENS], block = [1, ROWS], index = [head, tile])] maxima: &mut Array,
    #[output(data_type = F32, shape = [HEADS, TOKENS], block = [1, ROWS], index = [head, tile])]
    normalizers: &mut Array,
    #[output(data_type = F32, shape = [HEADS, TOKENS], block = [1, ROWS], index = [head, tile])]
    projections: &mut Array,
) {
    let query = queries.load();
    let scales = query_scales.load();
    let outer = query_outer.load();
    let cotangent = cotangents.load();
    let cotangent_blocks = cotangent_scales.load();
    let cotangent_factor = cotangent_outer.load();

    let key_tiles = keys.tiles([WIDTH, SIZE / 2]).pad(0);
    let blocks = key_scales.tiles([WIDTH, SIZE / 16]).pad(0);
    let factors = key_outer.tiles([WIDTH, 1]).pad(0.0);
    let value_tiles = values.tiles([WIDTH, SIZE / 2]).pad(0);
    let value_blocks = value_scales.tiles([WIDTH, SIZE / 16]).pad(0);
    let value_factors = value_outer.tiles([WIDTH, 1]).pad(0.0);

    let slots = tiles.tiles([1, 1]).pad(0);
    let ends = subtree_ends.tiles([1, WIDTH]).pad(0);
    let count = counts.load().reshape([]);
    let query_tile = tile as u32;
    let first = ((head / MEMBERS) as u64) * scalar::<u64>(TOKENS / WIDTH);

    let mut maximum = full::<f32>([ROWS, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([ROWS, 1]);
    let mut projection = zeros::<f32>([ROWS, 1]);
    let mut slot = 0u32;

    #[bound(TOKENS / WIDTH)]
    while slot < count {
        let key_tile = slots.load([query_tile, slot]).reshape([]);
        let row = first + (key_tile as u64);
        let scores = product::<1, _>(
            query,
            scales,
            outer,
            key_tiles.load([row, 0u64]),
            blocks.load([row, 0u64]),
            factors.load([row, 0u64]),
        );
        let gradient = product::<1, _>(
            cotangent,
            cotangent_blocks,
            cotangent_factor,
            value_tiles.load([row, 0u64]),
            value_blocks.load([row, 0u64]),
            value_factors.load([row, 0u64]),
        );

        let allowed = tree_mask::<ROWS, WIDTH>(query_tile, key_tile, ends.load([0u32, key_tile]).reshape([WIDTH]));
        let masked = select(allowed, scores, -3.4028235e38);
        let next = maximum.maximum(masked.max_keep_dims([1]));
        let weights = select(allowed, (masked - next).exp(), 0.0);
        let decay = (maximum - next).exp();
        normalizer = normalizer * decay + weights.sum_keep_dims([1]);
        projection = projection * decay + (weights * gradient).sum_keep_dims([1]);
        maximum = next;
        slot += 1u32;
    }

    maxima.store(maximum.reshape([1, ROWS]));
    normalizers.store(normalizer.reshape([1, ROWS]));
    projections.store((projection / normalizer).reshape([1, ROWS]));
}

/// Multiply probabilities by V, score cotangents by K or Q, or transposed probabilities by the output
/// cotangents. In reverse order a program owns keys and visits queries. Only dQ and dK need the second
/// channel contraction to form the softmax derivative. `SHARING` is one when each program owns query
/// rows and `MEMBERS` when it owns key rows.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask, reverse_mask),
    grid(block = HEADS / SHARING * ROW_TILES, member = SHARING),
    requires = MEMBERS > 1,
)]
fn weighted_sum<const SHARING: usize, const DERIVATIVE: usize>(
    #[input(data_type = U8, rank = 2, block = [ROWS, SIZE / 2], index = [block, 0])] left: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE / 16], index = [block, 0])] left_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [block, 0])] left_outer: &Array,
    #[input(data_type = U8, rank = 2)] right: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
    #[input(data_type = F32, rank = 2)] right_outer: &Array,
    #[input(data_type = U8, rank = 2, block = [ROWS, SIZE / 2], index = [block, 0])] other: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE / 16], index = [block, 0])] other_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [block, 0])] other_outer: &Array,
    #[input(data_type = U8, rank = 2)] partner: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] partner_scales: &Array,
    #[input(data_type = F32, rank = 2)] partner_outer: &Array,
    #[input(data_type = U8, rank = 2)] source: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] source_scales: &Array,
    #[input(data_type = F32, rank = 2)] source_outer: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = U32, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2)] counts: &Array,
    #[output(
        data_type = BF16, shape = [HEADS / SHARING * TOKENS, SHARING * SIZE], block = [ROWS, SIZE],
        index = [block, member],
    )]
    output: &mut Array,
) {
    let matrix = left.load();
    let scales = left_scales.load();
    let outer = left_outer.load();

    #[specialize]
    let second = if DERIVATIVE == 1 { other.load() } else { matrix };

    #[specialize]
    let second_scales = if DERIVATIVE == 1 { other_scales.load() } else { scales };

    #[specialize]
    let second_outer = if DERIVATIVE == 1 { other_outer.load() } else { outer };

    let rows = right.tiles([WIDTH, SIZE / 2]).pad(0);
    let blocks = right_scales.tiles([WIDTH, SIZE / 16]).pad(0);
    let factors = right_outer.tiles([WIDTH, 1]).pad(0.0);
    let partners = partner.tiles([WIDTH, SIZE / 2]).pad(0);
    let partner_blocks = partner_scales.tiles([WIDTH, SIZE / 16]).pad(0);
    let partner_factors = partner_outer.tiles([WIDTH, 1]).pad(0.0);
    let sources = source.tiles([SIZE, WIDTH / 2]).pad(0);
    let source_blocks = source_scales.tiles([SIZE, WIDTH / 16]).pad(0);
    let source_factors = source_outer.tiles([SIZE, 1]).pad(0.0);

    // The two grid coordinates map directly to disjoint output tiles. Recover the head and subtree
    // positions inside the program so verification never has to enumerate a long prompt's entire grid.
    let group = block / ROW_TILES;
    let output_tile = (block % ROW_TILES) as u32;
    let head = group * SHARING + member;
    let query_head = head as u32;
    let first = ((head / (MEMBERS / SHARING)) as u64) * scalar::<u64>(TOKENS / WIDTH);
    let slots = tiles.tiles([1, 1]).pad(0);
    let limits = counts.tiles([1, 1]).pad(0);
    let count = limits.load([output_tile, 0u32]).reshape([]);

    let mut sum = zeros::<f32>([ROWS, SIZE]);
    let mut slot = 0u32;

    #[bound(TOKENS / WIDTH)]
    while slot < count {
        let visit = slots.load([output_tile, slot]).reshape([]);
        let row = first + (visit as u64);
        let scores = product::<SHARING, _>(
            matrix,
            scales,
            outer,
            rows.load([row, 0u64]),
            blocks.load([row, 0u64]),
            factors.load([row, 0u64]),
        );

        #[specialize]
        let allowed = if SHARING == 1 {
            let view = subtree_ends.tiles([1, WIDTH]).pad(0);
            let ends = view.load([0u32, visit]);
            tree_mask::<ROWS, WIDTH>(output_tile, visit, ends.reshape([WIDTH]))
        } else {
            let view = subtree_ends.tiles([1, ROWS]).pad(0);
            let ends = view.load([0u32, output_tile]);
            reverse_mask::<WIDTH, ROWS>(visit, output_tile, ends.reshape([ROWS]))
        };

        #[specialize]
        let maximum = if SHARING == 1 {
            let view = maxima.tiles([1, ROWS]).pad(0.0);
            view.load([query_head, output_tile]).reshape([ROWS, 1])
        } else {
            let view = maxima.tiles([1, WIDTH]).pad(0.0);
            view.load([query_head, visit])
        };

        #[specialize]
        let normalizer = if SHARING == 1 {
            let view = normalizers.tiles([1, ROWS]).pad(1.0);
            view.load([query_head, output_tile]).reshape([ROWS, 1])
        } else {
            let view = normalizers.tiles([1, WIDTH]).pad(1.0);
            view.load([query_head, visit])
        };

        let weights = select(allowed, (scores - maximum).exp() / normalizer, 0.0);

        #[specialize]
        let coefficients = if DERIVATIVE == 1 {
            let gradient = product::<SHARING, _>(
                second,
                second_scales,
                second_outer,
                partners.load([row, 0u64]),
                partner_blocks.load([row, 0u64]),
                partner_factors.load([row, 0u64]),
            );

            #[specialize]
            let projection = if SHARING == 1 {
                let view = projections.tiles([1, ROWS]).pad(0.0);
                view.load([query_head, output_tile]).reshape([ROWS, 1])
            } else {
                let view = projections.tiles([1, WIDTH]).pad(0.0);
                view.load([query_head, visit])
            };

            weights * (gradient - projection)
        } else {
            weights
        };

        let (packed, block_scales, factor) =
            nvfp4_quantize(coefficients, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
        sum += product::<1, _>(
            packed,
            block_scales,
            factor,
            sources.load([row, 0u64]),
            source_blocks.load([row, 0u64]),
            source_factors.load([row, 0u64]),
        );

        slot += 1u32;
    }

    output.store(sum as bf16);
}

/// Packed elements, block scales and outer factors for one contraction axis.
type Packed = [ArrayCompilationTracer; 3];

/// Pack channel rows once for the score products, and one row per channel of each 64-token tile for the updates.
fn orientations(input: &ArrayCompilationTracer, heads: usize) -> Result<(Packed, Packed), ProgramError> {
    fn encode<const K: usize>(input: ArrayCompilationTracer) -> Result<Packed, ProgramError> {
        let definition = pack::definition::<K>(&input.r#type()).map_err(ProgramError::custom)?;
        let context = input.value().context();
        let packed = context.call_projected_kernel(&definition, std::slice::from_ref(&input))?;
        Ok(packed.try_into().unwrap())
    }

    let rows = input.transpose([1, 0, 2])?.reshape([heads * TOKENS, SIZE])?;
    let columns = input
        .reshape([TOKENS / WIDTH, WIDTH, heads, SIZE])?
        .transpose([2, 0, 3, 1])?
        .reshape([heads * (TOKENS / WIDTH) * SIZE, WIDTH])?;
    Ok((encode::<SIZE>(rows)?, encode::<WIDTH>(columns)?))
}

/// Builds the input types of a packed matrix in the same order as the outputs of `pack`.
fn packed_types(rows: usize, width: usize) -> [ArrayType; 3] {
    [
        ArrayType::new_static(DataType::U8, [rows, width / 2]),
        ArrayType::new_static(DataType::F8E4M3FN, [rows, width / 16]),
        ArrayType::new_static(DataType::F32, [rows, 1]),
    ]
}

/// The output cotangents have the query layout and the values have the key layout.
fn statistics_definition() -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE);
    statistics::definition(
        &query,
        &query_scales,
        &query_outer,
        &key,
        &key_scales,
        &key_outer,
        &query,
        &query_scales,
        &query_outer,
        &key,
        &key_scales,
        &key_outer,
        &ArrayType::new_static(DataType::U32, [1, TOKENS]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / WIDTH]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Each program computes every channel of its output rows from the same quantized coefficients.
fn weighted_sum_definition<const SHARING: usize>(
    derivative: bool,
) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition =
        if derivative { weighted_sum::definition::<SHARING, 1> } else { weighted_sum::definition::<SHARING, 0> };

    let left_rows = HEADS / SHARING * TOKENS;
    let right_rows = GROUPS * SHARING * TOKENS;
    let [left, left_scales, left_outer] = packed_types(left_rows, SIZE);
    let [right, right_scales, right_outer] = packed_types(right_rows, SIZE);
    let [source, source_scales, source_outer] = packed_types(right_rows / WIDTH * SIZE, WIDTH);
    let statistic = ArrayType::new_static(DataType::F32, [HEADS, TOKENS]);
    definition(
        &left,
        &left_scales,
        &left_outer,
        &right,
        &right_scales,
        &right_outer,
        &left,
        &left_scales,
        &left_outer,
        &right,
        &right_scales,
        &right_outer,
        &source,
        &source_scales,
        &source_outer,
        &statistic,
        &statistic,
        &statistic,
        &ArrayType::new_static(DataType::U32, [1, TOKENS]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / WIDTH]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Stage one traversal. The signature is fixed, so reuse existing arguments for inputs that specialization
/// removes from the loop. These aliases require no extra packing or reads.
fn apply<const SHARING: usize>(
    left: &Packed,
    right: &Packed,
    source: &Packed,
    derivative: Option<(&Packed, &Packed)>,
    statistics: &[ArrayCompilationTracer],
    ends: &ArrayCompilationTracer,
    visits: &[ArrayCompilationTracer],
) -> Result<ArrayCompilationTracer, ProgramError> {
    let definition = weighted_sum_definition::<SHARING>(derivative.is_some()).map_err(ProgramError::custom)?;
    let (other, partner) = derivative.unwrap_or((left, right));
    let mut arguments = [left, right, other, partner, source].into_iter().flatten().cloned().collect::<Vec<_>>();
    arguments.extend_from_slice(statistics);
    arguments.push(ends.clone());
    arguments.extend_from_slice(visits);

    let output = ends.value().context().call_projected_kernel(&definition, &arguments)?.remove(0);
    output
        .reshape([HEADS / SHARING, TOKENS, SHARING, SIZE])?
        .transpose([1, 0, 2, 3])?
        .reshape([TOKENS, HEADS, SIZE])
}

/// Reuse the input encodings and row statistics across the four weighted sums.
pub(super) fn attention(inputs: &[ArrayCompilationTracer]) -> Result<[ArrayCompilationTracer; 4], ProgramError> {
    let (query, query_columns) = orientations(&inputs[0], HEADS)?;
    let (key, key_columns) = orientations(&inputs[1], GROUPS)?;
    let (value, value_columns) = orientations(&inputs[2], GROUPS)?;
    let (cotangent, cotangent_columns) = orientations(&inputs[3], HEADS)?;
    let ends = inputs[4].reshape([1, TOKENS])?;
    let forward = &inputs[5..7];
    let reverse = &inputs[7..9];

    let definition = statistics_definition().map_err(ProgramError::custom)?;
    let arguments = [&query[..], &key[..], &cotangent[..], &value[..], std::slice::from_ref(&ends), forward].concat();
    let statistics = ends.value().context().call_projected_kernel(&definition, &arguments)?;
    let output = apply::<1>(&query, &key, &value_columns, None, &statistics, &ends, forward)?;

    let query_gradient =
        apply::<1>(&query, &key, &key_columns, Some((&cotangent, &value)), &statistics, &ends, forward)?;
    let key_gradient =
        apply::<MEMBERS>(&key, &query, &query_columns, Some((&value, &cotangent)), &statistics, &ends, reverse)?;
    let value_gradient = apply::<MEMBERS>(&key, &query, &cotangent_columns, None, &statistics, &ends, reverse)?;

    Ok([output, query_gradient, sum_heads::<SIZE, _>(&key_gradient)?, sum_heads::<SIZE, _>(&value_gradient)?])
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::num::NonZeroUsize;

    use ryft::kernels::{KernelCompiler, KernelSchedule};
    use ryft::mosaic::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    #[test]
    fn test_attention() -> Result<(), Box<dyn Error>> {
        let target = Target::new(10, 0)?.with_threads_per_block(192)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Long prompts exceed the enumeration limit. Require a static proof of tile coverage for each
        // traversal and check that its live tiles fit in one B200 block.
        for definition in [
            statistics_definition()?,
            weighted_sum_definition::<1>(false)?,
            weighted_sum_definition::<1>(true)?,
            weighted_sum_definition::<MEMBERS>(true)?,
            weighted_sum_definition::<MEMBERS>(false)?,
        ] {
            let kernel = definition.verify_with_limit(0)?;
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
            assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());
            assert!(compiled.shared_memory_bytes() <= target.maximum_shared_memory_bytes());
        }
        Ok(())
    }
}
