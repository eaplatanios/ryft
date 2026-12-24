//! Block-scaled attention for a B200. The first product in each visit contracts over channels. The last contracts over
//! tokens, so it needs independent blocks and scales along that axis. Only the visited tile of probabilities or score
//! cotangents is ever materialized. `SCORE_PACKING` and `VALUE_PACKING` count elements per byte for the score product
//! and all other products, respectively. NVFP4 stores two elements per byte and MXFP8 stores one.

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelError};
use ryft::mosaic::kernels::gpu::{GpuOperation, mxfp8_quantize, nvfp4_quantize, tmem_scaled_matmul};
use ryft::xla::ArrayCompilationTracer;
use ryft::{
    ArrayElement, ArrayType, DataType, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ProgramError, Reshape, Transpose,
    Typed, f8e4m3fn, f8e8m0fnu, kernel,
};

use super::kernels::{ROWS, reverse_mask, tree_mask};
use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, sum_heads};

/// Number of channels in a head.
pub(super) const SIZE: usize = 256;

/// Number of output tiles per head. Keeping the stride constant lets Mosaic prove that each input window
/// is complete, so an invariant matrix operand can borrow its original storage.
const ROW_TILES: usize = TOKENS / ROWS;

/// Each row has one F32 outer factor and one E4M3 scale per block of 16 elements.
#[kernel(
    extension = GpuOperation,
    grid(tile = input.shape()[0] / 4),
    requires = input.shape()[0] % 4 == 0,
)]
fn pack_nvfp4(
    #[input(data_type = BF16, rank = 2, block = [4, input.shape()[1]], index = [tile, 0])] input: &Array,
    #[output(
        data_type = U8, shape = [input.shape()[0], input.shape()[1] / 2],
        block = [4, input.shape()[1] / 2], index = [tile, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E4M3FN, shape = [input.shape()[0], input.shape()[1] / 16],
        block = [4, input.shape()[1] / 16], index = [tile, 0],
    )]
    scales: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0], 1], block = [4, 1], index = [tile, 0])] outer: &mut Array,
) {
    let (packed, blocks, factors) =
        nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(factors);
}

/// Each warp encodes one block of 32 elements with a shared exponent.
#[kernel(
    extension = GpuOperation,
    grid(tile = input.shape()[0] / 4),
    requires = input.shape()[0] % 4 == 0,
)]
fn pack_mxfp8(
    #[input(data_type = BF16, rank = 2, block = [4, input.shape()[1]], index = [tile, 0])] input: &Array,
    #[output(
        data_type = F8E4M3FN, shape = [input.shape()[0], input.shape()[1]],
        block = [4, input.shape()[1]], index = [tile, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E8M0FNU, shape = [input.shape()[0], input.shape()[1] / 32],
        block = [4, input.shape()[1] / 32], index = [tile, 0],
    )]
    scales: &mut Array,
) {
    let (packed, blocks) = mxfp8_quantize(input.load());
    elements.store(packed);
    scales.store(blocks);
}

/// NVFP4 applies the block scales during accumulation. Keep the query-side factor first even when recomputing
/// transposed scores so that reversing a product preserves both F32 rounding steps.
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

/// Compute the softmax statistics and the probability-weighted mean of each row of `dO Vᵀ`. The backward pass must
/// subtract the mean of the same products it uses for the derivative. Taking the inner product of `dO` with the stored
/// output would use a different encoding of V and rounded probabilities, giving a spurious derivative even for a query
/// with just one visible key.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask),
    grid(tile = ROW_TILES, head = HEADS),
)]
fn statistics<
    Score: ArrayElement,
    ScoreScale: ArrayElement,
    ScoreOuter: ArrayElement,
    Value: ArrayElement,
    ValueScale: ArrayElement,
    ValueOuter: ArrayElement,
    const SCORE_PACKING: usize,
    const VALUE_PACKING: usize,
    const WIDTH: usize,
>(
    #[input(data_type = Score, rank = 2, block = [ROWS, queries.shape()[1]], index = [head * ROW_TILES + tile, 0])]
    queries: &Array,
    #[input(
        data_type = ScoreScale, rank = 2,
        block = [ROWS, query_scales.shape()[1]], index = [head * ROW_TILES + tile, 0],
    )]
    query_scales: &Array,
    #[input(data_type = ScoreOuter, rank = 2, block = [ROWS, 1], index = [head * ROW_TILES + tile, 0])]
    query_outer: &Array,
    #[input(data_type = Score, rank = 2)] keys: &Array,
    #[input(data_type = ScoreScale, rank = 2)] key_scales: &Array,
    #[input(data_type = ScoreOuter, rank = 2)] key_outer: &Array,
    #[input(data_type = Value, rank = 2, block = [ROWS, cotangents.shape()[1]], index = [head * ROW_TILES + tile, 0])]
    cotangents: &Array,
    #[input(
        data_type = ValueScale, rank = 2,
        block = [ROWS, cotangent_scales.shape()[1]], index = [head * ROW_TILES + tile, 0],
    )]
    cotangent_scales: &Array,
    #[input(data_type = ValueOuter, rank = 2, block = [ROWS, 1], index = [head * ROW_TILES + tile, 0])]
    cotangent_outer: &Array,
    #[input(data_type = Value, rank = 2)] values: &Array,
    #[input(data_type = ValueScale, rank = 2)] value_scales: &Array,
    #[input(data_type = ValueOuter, rank = 2)] value_outer: &Array,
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

    #[specialize]
    let outer = if SCORE_PACKING == 2 { query_outer.load() } else { scales };

    let cotangent = cotangents.load();
    let cotangent_blocks = cotangent_scales.load();

    #[specialize]
    let cotangent_factor = if VALUE_PACKING == 2 { cotangent_outer.load() } else { cotangent_blocks };

    let key_tiles = keys.tiles([WIDTH, keys.shape()[1]]).pad(0);
    let blocks = key_scales.tiles([WIDTH, key_scales.shape()[1]]).pad(1);
    let factors = key_outer.tiles([WIDTH, 1]).pad(1.0);
    let value_tiles = values.tiles([WIDTH, values.shape()[1]]).pad(0);
    let value_blocks = value_scales.tiles([WIDTH, value_scales.shape()[1]]).pad(1);
    let value_factors = value_outer.tiles([WIDTH, 1]).pad(1.0);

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

        #[specialize]
        let scores = if SCORE_PACKING == 2 {
            product::<1, _>(
                query,
                scales,
                outer,
                key_tiles.load([row, 0u64]),
                blocks.load([row, 0u64]),
                factors.load([row, 0u64]),
            )
        } else {
            tmem_scaled_matmul(query, key_tiles.load([row, 0u64]).transpose([1, 0]), scales, blocks.load([row, 0u64]))
        };

        #[specialize]
        let gradient = if VALUE_PACKING == 2 {
            product::<1, _>(
                cotangent,
                cotangent_blocks,
                cotangent_factor,
                value_tiles.load([row, 0u64]),
                value_blocks.load([row, 0u64]),
                value_factors.load([row, 0u64]),
            )
        } else {
            tmem_scaled_matmul(
                cotangent,
                value_tiles.load([row, 0u64]).transpose([1, 0]),
                cotangent_blocks,
                value_blocks.load([row, 0u64]),
            )
        };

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

/// Multiply probabilities by V, score cotangents by K or Q, or transposed probabilities by the output cotangents. In
/// reverse order a program owns keys and visits queries. Only dQ and dK need the second channel contraction to form the
/// softmax derivative. `SHARING` is one when each program owns query rows and `MEMBERS` when it owns key rows.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask, reverse_mask),
    grid(block = HEADS / SHARING * ROW_TILES, member = SHARING),
    requires = MEMBERS > 1,
)]
fn weighted_sum<
    const SHARING: usize,
    const DERIVATIVE: usize,
    Score: ArrayElement,
    ScoreScale: ArrayElement,
    ScoreOuter: ArrayElement,
    Value: ArrayElement,
    ValueScale: ArrayElement,
    ValueOuter: ArrayElement,
    const SCORE_PACKING: usize,
    const VALUE_PACKING: usize,
    const WIDTH: usize,
>(
    #[input(data_type = Score, rank = 2, block = [ROWS, left.shape()[1]], index = [block, 0])] left: &Array,
    #[input(data_type = ScoreScale, rank = 2, block = [ROWS, left_scales.shape()[1]], index = [block, 0])]
    left_scales: &Array,
    #[input(data_type = ScoreOuter, rank = 2, block = [ROWS, 1], index = [block, 0])] left_outer: &Array,
    #[input(data_type = Score, rank = 2)] right: &Array,
    #[input(data_type = ScoreScale, rank = 2)] right_scales: &Array,
    #[input(data_type = ScoreOuter, rank = 2)] right_outer: &Array,
    #[input(data_type = Value, rank = 2, block = [ROWS, other.shape()[1]], index = [block, 0])] other: &Array,
    #[input(data_type = ValueScale, rank = 2, block = [ROWS, other_scales.shape()[1]], index = [block, 0])]
    other_scales: &Array,
    #[input(data_type = ValueOuter, rank = 2, block = [ROWS, 1], index = [block, 0])] other_outer: &Array,
    #[input(data_type = Value, rank = 2)] partner: &Array,
    #[input(data_type = ValueScale, rank = 2)] partner_scales: &Array,
    #[input(data_type = ValueOuter, rank = 2)] partner_outer: &Array,
    #[input(data_type = Value, rank = 2)] source: &Array,
    #[input(data_type = ValueScale, rank = 2)] source_scales: &Array,
    #[input(data_type = ValueOuter, rank = 2)] source_outer: &Array,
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

    #[specialize]
    let outer = if SCORE_PACKING == 2 { left_outer.load() } else { scales };

    #[specialize]
    let second = if DERIVATIVE == 1 { other.load() } else { matrix };

    #[specialize]
    let second_scales = if DERIVATIVE == 1 { other_scales.load() } else { scales };

    #[specialize]
    let second_outer = if DERIVATIVE == 1 && VALUE_PACKING == 2 { other_outer.load() } else { outer };

    let rows = right.tiles([WIDTH, right.shape()[1]]).pad(0);
    let blocks = right_scales.tiles([WIDTH, right_scales.shape()[1]]).pad(1);
    let factors = right_outer.tiles([WIDTH, 1]).pad(1.0);
    let partners = partner.tiles([WIDTH, partner.shape()[1]]).pad(0);
    let partner_blocks = partner_scales.tiles([WIDTH, partner_scales.shape()[1]]).pad(1);
    let partner_factors = partner_outer.tiles([WIDTH, 1]).pad(1.0);
    let sources = source.tiles([SIZE, source.shape()[1]]).pad(0);
    let source_blocks = source_scales.tiles([SIZE, source_scales.shape()[1]]).pad(1);
    let source_factors = source_outer.tiles([SIZE, 1]).pad(1.0);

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

        #[specialize]
        let scores = if SCORE_PACKING == 2 {
            product::<SHARING, _>(
                matrix,
                scales,
                outer,
                rows.load([row, 0u64]),
                blocks.load([row, 0u64]),
                factors.load([row, 0u64]),
            )
        } else {
            tmem_scaled_matmul(matrix, rows.load([row, 0u64]).transpose([1, 0]), scales, blocks.load([row, 0u64]))
        };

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
            #[specialize]
            let gradient = if VALUE_PACKING == 2 {
                product::<SHARING, _>(
                    second,
                    second_scales,
                    second_outer,
                    partners.load([row, 0u64]),
                    partner_blocks.load([row, 0u64]),
                    partner_factors.load([row, 0u64]),
                )
            } else {
                tmem_scaled_matmul(
                    second,
                    partners.load([row, 0u64]).transpose([1, 0]),
                    second_scales,
                    partner_blocks.load([row, 0u64]),
                )
            };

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

        #[specialize]
        if VALUE_PACKING == 2 {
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
        } else {
            let (packed, block_scales) = mxfp8_quantize(coefficients);
            sum += tmem_scaled_matmul(
                packed,
                sources.load([row, 0u64]).transpose([1, 0]),
                block_scales,
                source_blocks.load([row, 0u64]),
            );
        }

        slot += 1u32;
    }

    output.store(sum as bf16);
}

/// The kernels use three inputs per matrix. MXFP8 has no outer factor, so reuse its scales for that unused input.
/// Specialization removes all reads of it.
type Packed = [ArrayCompilationTracer; 3];

fn encode(input: ArrayCompilationTracer, nvfp4: bool) -> Result<Packed, ProgramError> {
    let definition = if nvfp4 { pack_nvfp4::definition } else { pack_mxfp8::definition };
    let definition = definition(&input.r#type()).map_err(ProgramError::custom)?;
    let context = input.value().context();
    let mut packed = context.call_projected_kernel(&definition, std::slice::from_ref(&input))?;
    if !nvfp4 {
        packed.push(packed[1].clone());
    }
    Ok(packed.try_into().unwrap())
}

/// Pack channel rows once for the projections, and one row per channel of each token tile for the updates.
fn orientations(
    input: &ArrayCompilationTracer,
    heads: usize,
    nvfp4_rows: bool,
    precision: Precision,
) -> Result<(Packed, Packed), ProgramError> {
    let width = precision.width();
    let rows = input.transpose([1, 0, 2])?.reshape([heads * TOKENS, SIZE])?;
    let columns = input
        .reshape([TOKENS / width, width, heads, SIZE])?
        .transpose([2, 0, 3, 1])?
        .reshape([heads * (TOKENS / width) * SIZE, width])?;
    Ok((encode(rows, nvfp4_rows)?, encode(columns, precision == Precision::Nvfp4)?))
}

/// Builds the input types of a matrix in the same order as the outputs of `encode`.
fn packed_types(rows: usize, width: usize, nvfp4: bool) -> [ArrayType; 3] {
    if nvfp4 {
        [
            ArrayType::new_static(DataType::U8, [rows, width / 2]),
            ArrayType::new_static(DataType::F8E4M3FN, [rows, width / 16]),
            ArrayType::new_static(DataType::F32, [rows, 1]),
        ]
    } else {
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [rows, width / 32]);
        [ArrayType::new_static(DataType::F8E4M3FN, [rows, width]), scales.clone(), scales]
    }
}

/// The output cotangents have the query layout and the values have the key layout.
fn statistics_definition(precision: Precision) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match precision {
        Precision::Mxfp8 => {
            statistics::definition::<f8e4m3fn, f8e8m0fnu, f8e8m0fnu, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 1, 1, 32>
        }
        Precision::Nvfp4Fp8 => statistics::definition::<u8, f8e4m3fn, f32, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 2, 1, 32>,
        Precision::Nvfp4 => statistics::definition::<u8, f8e4m3fn, f32, u8, f8e4m3fn, f32, 2, 2, 64>,
        Precision::Bf16 | Precision::Reconstructed => unreachable!(),
    };

    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [cotangent, cotangent_scales, cotangent_outer] =
        packed_types(HEADS * TOKENS, SIZE, precision == Precision::Nvfp4);
    let [value, value_scales, value_outer] = packed_types(GROUPS * TOKENS, SIZE, precision == Precision::Nvfp4);
    definition(
        &query,
        &query_scales,
        &query_outer,
        &key,
        &key_scales,
        &key_outer,
        &cotangent,
        &cotangent_scales,
        &cotangent_outer,
        &value,
        &value_scales,
        &value_outer,
        &ArrayType::new_static(DataType::U32, [1, TOKENS]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / precision.width()]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Each program computes every channel of its output rows from the same quantized coefficients.
fn weighted_sum_definition<const SHARING: usize, const DERIVATIVE: usize>(
    precision: Precision,
) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match precision {
        Precision::Mxfp8 => {
            weighted_sum::definition::<
                SHARING,
                DERIVATIVE,
                f8e4m3fn,
                f8e8m0fnu,
                f8e8m0fnu,
                f8e4m3fn,
                f8e8m0fnu,
                f8e8m0fnu,
                1,
                1,
                32,
            >
        }
        Precision::Nvfp4Fp8 => {
            weighted_sum::definition::<SHARING, DERIVATIVE, u8, f8e4m3fn, f32, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 2, 1, 32>
        }
        Precision::Nvfp4 => {
            weighted_sum::definition::<SHARING, DERIVATIVE, u8, f8e4m3fn, f32, u8, f8e4m3fn, f32, 2, 2, 64>
        }
        Precision::Bf16 | Precision::Reconstructed => unreachable!(),
    };

    let width = precision.width();
    let left_rows = HEADS / SHARING * TOKENS;
    let right_rows = GROUPS * SHARING * TOKENS;
    let [left, left_scales, left_outer] = packed_types(left_rows, SIZE, precision != Precision::Mxfp8);
    let [right, right_scales, right_outer] = packed_types(right_rows, SIZE, precision != Precision::Mxfp8);
    let source = packed_types(right_rows / width * SIZE, width, precision == Precision::Nvfp4);
    let [other, other_scales, other_outer] =
        if DERIVATIVE == 1 { packed_types(left_rows, SIZE, precision == Precision::Nvfp4) } else { source.clone() };
    let [partner, partner_scales, partner_outer] =
        if DERIVATIVE == 1 { packed_types(right_rows, SIZE, precision == Precision::Nvfp4) } else { source.clone() };
    let [source, source_scales, source_outer] = source;
    let statistic = ArrayType::new_static(DataType::F32, [HEADS, TOKENS]);
    definition(
        &left,
        &left_scales,
        &left_outer,
        &right,
        &right_scales,
        &right_outer,
        &other,
        &other_scales,
        &other_outer,
        &partner,
        &partner_scales,
        &partner_outer,
        &source,
        &source_scales,
        &source_outer,
        &statistic,
        &statistic,
        &statistic,
        &ArrayType::new_static(DataType::U32, [1, TOKENS]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / width]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Stage one traversal. The signature is fixed, so reuse existing arguments for inputs that specialization removes from
/// the loop. These aliases require no extra packing or reads.
fn apply<const SHARING: usize>(
    precision: Precision,
    left: &Packed,
    right: &Packed,
    source: &Packed,
    derivative: Option<(&Packed, &Packed)>,
    statistics: &[ArrayCompilationTracer],
    ends: &ArrayCompilationTracer,
    visits: &[ArrayCompilationTracer],
) -> Result<ArrayCompilationTracer, ProgramError> {
    let definition = if derivative.is_some() {
        weighted_sum_definition::<SHARING, 1>
    } else {
        weighted_sum_definition::<SHARING, 0>
    };
    let definition = definition(precision).map_err(ProgramError::custom)?;

    let (other, partner) = derivative.unwrap_or((source, source));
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
pub(super) fn attention(
    inputs: &[ArrayCompilationTracer],
    precision: Precision,
) -> Result<[ArrayCompilationTracer; 4], ProgramError> {
    let (query, query_columns) = orientations(&inputs[0], HEADS, precision != Precision::Mxfp8, precision)?;
    let (key, key_columns) = orientations(&inputs[1], GROUPS, precision != Precision::Mxfp8, precision)?;
    let (value, value_columns) = orientations(&inputs[2], GROUPS, precision == Precision::Nvfp4, precision)?;
    let (cotangent, cotangent_columns) = orientations(&inputs[3], HEADS, precision == Precision::Nvfp4, precision)?;

    let ends = inputs[4].reshape([1, TOKENS])?;
    let forward = &inputs[5..7];
    let reverse = &inputs[7..9];

    let definition = statistics_definition(precision).map_err(ProgramError::custom)?;
    let arguments = [&query[..], &key[..], &cotangent[..], &value[..], std::slice::from_ref(&ends), forward].concat();
    let statistics = ends.value().context().call_projected_kernel(&definition, &arguments)?;

    let output = apply::<1>(precision, &query, &key, &value_columns, None, &statistics, &ends, forward)?;
    let query_gradient =
        apply::<1>(precision, &query, &key, &key_columns, Some((&cotangent, &value)), &statistics, &ends, forward)?;
    let key_gradient = apply::<MEMBERS>(
        precision,
        &key,
        &query,
        &query_columns,
        Some((&value, &cotangent)),
        &statistics,
        &ends,
        reverse,
    )?;
    let value_gradient =
        apply::<MEMBERS>(precision, &key, &query, &cotangent_columns, None, &statistics, &ends, reverse)?;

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

        // Match the packer outputs to the parameters used by both traversals. MXFP8 has no outer factor.
        for (width, nvfp4) in [(32, false), (SIZE, false), (64, true), (SIZE, true)] {
            let input = ArrayType::new_static(DataType::BF16, [ROWS, width]);
            let definition = if nvfp4 { pack_nvfp4::definition } else { pack_mxfp8::definition };
            let definition = definition(&input)?;
            let compiled = definition.verify_with_limit(0)?.compile(&Compiler, &target, &options, &schedule)?;
            let count = if nvfp4 { 3 } else { 2 };
            assert_eq!(&compiled.buffer_types()[1..], &packed_types(ROWS, width, nvfp4)[..count]);
        }

        // Long prompts exceed the enumeration limit. Require a static proof of tile coverage for each
        // traversal and check that its live tiles fit in one B200 block.
        for precision in [Precision::Mxfp8, Precision::Nvfp4Fp8, Precision::Nvfp4] {
            for definition in [
                statistics_definition(precision)?,
                weighted_sum_definition::<1, 0>(precision)?,
                weighted_sum_definition::<1, 1>(precision)?,
                weighted_sum_definition::<MEMBERS, 1>(precision)?,
                weighted_sum_definition::<MEMBERS, 0>(precision)?,
            ] {
                let kernel = definition.verify_with_limit(0)?;
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
                assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());
                assert!(compiled.shared_memory_bytes() <= target.maximum_shared_memory_bytes());
            }
        }

        Ok(())
    }
}
