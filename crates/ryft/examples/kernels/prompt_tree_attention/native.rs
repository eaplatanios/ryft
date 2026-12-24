//! Block-scaled attention for a B200. The first product in each visit contracts over channels. The last contracts over
//! tokens, so it needs independent blocks and scales along that axis. Only the visited tile of probabilities or score
//! cotangents is ever materialized. `SCORE_PACKING` and `VALUE_PACKING` count elements per byte for the score product
//! and all other products, respectively. NVFP4 stores two elements per byte and MXFP8 stores one.

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelError};
use ryft::mosaic::kernels::gpu::{GpuOperation, mxfp8_quantize, nvfp4_quantize, tmem_scaled_matmul};
use ryft::xla::ArrayCompilationTracer;
use ryft::{
    Add, ArrayElement, ArrayType, ConvertElementType, DataType, Mul, Nvfp4GlobalScaling, Nvfp4ScaleSelection,
    ProgramError, Reduce, ReductionKind, Reshape, Transpose, Typed, f8e4m3fn, f8e8m0fnu, kernel,
};

use super::kernels::{ROWS, reverse_mask, tree_mask};
use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, sum_heads};

/// Number of channels in a head.
pub(super) const SIZE: usize = 256;

/// Number of output tiles per head. Keeping the stride constant lets Mosaic prove that each input window
/// is complete, so an invariant matrix operand can borrow its original storage.
const ROW_TILES: usize = TOKENS / ROWS;

/// Each cell of a staged MXFP8 input contains eight rows of sixteen consecutive bytes.
const CELL_ROWS: usize = 8;

/// Read one head in token order and write consecutive rows for the tensor cores. A channel contraction uses each
/// token's channels as a row. A token contraction uses one row per channel, transposed within the current tile.
#[kernel(
    extension = GpuOperation,
    grid(tile = TILES, head = input.shape()[1] / SIZE, chunk = CHUNKS),
)]
fn pack_nvfp4<const TILES: usize, const HEIGHT: usize, const WIDTH: usize, const CHUNKS: usize>(
    #[input(data_type = BF16, rank = 2, block = [TOKENS / TILES, SIZE / CHUNKS], index = [tile, head * CHUNKS + chunk])]
    input: &Array,
    #[output(
        data_type = U8, shape = [input.shape()[1] / SIZE * TILES * CHUNKS * HEIGHT, WIDTH / 2],
        block = [HEIGHT, WIDTH / 2], index = [(head * TILES + tile) * CHUNKS + chunk, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E4M3FN, shape = [input.shape()[1] / SIZE * TILES * CHUNKS * HEIGHT, WIDTH / 16],
        block = [HEIGHT, WIDTH / 16], index = [(head * TILES + tile) * CHUNKS + chunk, 0],
    )]
    scales: &mut Array,
    #[output(
        data_type = F32, shape = [input.shape()[1] / SIZE * TILES * CHUNKS * HEIGHT, 1],
        block = [HEIGHT, 1], index = [(head * TILES + tile) * CHUNKS + chunk, 0],
    )]
    outer: &mut Array,
) {
    let tile_rows = input.load();

    #[specialize]
    let rows = if WIDTH == SIZE { tile_rows } else { tile_rows.transpose([1, 0]) };

    let (packed, blocks, factors) =
        nvfp4_quantize(rows, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(factors);
}

/// Each warp encodes one block of 32 elements with a shared exponent.
#[kernel(
    extension = GpuOperation,
    grid(tile = TILES, head = input.shape()[1] / SIZE, chunk = CHUNKS),
)]
fn pack_mxfp8<const TILES: usize, const HEIGHT: usize, const WIDTH: usize, const CHUNKS: usize>(
    #[input(data_type = BF16, rank = 2, block = [TOKENS / TILES, SIZE / CHUNKS], index = [tile, head * CHUNKS + chunk])]
    input: &Array,
    #[output(
        data_type = F8E4M3FN, shape = [input.shape()[1] / SIZE * TILES * CHUNKS * HEIGHT, WIDTH],
        block = [HEIGHT, WIDTH], index = [(head * TILES + tile) * CHUNKS + chunk, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E8M0FNU, shape = [input.shape()[1] / SIZE * TILES * CHUNKS * HEIGHT, WIDTH / 32],
        block = [HEIGHT, WIDTH / 32], index = [(head * TILES + tile) * CHUNKS + chunk, 0],
    )]
    scales: &mut Array,
) {
    let tile_rows = input.load();

    #[specialize]
    let rows = if WIDTH == SIZE { tile_rows } else { tile_rows.transpose([1, 0]) };

    let (packed, blocks) = mxfp8_quantize(rows);

    // Each 16-channel chunk holds two complete groups of eight rows. The scales stay in logical row order.
    #[specialize]
    let data = if WIDTH == SIZE {
        packed
    } else {
        packed
            .reshape([HEIGHT / CELL_ROWS, CELL_ROWS, WIDTH / 16, 16])
            .transpose([0, 2, 1, 3])
            .reshape([HEIGHT, WIDTH])
    };

    elements.store(data);
    scales.store(blocks);
}

/// Restore an MXFP8 matrix from eight-row cells. The tensor core descriptor can read the cells directly.
#[kernel(inline, extension = GpuOperation)]
fn matrix_tile<const HEIGHT: usize, const WIDTH: usize>(input: &Array) -> Array {
    let cells = input.reshape([HEIGHT / CELL_ROWS, WIDTH / 16, CELL_ROWS, 16]);
    cells.transpose([0, 2, 1, 3]).reshape([HEIGHT, WIDTH]).transpose([1, 0])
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

/// Compute the softmax statistics and, for the backward pass, the probability-weighted mean of each row of
/// `dO Vᵀ`. The derivative must subtract the mean of the same products. Taking the inner product of `dO` with the
/// stored output would use a different encoding of V and rounded probabilities, giving a spurious derivative even
/// for a query with just one visible key.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask),
    grid(tile = ROW_TILES, head = HEADS),
)]
fn statistics<
    const CORRECTION: usize,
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

    #[specialize]
    let cotangent = if CORRECTION == 1 { cotangents.load() } else { query };

    #[specialize]
    let cotangent_blocks = if CORRECTION == 1 { cotangent_scales.load() } else { scales };

    #[specialize]
    let cotangent_factor = if CORRECTION == 1 && VALUE_PACKING == 2 { cotangent_outer.load() } else { outer };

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
            tmem_scaled_matmul(
                query,
                matrix_tile::<WIDTH, SIZE, _>(key_tiles.load([row, 0u64])),
                scales,
                blocks.load([row, 0u64]),
            )
        };

        #[specialize]
        let gradient = if CORRECTION == 0 {
            scores
        } else if VALUE_PACKING == 2 {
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
                matrix_tile::<WIDTH, SIZE, _>(value_tiles.load([row, 0u64])),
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

        #[specialize]
        if CORRECTION == 1 {
            projection = projection * decay + (weights * gradient).sum_keep_dims([1]);
        } else {
            // Forward ignores the third output. Reuse a live row so the loop has no unchanged array carry.
            projection = normalizer;
        }

        maximum = next;
        slot += 1u32;
    }

    maxima.store(maximum.reshape([1, ROWS]));
    normalizers.store(normalizer.reshape([1, ROWS]));

    #[specialize]
    if CORRECTION == 1 {
        projections.store((projection / normalizer).reshape([1, ROWS]));
    } else {
        projections.store(projection.reshape([1, ROWS]));
    }
}

/// Accumulate a numerator in the units of the running maximum. Each change of maximum rescales the previous
/// numerator and denominator together. Encoding before the final division changes the rounding of the weights.
#[kernel(
    extension = GpuOperation,
    inline_helpers(tree_mask),
    grid(tile = ROW_TILES, head = HEADS),
)]
fn online<Score: ArrayElement, Scale: ArrayElement, Outer: ArrayElement, const PACKING: usize, const WIDTH: usize>(
    #[input(data_type = Score, rank = 2, block = [ROWS, queries.shape()[1]], index = [head * ROW_TILES + tile, 0])]
    queries: &Array,
    #[input(
        data_type = Scale, rank = 2,
        block = [ROWS, query_scales.shape()[1]], index = [head * ROW_TILES + tile, 0],
    )]
    query_scales: &Array,
    #[input(data_type = Outer, rank = 2, block = [ROWS, 1], index = [head * ROW_TILES + tile, 0])] query_outer: &Array,
    #[input(data_type = Score, rank = 2)] keys: &Array,
    #[input(data_type = Scale, rank = 2)] key_scales: &Array,
    #[input(data_type = Outer, rank = 2)] key_outer: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
    #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = U32, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2, block = [1, 1], index = [tile, 0])] counts: &Array,
    #[output(
        data_type = BF16, shape = [HEADS * TOKENS, SIZE],
        block = [ROWS, SIZE], index = [head * ROW_TILES + tile, 0],
    )]
    output: &mut Array,
    #[output(data_type = F32, shape = [HEADS, TOKENS], block = [1, ROWS], index = [head, tile])] maxima: &mut Array,
    #[output(data_type = F32, shape = [HEADS, TOKENS], block = [1, ROWS], index = [head, tile])]
    normalizers: &mut Array,
) {
    let query = queries.load();
    let scales = query_scales.load();

    #[specialize]
    let outer = if PACKING == 2 { query_outer.load() } else { scales };

    let key_tiles = keys.tiles([WIDTH, keys.shape()[1]]).pad(0);
    let blocks = key_scales.tiles([WIDTH, key_scales.shape()[1]]).pad(1);
    let factors = key_outer.tiles([WIDTH, 1]).pad(1.0);
    let value_tiles = values.tiles([SIZE, WIDTH]).pad(0);
    let value_blocks = value_scales.tiles([SIZE, WIDTH / 32]).pad(1);
    let slots = tiles.tiles([1, 1]).pad(0);
    let ends = subtree_ends.tiles([1, WIDTH]).pad(0);
    let count = counts.load().reshape([]);
    let query_tile = tile as u32;
    let first = ((head / MEMBERS) as u64) * scalar::<u64>(TOKENS / WIDTH);

    let mut maximum = full::<f32>([ROWS, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([ROWS, 1]);
    let mut sum = zeros::<f32>([ROWS, SIZE]);
    let mut slot = 0u32;

    #[bound(TOKENS / WIDTH)]
    while slot < count {
        let key_tile = slots.load([query_tile, slot]).reshape([]);
        let row = first + (key_tile as u64);

        #[specialize]
        let scores = if PACKING == 2 {
            product::<1, _>(
                query,
                scales,
                outer,
                key_tiles.load([row, 0u64]),
                blocks.load([row, 0u64]),
                factors.load([row, 0u64]),
            )
        } else {
            tmem_scaled_matmul(
                query,
                matrix_tile::<WIDTH, SIZE, _>(key_tiles.load([row, 0u64])),
                scales,
                blocks.load([row, 0u64]),
            )
        };

        let allowed = tree_mask::<ROWS, WIDTH>(query_tile, key_tile, ends.load([0u32, key_tile]).reshape([WIDTH]));
        let masked = select(allowed, scores, -3.4028235e38);
        let next = maximum.maximum(masked.max_keep_dims([1]));
        let weights = select(allowed, (masked - next).exp(), 0.0);
        let decay = (maximum - next).exp();
        normalizer = normalizer * decay + weights.sum_keep_dims([1]);

        let (packed, encoded) = mxfp8_quantize(weights);
        sum = sum * decay
            + tmem_scaled_matmul(
                packed,
                matrix_tile::<SIZE, WIDTH, _>(value_tiles.load([row, 0u64])),
                encoded,
                value_blocks.load([row, 0u64]),
            );
        maximum = next;
        slot += 1u32;
    }

    output.store((sum / normalizer) as bf16);
    maxima.store(maximum.reshape([1, ROWS]));
    normalizers.store(normalizer.reshape([1, ROWS]));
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
            tmem_scaled_matmul(
                matrix,
                matrix_tile::<WIDTH, SIZE, _>(rows.load([row, 0u64])),
                scales,
                blocks.load([row, 0u64]),
            )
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
                    matrix_tile::<WIDTH, SIZE, _>(partners.load([row, 0u64])),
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
                matrix_tile::<SIZE, WIDTH, _>(sources.load([row, 0u64])),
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

/// Pack four complete tokens or sixteen channels of a token tile. The static tile count lets verification
/// prove that each output row has a single writer.
fn packing_definition(
    input: &ArrayType,
    width: usize,
    nvfp4: bool,
) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match (width, nvfp4) {
        (SIZE, false) => pack_mxfp8::definition::<{ TOKENS / 4 }, 4, SIZE, 1>,
        (SIZE, true) => pack_nvfp4::definition::<{ TOKENS / 4 }, 4, SIZE, 1>,
        (32, false) => pack_mxfp8::definition::<{ TOKENS / 32 }, { SIZE / 16 }, 32, 16>,
        (64, false) => pack_mxfp8::definition::<{ TOKENS / 64 }, { SIZE / 16 }, 64, 16>,
        (64, true) => pack_nvfp4::definition::<{ TOKENS / 64 }, { SIZE / 16 }, 64, 16>,
        _ => unreachable!(),
    };
    definition(input)
}

fn encode(input: &ArrayCompilationTracer, width: usize, nvfp4: bool) -> Result<Packed, ProgramError> {
    let heads = input.r#type().static_dimensions().unwrap()[1];
    let input = input.reshape([TOKENS, heads * SIZE])?;
    let definition = packing_definition(&input.r#type(), width, nvfp4).map_err(ProgramError::custom)?;
    let context = input.value().context();
    let packed = context.call_projected_kernel(&definition, std::slice::from_ref(&input))?;
    Ok(operands(&packed))
}

/// Restore the unused outer factor of an MXFP8 operand without storing another array.
fn operands(values: &[ArrayCompilationTracer]) -> Packed {
    let outer = values.get(2).unwrap_or(&values[1]);
    [values[0].clone(), values[1].clone(), outer.clone()]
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
fn statistics_definition<const BACKWARD: usize>(
    precision: Precision,
) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match precision {
        Precision::Mxfp8 => {
            statistics::definition::<BACKWARD, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 1, 1, 32>
        }
        Precision::Nvfp4Fp8 if BACKWARD == 0 => {
            statistics::definition::<BACKWARD, u8, f8e4m3fn, f32, u8, f8e4m3fn, f32, 2, 2, 32>
        }
        Precision::Nvfp4Fp8 => {
            statistics::definition::<BACKWARD, u8, f8e4m3fn, f32, f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 2, 1, 32>
        }
        Precision::Nvfp4 => statistics::definition::<BACKWARD, u8, f8e4m3fn, f32, u8, f8e4m3fn, f32, 2, 2, 64>,
        Precision::Bf16 | Precision::Reconstructed => unreachable!(),
    };

    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let nvfp4 = precision == Precision::Nvfp4 || BACKWARD == 0 && precision == Precision::Nvfp4Fp8;
    let [cotangent, cotangent_scales, cotangent_outer] = packed_types(HEADS * TOKENS, SIZE, nvfp4);
    let [value, value_scales, value_outer] = packed_types(GROUPS * TOKENS, SIZE, nvfp4);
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
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / precision.gradient_width()]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Both online formats encode the numerator in MXFP8 across a 64-token visit.
fn online_definition(precision: Precision) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match precision {
        Precision::Mxfp8 => online::definition::<f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 1, 64>,
        Precision::Nvfp4Fp8 => online::definition::<u8, f8e4m3fn, f32, 2, 64>,
        Precision::Bf16 | Precision::Reconstructed | Precision::Nvfp4 => unreachable!(),
    };
    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [value, value_scales, _] = packed_types(GROUPS * TOKENS / 64 * SIZE, 64, false);
    definition(
        &query,
        &query_scales,
        &query_outer,
        &key,
        &key_scales,
        &key_outer,
        &value,
        &value_scales,
        &ArrayType::new_static(DataType::U32, [1, TOKENS]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / 64]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Each program computes every channel of its output rows from the same quantized coefficients.
fn weighted_sum_definition<const SHARING: usize, const DERIVATIVE: usize>(
    precision: Precision,
) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = if DERIVATIVE == 0 || precision == Precision::Nvfp4 {
        weighted_sum_for_width::<SHARING, DERIVATIVE, 64>
    } else {
        weighted_sum_for_width::<SHARING, DERIVATIVE, 32>
    };
    definition(precision)
}

/// Specialize the product and its visit table together so that the source scales match the contraction.
fn weighted_sum_for_width<const SHARING: usize, const DERIVATIVE: usize, const WIDTH: usize>(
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
                WIDTH,
            >
        }
        Precision::Nvfp4Fp8 => {
            weighted_sum::definition::<
                SHARING,
                DERIVATIVE,
                u8,
                f8e4m3fn,
                f32,
                f8e4m3fn,
                f8e8m0fnu,
                f8e8m0fnu,
                2,
                1,
                WIDTH,
            >
        }
        Precision::Nvfp4 => {
            weighted_sum::definition::<SHARING, DERIVATIVE, u8, f8e4m3fn, f32, u8, f8e4m3fn, f32, 2, 2, WIDTH>
        }
        Precision::Bf16 | Precision::Reconstructed => unreachable!(),
    };

    let left_rows = HEADS / SHARING * TOKENS;
    let right_rows = GROUPS * SHARING * TOKENS;
    let [left, left_scales, left_outer] = packed_types(left_rows, SIZE, precision != Precision::Mxfp8);
    let [right, right_scales, right_outer] = packed_types(right_rows, SIZE, precision != Precision::Mxfp8);
    let source = packed_types(right_rows / WIDTH * SIZE, WIDTH, precision == Precision::Nvfp4);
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
        &ArrayType::new_static(DataType::U32, [ROW_TILES, TOKENS / WIDTH]),
        &ArrayType::new_static(DataType::U32, [ROW_TILES, 1]),
    )
}

/// Pack only the elements of a staged MXFP8 projection. Invariant inputs and saved encodings keep their row layout.
fn projection_input(input: &Packed) -> Result<Packed, ProgramError> {
    let mut packed = input.clone();
    if input[0].r#type().data_type() == DataType::F8E4M3FN {
        let rows = input[0].r#type().static_dimensions().unwrap()[0];
        packed[0] = input[0]
            .reshape([rows / CELL_ROWS, CELL_ROWS, SIZE / 16, 16])?
            .transpose([0, 2, 1, 3])?
            .reshape([rows, SIZE])?;
    }
    Ok(packed)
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

    let right = projection_input(right)?;
    let (other, partner) = if let Some((other, partner)) = derivative {
        (other, projection_input(partner)?)
    } else {
        (source, source.clone())
    };
    let mut arguments = [left, &right, other, &partner, source].into_iter().flatten().cloned().collect::<Vec<_>>();
    arguments.extend_from_slice(statistics);
    arguments.push(ends.clone());
    arguments.extend_from_slice(visits);

    let output = ends.value().context().call_projected_kernel(&definition, &arguments)?.remove(0);
    output
        .reshape([HEADS / SHARING, TOKENS, SHARING, SIZE])?
        .transpose([1, 0, 2, 3])?
        .reshape([TOKENS, HEADS, SIZE])
}

/// The forward pass needs only row maxima and normalizers. Reuse the query and key inputs for the two matrices
/// that specialization removes. The backward pass recomputes the same recurrence with the output cotangents.
fn project(
    query: &Packed,
    key: &Packed,
    correction: Option<(&Packed, &Packed)>,
    ends: &ArrayCompilationTracer,
    visits: &[ArrayCompilationTracer],
    precision: Precision,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let definition = if correction.is_some() { statistics_definition::<1> } else { statistics_definition::<0> };
    let definition = definition(precision).map_err(ProgramError::custom)?;
    let key = projection_input(key)?;
    let (cotangent, value) = if let Some((cotangent, value)) = correction {
        (cotangent, projection_input(value)?)
    } else {
        (query, key.clone())
    };
    let arguments = [&query[..], &key[..], &cotangent[..], &value[..], std::slice::from_ref(ends), visits].concat();
    ends.value().context().call_projected_kernel(&definition, &arguments)
}

/// Stage the forward pass without a cotangent. Both schedules retain the channel encodings of Q and K.
/// The online schedule also saves the output and row statistics for the softmax derivative.
pub(super) fn forward(
    inputs: &[ArrayCompilationTracer],
    precision: Precision,
    online: bool,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let query = encode(&inputs[0], SIZE, precision != Precision::Mxfp8)?;
    let key = encode(&inputs[1], SIZE, precision != Precision::Mxfp8)?;
    let value = encode(&inputs[2], 64, precision == Precision::Nvfp4)?;
    let ends = inputs[3].reshape([1, TOKENS])?;
    let visits = &inputs[4..6];

    let mut outputs = if online {
        let right = projection_input(&key)?;
        let arguments = [&query[..], &right[..], &value[..2], std::slice::from_ref(&ends), visits].concat();
        let definition = online_definition(precision).map_err(ProgramError::custom)?;
        let mut outputs = ends.value().context().call_projected_kernel(&definition, &arguments)?;
        outputs[0] = outputs[0].reshape([HEADS, TOKENS, SIZE])?.transpose([1, 0, 2])?;
        outputs
    } else {
        let statistics = project(&query, &key, None, &ends, &inputs[inputs.len() - 2..], precision)?;
        vec![apply::<1>(precision, &query, &key, &value, None, &statistics, &ends, visits)?]
    };

    let count = if precision == Precision::Mxfp8 { 2 } else { 3 };
    outputs.extend_from_slice(&query[..count]);
    outputs.extend_from_slice(&key[..count]);
    Ok(outputs)
}

/// Compute the gradients. Without saved encodings, also produce the forward output from the same row statistics.
pub(super) fn attention(
    inputs: &[ArrayCompilationTracer],
    precision: Precision,
    saved: &[ArrayCompilationTracer],
    online: bool,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    // Online backward takes the root mask after the visit tables and three saved arrays before Q and K.
    let (inputs, roots) = inputs.split_at(inputs.len() - usize::from(online));
    let (state, saved) = saved.split_at(if online { 3 } else { 0 });
    let (query, key) = if saved.is_empty() {
        let query = encode(&inputs[0], SIZE, precision != Precision::Mxfp8)?;
        let key = encode(&inputs[1], SIZE, precision != Precision::Mxfp8)?;
        (query, key)
    } else {
        let count = if precision == Precision::Mxfp8 { 2 } else { 3 };
        assert_eq!(saved.len(), 2 * count);
        let (query, key) = saved.split_at(count);
        (operands(query), operands(key))
    };

    let value = encode(&inputs[2], SIZE, precision == Precision::Nvfp4)?;
    let cotangent = encode(&inputs[3], SIZE, precision == Precision::Nvfp4)?;
    let query_columns = encode(&inputs[0], precision.gradient_width(), precision == Precision::Nvfp4)?;
    let key_columns = encode(&inputs[1], precision.gradient_width(), precision == Precision::Nvfp4)?;
    let cotangent_columns = encode(&inputs[3], 64, precision == Precision::Nvfp4)?;

    let ends = inputs[4].reshape([1, TOKENS])?;

    // Only NVFP4 uses the same visit width throughout. MXFP8 updates for dQ and dK need narrower tiles to
    // keep their sum and both projections in tensor memory.
    let gradients = if precision == Precision::Nvfp4 { &inputs[5..9] } else { &inputs[7..11] };
    let (forward, reverse) = gradients.split_at(2);

    let mut statistics = if let [output, maxima, normalizers] = state {
        // The rounded output gives an approximate correction. At a root the score derivative is exactly
        // zero. Mask that row in both contractions, even when its encoded value differs from the output.
        let projection = inputs[3]
            .convert_element_type(DataType::F32)?
            .mul(&output.convert_element_type(DataType::F32)?)?
            .reduce(&[2], ReductionKind::Sum)?
            .transpose([1, 0])?;
        vec![maxima.add(&roots[0])?, normalizers.clone(), projection]
    } else {
        project(&query, &key, Some((&cotangent, &value)), &ends, forward, precision)?
    };

    let mut outputs = Vec::new();
    if saved.is_empty() {
        let value_columns = encode(&inputs[2], 64, precision == Precision::Nvfp4)?;
        outputs.push(apply::<1>(precision, &query, &key, &value_columns, None, &statistics, &ends, &inputs[5..7])?);
    }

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

    // The value gradient still needs the root's unit probability.
    if online {
        statistics[0] = state[1].clone();
    }

    let visits = &inputs[inputs.len() - 2..];
    let value_gradient =
        apply::<MEMBERS>(precision, &key, &query, &cotangent_columns, None, &statistics, &ends, visits)?;

    outputs.extend([query_gradient, sum_heads::<SIZE, _>(&key_gradient)?, sum_heads::<SIZE, _>(&value_gradient)?]);
    Ok(outputs)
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
        for (width, nvfp4) in [(32, false), (64, false), (SIZE, false), (64, true), (SIZE, true)] {
            let input = ArrayType::new_static(DataType::BF16, [TOKENS, HEADS * SIZE]);
            let definition = packing_definition(&input, width, nvfp4)?;
            let compiled = definition.verify_with_limit(0)?.compile(&Compiler, &target, &options, &schedule)?;
            let count = if nvfp4 { 3 } else { 2 };
            assert_eq!(
                &compiled.buffer_types()[1..],
                &packed_types(HEADS * TOKENS * SIZE / width, width, nvfp4)[..count]
            );
        }

        // Long prompts exceed the enumeration limit. Require a static proof of tile coverage for each
        // traversal and check that its live tiles fit in one B200 block.
        for precision in [Precision::Mxfp8, Precision::Nvfp4Fp8, Precision::Nvfp4] {
            let mut definitions = vec![
                statistics_definition::<0>(precision)?,
                statistics_definition::<1>(precision)?,
                weighted_sum_definition::<1, 0>(precision)?,
                weighted_sum_definition::<1, 1>(precision)?,
                weighted_sum_definition::<MEMBERS, 1>(precision)?,
                weighted_sum_definition::<MEMBERS, 0>(precision)?,
            ];
            if precision != Precision::Nvfp4 {
                definitions.push(online_definition(precision)?);
            }

            for definition in definitions {
                let kernel = definition.verify_with_limit(0)?;
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
                if precision != Precision::Nvfp4 {
                    report.require_applied("product_pipeline")?;
                }
                assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());
                assert!(compiled.shared_memory_bytes() <= target.maximum_shared_memory_bytes());
            }
        }

        Ok(())
    }
}
