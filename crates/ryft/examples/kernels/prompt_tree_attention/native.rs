//! Block-scaled attention for a B200. The score product contracts over channels. The last product contracts over
//! tokens, so a block-scaled update needs separate scales along that axis. The hybrid schedule uses ordinary
//! `FP8` updates and can read the same elements in either orientation. Only the current tile of probabilities
//! or score cotangents is materialized. `SCORE_PACKING` and `VALUE_PACKING` count elements per byte for the score
//! product and all other products, respectively. `NVFP4` stores two elements per byte and `MXFP8` stores one.

use std::error::Error;

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelError};
use ryft::mosaic::kernels::gpu::{GpuOperation, Target, mxfp8_quantize, nvfp4_quantize, tmem_scaled_matmul};
use ryft::xla::{ArrayCompilationTracer, KernelCompilerBinding};
use ryft::{
    Add, ArrayElement, ArrayType, Clamp, ConvertElementType, DataType, Div, FillLike, Mul, Nvfp4GlobalScaling,
    Nvfp4ScaleSelection, OneLike, ProgramError, Reduce, ReductionKind, Reshape, Transpose, Typed, ZeroLike, f8e4m3fn,
    f8e8m0fnu, kernel,
};

use super::kernels::{ROWS, gradient_weights, query_visits, reverse_mask, tree_mask};
use super::{GROUPS, HEADS, MEMBERS, Precision, TOKENS, balanced, fused, sum_heads};

/// Number of channels in a head.
pub(super) const SIZE: usize = 256;

/// Number of output tiles per head. Keeping the stride constant lets Mosaic prove that each input window
/// is complete, so an invariant matrix input can borrow its original storage.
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

    // The separate traversals stage eight-row cells. The fused backward pass reads both orientations directly.
    #[specialize]
    let data = if WIDTH == SIZE || WIDTH == ROWS {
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
fn online<
    Score: ArrayElement,
    Scale: ArrayElement,
    Outer: ArrayElement,
    ValueScale: ArrayElement,
    const PACKING: usize,
    const WIDTH: usize,
    const HYBRID: usize,
>(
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
    #[input(data_type = ValueScale, rank = 2)] value_scales: &Array,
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
    let group = (head / MEMBERS) as u32;
    let first = (group as u64) * scalar::<u64>(TOKENS / WIDTH);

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

        #[specialize]
        if HYBRID == 1 {
            let rows = values.tiles([WIDTH, SIZE]).pad(0.0);
            let value = rows.load([key_tile, group]);
            let numerator = (weights * 256.0).maximum(-448.0).minimum(448.0) as f8e4m3fn;
            sum = sum * decay + numerator.dot::<f32>(value);
        } else {
            let (packed, encoded) = mxfp8_quantize(weights);
            sum = sum * decay
                + tmem_scaled_matmul(
                    packed,
                    matrix_tile::<SIZE, WIDTH, _>(value_tiles.load([row, 0u64])),
                    encoded,
                    value_blocks.load([row, 0u64]),
                );
        }
        maximum = next;
        slot += 1u32;
    }

    #[specialize]
    let result = if HYBRID == 1 { (sum / normalizer) * 7.629_394_5e-6f32 } else { sum / normalizer };

    output.store(result as bf16);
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

/// Each group owns one tile of keys and values. Both projections use channel blocks. Each gradient product
/// needs its own encoding along the tokens that it contracts.
#[kernel(
    extension = GpuOperation,
    inline_helpers(query_visits, reverse_mask),
    grid(group = grouped(GROUPS, 2 - GROUPS % 2), tile = ROW_TILES),
    requires = MEMBERS == 2 || MEMBERS == 8,
)]
fn gradients<Score: ArrayElement, Scale: ArrayElement, Outer: ArrayElement, const PACKING: usize>(
    #[input(data_type = Score, rank = 3)] queries: &Array,
    #[input(data_type = Scale, rank = 3)] query_scales: &Array,
    #[input(data_type = Outer, rank = 3)] query_outer: &Array,
    #[input(data_type = Score, rank = 2, block = [ROWS, SIZE / PACKING], index = [group * ROW_TILES + tile, 0])]
    keys: &Array,
    #[input(
        data_type = Scale, rank = 2, block = [ROWS, key_scales.shape()[1]], index = [group * ROW_TILES + tile, 0],
    )]
    key_scales: &Array,
    #[input(data_type = Outer, rank = 2, block = [ROWS, 1], index = [group * ROW_TILES + tile, 0])] key_outer: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE], index = [group * ROW_TILES + tile, 0])]
    values: &Array,
    #[input(data_type = F8E8M0FNU, rank = 2, block = [ROWS, SIZE / 32], index = [group * ROW_TILES + tile, 0])]
    value_scales: &Array,
    #[input(data_type = F8E4M3FN, rank = 3)] cotangents: &Array,
    #[input(data_type = F8E8M0FNU, rank = 3)] cotangent_scales: &Array,
    #[input(data_type = F8E4M3FN, rank = 3)] query_columns: &Array,
    #[input(data_type = F8E8M0FNU, rank = 3)] query_column_scales: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [SIZE, ROWS], index = [group * ROW_TILES + tile, 0])]
    key_columns: &Array,
    #[input(data_type = F8E8M0FNU, rank = 2, block = [SIZE, ROWS / 32], index = [group * ROW_TILES + tile, 0])]
    key_column_scales: &Array,
    #[input(data_type = F8E4M3FN, rank = 3)] cotangent_columns: &Array,
    #[input(data_type = F8E8M0FNU, rank = 3)] cotangent_column_scales: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] inverse_normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = F32, rank = 2)] roots: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(data_type = BF16, shape = [TOKENS, GROUPS * SIZE], block = [ROWS, SIZE], index = [tile, group])]
    key_gradients: &mut Array,
    #[output(data_type = BF16, shape = [TOKENS, GROUPS * SIZE], block = [ROWS, SIZE], index = [tile, group])]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let blocks = key_scales.load();

    #[specialize]
    let outer = if PACKING == 2 { key_outer.load() } else { blocks };

    let value = values.load();
    let value_blocks = value_scales.load();
    let source = key_columns.load();
    let source_blocks = key_column_scales.load();
    let ends = subtree_ends.load();

    let query_tiles = queries.tiles([1, ROWS, SIZE / PACKING]).pad(0);
    let query_blocks = query_scales.tiles([1, ROWS, query_scales.shape()[2]]).pad(1);
    let factors = query_outer.tiles([1, ROWS, 1]).pad(1.0);
    let cotangent_tiles = cotangents.tiles([1, ROWS, SIZE]).pad(0);
    let cotangent_blocks = cotangent_scales.tiles([1, ROWS, SIZE / 32]).pad(1);
    let queries_by_channel = query_columns.tiles([1, SIZE, ROWS]).pad(0);
    let query_scales_by_channel = query_column_scales.tiles([1, SIZE, ROWS / 32]).pad(1);
    let cotangents_by_channel = cotangent_columns.tiles([1, SIZE, ROWS]).pad(0);
    let cotangent_scales_by_channel = cotangent_column_scales.tiles([1, SIZE, ROWS / 32]).pad(1);
    let maximum_tiles = maxima.tiles([1, ROWS]).pad(0.0);
    let inverse_tiles = inverse_normalizers.tiles([1, ROWS]).pad(1.0);
    let projection_tiles = projections.tiles([1, ROWS]).pad(0.0);
    let root_tiles = roots.tiles([1, ROWS]).pad(0.0);
    let updates = query_gradients.tiles([ROWS, SIZE]);

    let key_tile = tile as u32;
    let first_head = (group as u32) * scalar::<u32>(MEMBERS);
    let count = query_visits::<ROWS, MEMBERS>(ends, key_tile, scalar::<u32>(ROW_TILES));
    let mut key_gradient = zeros::<f32>([ROWS, SIZE]);
    let mut value_gradient = zeros::<f32>([ROWS, SIZE]);
    let mut offset = 0u32;

    #[bound(ROW_TILES * MEMBERS)]
    while offset < count {
        let query_tile = key_tile + offset / scalar::<u32>(MEMBERS);
        let head = first_head + (offset & scalar::<u32>(MEMBERS - 1));
        let query = query_tiles.load([head, query_tile, 0u32]).reshape([ROWS, SIZE / PACKING]);
        let scales = query_blocks.load([head, query_tile, 0u32]).reshape([ROWS, query_scales.shape()[2]]);
        let cotangent = cotangent_tiles.load([head, query_tile, 0u32]).reshape([ROWS, SIZE]);
        let upstream_scales = cotangent_blocks.load([head, query_tile, 0u32]).reshape([ROWS, SIZE / 32]);

        #[specialize]
        let scores = if PACKING == 2 {
            // Match the forward order even though the product is transposed.
            let factor = factors.load([head, query_tile, 0u32]).reshape([1, ROWS]);
            tmem_scaled_matmul(key, query, blocks, scales) * factor * outer
        } else {
            tmem_scaled_matmul(key, query.transpose([1, 0]), blocks, scales)
        };

        let gradient = tmem_scaled_matmul(value, cotangent.transpose([1, 0]), value_blocks, upstream_scales);
        let maximum = maximum_tiles.load([head, query_tile]);
        let inverse = inverse_tiles.load([head, query_tile]);
        let projection = projection_tiles.load([head, query_tile]);
        let allowed = reverse_mask::<ROWS, ROWS>(query_tile, key_tile, ends);
        let weights = select(allowed, (scores - maximum).exp() * inverse, 0.0);

        // A root contributes its unit probability to dV but has an exactly zero score derivative.
        let root = root_tiles.load([0u32, query_tile]);
        let derivative = select(root == 0.0, weights * (gradient - projection), 0.0);
        let (columns, column_scales) = mxfp8_quantize(derivative);
        let (probabilities, probability_scales) = mxfp8_quantize(weights);
        let (rows, row_scales) = mxfp8_quantize(derivative.transpose([1, 0]));

        let inputs = queries_by_channel.load([head, query_tile, 0u32]).reshape([SIZE, ROWS]);
        let input_blocks = query_scales_by_channel.load([head, query_tile, 0u32]).reshape([SIZE, ROWS / 32]);
        let upstream = cotangents_by_channel.load([head, query_tile, 0u32]).reshape([SIZE, ROWS]);
        let upstream_blocks = cotangent_scales_by_channel.load([head, query_tile, 0u32]).reshape([SIZE, ROWS / 32]);
        key_gradient += tmem_scaled_matmul(columns, inputs.transpose([1, 0]), column_scales, input_blocks);
        value_gradient +=
            tmem_scaled_matmul(probabilities, upstream.transpose([1, 0]), probability_scales, upstream_blocks);
        let partial = tmem_scaled_matmul(rows, source.transpose([1, 0]), row_scales, source_blocks);
        updates.reduce_sum([query_tile, head], partial);
        offset += 1u32;
    }

    key_gradients.store(key_gradient as bf16);
    value_gradients.store(value_gradient as bf16);
}

/// Replay the packed `NVFP4` scores. The remaining products use ordinary `FP8`, so one rounded derivative tile
/// serves both orientations. Only the output cotangent needs the exponent range of `E5M2`.
#[kernel(
    extension = GpuOperation,
    inline_helpers(query_visits, reverse_mask, gradient_weights),
    grid(group = grouped(GROUPS, 2 - GROUPS % 2), tile = ROW_TILES),
    requires = MEMBERS == 2 || MEMBERS == 8,
)]
fn hybrid_gradients(
    #[input(data_type = U8, rank = 3)] queries: &Array,
    #[input(data_type = F8E4M3FN, rank = 3)] query_scales: &Array,
    #[input(data_type = F32, rank = 3)] query_outer: &Array,
    #[input(data_type = U8, rank = 2, block = [ROWS, SIZE / 2], index = [group * ROW_TILES + tile, 0])] keys: &Array,
    #[input(
        data_type = F8E4M3FN, rank = 2, block = [ROWS, key_scales.shape()[1]], index = [group * ROW_TILES + tile, 0],
    )]
    key_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [group * ROW_TILES + tile, 0])] key_outer: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE], index = [tile, group])] values: &Array,
    #[input(data_type = F8E5M2, rank = 2)] cotangents: &Array,
    #[input(data_type = F8E4M3FN, rank = 2)] encoded_queries: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [ROWS, SIZE], index = [tile, group])] encoded_keys: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] inverse_normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = F32, rank = 2)] factors: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(data_type = BF16, shape = [TOKENS, GROUPS * SIZE], block = [ROWS, SIZE], index = [tile, group])]
    key_gradients: &mut Array,
    #[output(data_type = BF16, shape = [TOKENS, GROUPS * SIZE], block = [ROWS, SIZE], index = [tile, group])]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let blocks = key_scales.load();
    let outer = key_outer.load();
    let query_tiles = queries.tiles([1, ROWS, SIZE / 2]).pad(0);
    let query_blocks = query_scales.tiles([1, ROWS, SIZE / 16]).pad(1);
    let query_factors = query_outer.tiles([1, ROWS, 1]).pad(1.0);
    let value = values.load();
    let encoded_key = encoded_keys.load();
    let ends = subtree_ends.load();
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

    let count = query_visits::<ROWS, MEMBERS>(ends, key_tile, scalar::<u32>(ROW_TILES));
    let mut offset = 0u32;

    // Visit every head in the group before advancing to the next query tile. The supported group sizes are powers of
    // two, so the low bits of the offset select the head.
    #[bound(ROW_TILES * MEMBERS)]
    while offset < count {
        let query_tile = key_tile + offset / scalar::<u32>(MEMBERS);
        let head = first_head + (offset & scalar::<u32>(MEMBERS - 1));
        let query = query_tiles.load([head, query_tile, 0u32]).reshape([ROWS, SIZE / 2]);
        let scales = query_blocks.load([head, query_tile, 0u32]).reshape([ROWS, SIZE / 16]);
        let query_factor = query_factors.load([head, query_tile, 0u32]).reshape([1, ROWS]);
        let cotangent = cotangent_tiles.load([query_tile, head]);
        let encoded_query = encoded_tiles.load([query_tile, head]);
        let factor = factor_tiles.load([head, query_tile]);
        let maximum = maximum_tiles.load([head, query_tile]);
        let inverse_normalizer = inverse_normalizer_tiles.load([head, query_tile]);
        let projection = projection_tiles.load([head, query_tile]);
        let allowed = reverse_mask::<ROWS, ROWS>(query_tile, key_tile, ends);

        // Apply the query factor first in both orientations to preserve the rounding of the forward scores.
        let scores = tmem_scaled_matmul(key, query, blocks, scales) * query_factor * outer;
        let gradient = value.dot::<f32>(cotangent.transpose([1, 0]));
        let (score_cotangents, probabilities) =
            gradient_weights(scores, gradient, allowed, maximum, inverse_normalizer, factor, projection);

        key_gradient += score_cotangents.dot::<f32>(encoded_query);
        value_gradient += probabilities.dot::<f32>(cotangent);
        let partial = score_cotangents.transpose([1, 0]).dot::<f32>(encoded_key);
        updates.reduce_sum([query_tile, head], partial);
        offset += 1u32;
    }

    // Undo the two fixed gains with `OUTPUT_SCALE` (2⁻¹⁷).
    let output_scale = 7.629_394_5e-6f32;
    key_gradients.store((key_gradient * output_scale) as bf16);
    value_gradients.store((value_gradient * output_scale) as bf16);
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
        (32, false) => pack_mxfp8::definition::<{ TOKENS / 32 }, 16, 32, { SIZE / 16 }>,
        (64, false) => pack_mxfp8::definition::<{ TOKENS / 64 }, 16, 64, { SIZE / 16 }>,
        (ROWS, false) => pack_mxfp8::definition::<ROW_TILES, 16, ROWS, { SIZE / 16 }>,
        (64, true) => pack_nvfp4::definition::<{ TOKENS / 64 }, 16, 64, { SIZE / 16 }>,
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
    Ok(packed_inputs(&packed))
}

/// Restore the unused outer factor of an MXFP8 input without storing another array.
fn packed_inputs(values: &[ArrayCompilationTracer]) -> Packed {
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
        Precision::Bf16 | Precision::Balanced | Precision::Reconstructed | Precision::Hybrid => unreachable!(),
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

/// The hybrid schedule uses fixed gains for V and the numerator. The other schedules encode each in `MXFP8`.
fn online_definition(precision: Precision) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let definition = match precision {
        Precision::Mxfp8 => online::definition::<f8e4m3fn, f8e8m0fnu, f8e8m0fnu, f8e8m0fnu, 1, 64, 0>,
        Precision::Nvfp4Fp8 => online::definition::<u8, f8e4m3fn, f32, f8e8m0fnu, 2, 64, 0>,
        Precision::Hybrid => online::definition::<u8, f8e4m3fn, f32, f8e4m3fn, 2, 64, 1>,
        Precision::Bf16 | Precision::Balanced | Precision::Reconstructed | Precision::Nvfp4 => unreachable!(),
    };
    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE, precision != Precision::Mxfp8);
    let [value, value_scales] = if precision == Precision::Hybrid {
        let value = ArrayType::new_static(DataType::F8E4M3FN, [TOKENS, GROUPS * SIZE]);
        [value.clone(), value]
    } else {
        let [value, scales, _] = packed_types(GROUPS * TOKENS / 64 * SIZE, 64, false);
        [value, scales]
    };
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
        Precision::Bf16 | Precision::Balanced | Precision::Reconstructed | Precision::Hybrid => unreachable!(),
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

/// Split the head and token coordinates so each can be indexed independently during a fused traversal.
fn by_head(matrix: &ArrayType) -> [usize; 3] {
    let dimensions = matrix.static_shape().unwrap();
    let dimensions = dimensions.dimensions();
    [HEADS, dimensions[0] / HEADS, dimensions[1]]
}

fn gradients_definition(precision: Precision) -> Result<KernelDefinition<GpuOperation>, KernelError> {
    let nvfp4 = precision != Precision::Mxfp8;
    let split = |matrix: ArrayType| {
        let shape = by_head(&matrix);
        matrix.with_shape(shape)
    };
    let [query, query_scales, query_outer] = packed_types(HEADS * TOKENS, SIZE, nvfp4).map(split);
    let [key, key_scales, key_outer] = packed_types(GROUPS * TOKENS, SIZE, nvfp4);
    let statistic = ArrayType::new_static(DataType::F32, [HEADS, TOKENS]);
    let ends = ArrayType::new_static(DataType::U32, [TOKENS]);
    let initial = ArrayType::new_static(DataType::F32, [TOKENS, HEADS * SIZE]);
    if precision == Precision::Hybrid {
        let queries = ArrayType::new_static(DataType::F8E4M3FN, [TOKENS, HEADS * SIZE]);
        let keys = ArrayType::new_static(DataType::F8E4M3FN, [TOKENS, GROUPS * SIZE]);
        let cotangents = ArrayType::new_static(DataType::F8E5M2, [TOKENS, HEADS * SIZE]);
        return hybrid_gradients::definition(
            &query,
            &query_scales,
            &query_outer,
            &key,
            &key_scales,
            &key_outer,
            &keys,
            &cotangents,
            &queries,
            &keys,
            &statistic,
            &statistic,
            &statistic,
            &statistic,
            &ends,
            &initial,
        );
    }

    let definition = match precision {
        Precision::Mxfp8 => gradients::definition::<f8e4m3fn, f8e8m0fnu, f8e8m0fnu, 1>,
        Precision::Nvfp4Fp8 => gradients::definition::<u8, f8e4m3fn, f32, 2>,
        _ => unreachable!(),
    };
    let [value, value_scales, _] = packed_types(GROUPS * TOKENS, SIZE, false);
    let [cotangent, cotangent_scales, _] = packed_types(HEADS * TOKENS, SIZE, false).map(split);
    let [columns, column_scales, _] = packed_types(HEADS * ROW_TILES * SIZE, ROWS, false).map(split);
    let [key_columns, key_column_scales, _] = packed_types(GROUPS * ROW_TILES * SIZE, ROWS, false);
    definition(
        &query,
        &query_scales,
        &query_outer,
        &key,
        &key_scales,
        &key_outer,
        &value,
        &value_scales,
        &cotangent,
        &cotangent_scales,
        &columns,
        &column_scales,
        &key_columns,
        &key_column_scales,
        &columns,
        &column_scales,
        &statistic,
        &statistic,
        &statistic,
        &ArrayType::new_static(DataType::F32, [1, TOKENS]),
        &ends,
        &initial,
    )
}

/// Assign the cluster to the fused gradients alone. All packing and forward kernels run on individual blocks.
pub(super) fn with_backward(
    binding: KernelCompilerBinding,
    target: Target,
    precision: Precision,
) -> Result<KernelCompilerBinding, Box<dyn Error>> {
    let definition = gradients_definition(precision)?;
    fused::attach(binding, target, &definition)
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

/// Prepare both representations of Q and K once. The `NVFP4` score products read head-major rows, while the
/// ordinary `FP8` products read the same token-major layout as the original `BF16` inputs.
fn prepare(inputs: &[ArrayCompilationTracer]) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let mut prepared = Vec::with_capacity(9);
    for input in &inputs[..2] {
        prepared.extend(encode(input, SIZE, true)?);
    }
    for (input, heads) in inputs.iter().zip([HEADS, GROUPS, GROUPS]) {
        let rows = input.reshape([TOKENS, heads * SIZE])?;
        let gain = rows.convert_element_type(DataType::F32)?.fill_like(balanced::INPUT_GAIN)?;
        prepared.push(balanced::encode(&rows, &gain)?);
    }
    Ok(prepared)
}

/// Consume the prepared Q, K and V together with the subtree ends and forward visit table.
fn hybrid_forward(
    prepared: &[ArrayCompilationTracer],
    inputs: &[ArrayCompilationTracer],
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let ends = inputs[0].reshape([1, TOKENS])?;
    let value = &prepared[8];

    // Specialization removes the V scale input. Alias V itself in that position.
    let arguments = [&prepared[..6], &[value.clone(), value.clone(), ends], &inputs[1..3]].concat();
    online_forward(Precision::Hybrid, &arguments)
}

/// Restore the token-major output and keep the row statistics in head order for backward.
fn online_forward(
    precision: Precision,
    arguments: &[ArrayCompilationTracer],
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let definition = online_definition(precision).map_err(ProgramError::custom)?;
    let mut outputs = arguments[0].value().context().call_projected_kernel(&definition, arguments)?;
    outputs[0] = outputs[0].reshape([HEADS, TOKENS, SIZE])?.transpose([1, 0, 2])?;
    Ok(outputs)
}

/// Stage the forward pass without a cotangent. Both schedules retain the channel encodings of Q and K.
/// The online schedule also saves the output and row statistics for the softmax derivative.
pub(super) fn forward(
    inputs: &[ArrayCompilationTracer],
    precision: Precision,
    online: bool,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    if precision == Precision::Hybrid {
        let prepared = prepare(inputs)?;
        let mut outputs = hybrid_forward(&prepared, &inputs[3..])?;
        outputs.extend(prepared);
        return Ok(outputs);
    }

    let query = encode(&inputs[0], SIZE, precision != Precision::Mxfp8)?;
    let key = encode(&inputs[1], SIZE, precision != Precision::Mxfp8)?;
    let value = encode(&inputs[2], 64, precision == Precision::Nvfp4)?;
    let ends = inputs[3].reshape([1, TOKENS])?;
    let visits = &inputs[4..6];

    let mut outputs = if online {
        let right = projection_input(&key)?;
        let arguments = [&query[..], &right[..], &value[..2], std::slice::from_ref(&ends), visits].concat();
        online_forward(precision, &arguments)?
    } else {
        let statistics = project(&query, &key, None, &ends, &inputs[inputs.len() - 2..], precision)?;
        vec![apply::<1>(precision, &query, &key, &value, None, &statistics, &ends, visits)?]
    };

    let count = if precision == Precision::Mxfp8 { 2 } else { 3 };
    outputs.extend_from_slice(&query[..count]);
    outputs.extend_from_slice(&key[..count]);
    Ok(outputs)
}

/// Compute the correction from the original output cotangent and the saved `BF16` output.
fn correction(
    cotangents: &ArrayCompilationTracer,
    output: &ArrayCompilationTracer,
) -> Result<ArrayCompilationTracer, ProgramError> {
    cotangents
        .convert_element_type(DataType::F32)?
        .mul(&output.convert_element_type(DataType::F32)?)?
        .reduce(&[2], ReductionKind::Sum)?
        .transpose([1, 0])
}

/// Q, K and V already have the encodings used by the gradient products. Only dO arrives after the forward pass.
fn hybrid_backward(
    inputs: &[ArrayCompilationTracer],
    saved: &[ArrayCompilationTracer],
    mask: &ArrayCompilationTracer,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let [output, maxima, normalizers, prepared @ ..] = saved else { unreachable!() };
    let projection = correction(&inputs[3], output)?.mul(mask)?;
    let inverse = normalizers.fill_like(balanced::WEIGHT_GAIN)?.div(normalizers)?;
    let factors = normalizers.fill_like(1.0 / (balanced::INPUT_GAIN * balanced::INPUT_GAIN))?.mul(mask)?;

    let cotangent = inputs[3].convert_element_type(DataType::F32)?.reshape([TOKENS, HEADS * SIZE])?;
    let scaled = cotangent.mul(&cotangent.fill_like(balanced::INPUT_GAIN)?)?;
    let encoded = scaled
        .clamp(&scaled.fill_like(-57344.0f32)?, &scaled.fill_like(57344.0f32)?)?
        .convert_element_type(DataType::F8E5M2)?;

    let mut arguments = Vec::with_capacity(16);
    for array in &prepared[..3] {
        arguments.push(array.reshape(by_head(&array.r#type()))?);
    }
    arguments.extend_from_slice(&prepared[3..6]);
    let [query, key, value] = &prepared[6..] else { unreachable!() };
    arguments.extend([
        value.clone(),
        encoded,
        query.clone(),
        key.clone(),
        maxima.clone(),
        inverse,
        projection,
        factors,
    ]);
    run_gradients(Precision::Hybrid, inputs, arguments)
}

/// Prepare the second orientation of Q, K and dO. Each 128-token visit still has four independent MXFP8 scales
/// per channel. Only the matrices indexed by the current query head need an explicit head axis.
fn fused_gradients(
    precision: Precision,
    inputs: &[ArrayCompilationTracer],
    query: &Packed,
    key: &Packed,
    value: &Packed,
    cotangent: &Packed,
    maxima: &ArrayCompilationTracer,
    normalizers: &ArrayCompilationTracer,
    projection: ArrayCompilationTracer,
    roots: &ArrayCompilationTracer,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let query_columns = encode(&inputs[0], ROWS, false)?;
    let key_columns = encode(&inputs[1], ROWS, false)?;
    let cotangent_columns = encode(&inputs[3], ROWS, false)?;
    let mut arguments = Vec::new();
    for (matrix, split) in [
        (&query[..], true),
        (&key[..], false),
        (&value[..2], false),
        (&cotangent[..2], true),
        (&query_columns[..2], true),
        (&key_columns[..2], false),
        (&cotangent_columns[..2], true),
    ] {
        if split {
            for array in matrix {
                arguments.push(array.reshape(by_head(&array.r#type()))?);
            }
        } else {
            arguments.extend_from_slice(matrix);
        }
    }

    arguments.extend([
        maxima.clone(),
        normalizers.one_like()?.div(normalizers)?,
        projection,
        roots.reshape([1, TOKENS])?,
    ]);
    run_gradients(precision, inputs, arguments)
}

/// The query gradient starts from zero. Undo any remaining fixed gains after the last F32 reduction.
fn run_gradients(
    precision: Precision,
    inputs: &[ArrayCompilationTracer],
    mut arguments: Vec<ArrayCompilationTracer>,
) -> Result<Vec<ArrayCompilationTracer>, ProgramError> {
    let initial = inputs[0].reshape([TOKENS, HEADS * SIZE])?.convert_element_type(DataType::F32)?.zero_like()?;
    arguments.extend([inputs[4].clone(), initial]);
    let definition = gradients_definition(precision).map_err(ProgramError::custom)?;
    let outputs = inputs[0].value().context().call_projected_kernel(&definition, &arguments)?;
    let mut query = outputs[0].clone();
    if precision == Precision::Hybrid {
        query = query.mul(&query.fill_like(balanced::OUTPUT_SCALE)?)?;
    }
    Ok(vec![
        query.convert_element_type(DataType::BF16)?.reshape([TOKENS, HEADS, SIZE])?,
        outputs[1].reshape([TOKENS, GROUPS, SIZE])?,
        outputs[2].reshape([TOKENS, GROUPS, SIZE])?,
    ])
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
    if precision == Precision::Hybrid {
        return hybrid_backward(inputs, saved, &roots[0]);
    }

    let (state, saved) = saved.split_at(if online { 3 } else { 0 });
    let (query, key) = if saved.is_empty() {
        let query = encode(&inputs[0], SIZE, precision != Precision::Mxfp8)?;
        let key = encode(&inputs[1], SIZE, precision != Precision::Mxfp8)?;
        (query, key)
    } else {
        let count = if precision == Precision::Mxfp8 { 2 } else { 3 };
        assert_eq!(saved.len(), 2 * count);
        let (query, key) = saved.split_at(count);
        (packed_inputs(query), packed_inputs(key))
    };

    let value = encode(&inputs[2], SIZE, precision == Precision::Nvfp4)?;
    let cotangent = encode(&inputs[3], SIZE, precision == Precision::Nvfp4)?;

    // Only NVFP4 uses the same visit width throughout. Fused backward needs no visit tables.
    let visits = if precision == Precision::Nvfp4 { &inputs[5..] } else { &inputs[7..] };
    let ends = inputs[4].reshape([1, TOKENS])?;
    let mut statistics = if let [output, maxima, normalizers] = state {
        // The rounded output gives an approximate correction. At a root the score derivative is exactly
        // zero. Mask that row in both contractions, even when its encoded value differs from the output.
        let projection = correction(&inputs[3], output)?;
        if visits.is_empty() {
            return fused_gradients(
                precision,
                inputs,
                &query,
                &key,
                &value,
                &cotangent,
                maxima,
                normalizers,
                projection,
                &roots[0],
            );
        }

        vec![maxima.add(&roots[0])?, normalizers.clone(), projection]
    } else {
        project(&query, &key, Some((&cotangent, &value)), &ends, &visits[..2], precision)?
    };

    let (forward, reverse) = visits[..4].split_at(2);
    let query_columns = encode(&inputs[0], precision.gradient_width(), precision == Precision::Nvfp4)?;
    let key_columns = encode(&inputs[1], precision.gradient_width(), precision == Precision::Nvfp4)?;
    let cotangent_columns = encode(&inputs[3], 64, precision == Precision::Nvfp4)?;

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
    use std::num::NonZeroUsize;

    use ryft::kernels::{KernelCompiler, KernelSchedule};
    use ryft::mosaic::kernels::gpu::{Compiler, Launch, Mma, Options};

    use super::*;

    #[test]
    fn test_attention() -> Result<(), Box<dyn Error>> {
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default().with_launch(Launch::new(192)?).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Match the packer outputs to the parameters used by both traversals. MXFP8 has no outer factor.
        for (width, nvfp4) in [(32, false), (64, false), (ROWS, false), (SIZE, false), (64, true), (SIZE, true)] {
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
        let check = |precision, definition: KernelDefinition<GpuOperation>| -> Result<(), Box<dyn Error>> {
            let kernel = definition.verify_with_limit(0)?;
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
            if precision != Precision::Nvfp4 {
                report.require_applied("product_pipeline")?;
            }
            assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());
            assert!(compiled.shared_memory_bytes() <= target.maximum_shared_memory_bytes());
            Ok(())
        };

        for precision in [Precision::Mxfp8, Precision::Nvfp4Fp8, Precision::Nvfp4] {
            check(precision, statistics_definition::<0>(precision)?)?;
            check(precision, statistics_definition::<1>(precision)?)?;
            check(precision, weighted_sum_definition::<1, 0>(precision)?)?;
            check(precision, weighted_sum_definition::<1, 1>(precision)?)?;
            check(precision, weighted_sum_definition::<MEMBERS, 1>(precision)?)?;
            check(precision, weighted_sum_definition::<MEMBERS, 0>(precision)?)?;
        }

        for precision in [Precision::Mxfp8, Precision::Nvfp4Fp8, Precision::Hybrid] {
            check(precision, online_definition(precision)?)?;
        }
        Ok(())
    }

    #[test]
    fn test_gradients_definition() -> Result<(), Box<dyn Error>> {
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let (options, schedule) = fused::configuration();
        for precision in [Precision::Mxfp8, Precision::Nvfp4Fp8, Precision::Hybrid] {
            let definition = gradients_definition(precision)?;
            let kernel = definition.verify_with_limit(0)?;
            kernel.compile(&Compiler, &target, &options, &schedule)?;
            Compiler.report(&kernel, &target, &options, &schedule).require_applied("product_pipeline")?;
        }
        Ok(())
    }
}
