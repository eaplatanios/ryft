//! Each program owns 128 output rows of one head. The forward and query gradient kernels visit key tiles. The key and
//! value gradient kernels visit query tiles. Tile indices select a subset of the rows to visit, and the subtree mask
//! handles branch boundaries inside those tiles. Each count covers one fixed-capacity window. U8 indices are relative
//! to each window. U32 indices cover the whole sequence in one window.

use ryft::{ArrayElement, kernel};

use super::MEMBERS;

/// Number of output rows per program.
pub(super) const ROWS: usize = 128;

/// A key can contribute from its own position up to the exclusive end of its subtree.
#[kernel(inline)]
pub(super) fn tree_mask<const QUERIES: usize, const KEYS: usize>(
    query_tile: &Array,
    key_tile: &Array,
    ends: &Array,
) -> Array {
    let query = (iota::<u32>(QUERIES) + query_tile * scalar::<u32>(QUERIES)).broadcast([QUERIES, KEYS], [0]);
    let key = (iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS)).broadcast([QUERIES, KEYS], [1]);
    select(key <= query, query, 4294967295u32) < ends.broadcast([QUERIES, KEYS], [1])
}

/// The key and value gradients own rows of keys, so their masks have the opposite orientation.
#[kernel(inline)]
pub(super) fn reverse_mask<const QUERIES: usize, const KEYS: usize>(
    query_tile: &Array,
    key_tile: &Array,
    ends: &Array,
) -> Array {
    let query = (iota::<u32>(QUERIES) + query_tile * scalar::<u32>(QUERIES)).broadcast([KEYS, QUERIES], [1]);
    let key = (iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS)).broadcast([KEYS, QUERIES], [0]);
    select(key <= query, query, 4294967295u32) < ends.broadcast([KEYS, QUERIES], [0])
}

/// Count the query tiles for every head sharing this tile of keys. Each token sees itself, so the union of the
/// subtrees covers every query from the first key up to the largest exclusive end, even across branches and padding.
#[kernel(inline)]
pub(super) fn query_visits<const WIDTH: usize, const MEMBERS: usize>(
    ends: &Array,
    key_tile: &Array,
    tiles: &Array,
) -> Array {
    let end = (ends.max([0]) + scalar::<u32>(WIDTH - 1)) / scalar::<u32>(WIDTH);
    let limit = end.maximum(key_tile).minimum(tiles);
    (limit - key_tile) * scalar::<u32>(MEMBERS)
}

/// Round the same probabilities and score cotangents for all three ordinary `FP8` updates. The inverse normalizer
/// includes the probability gain. The factor removes the gains on the two inputs to the gradient product. At roots
/// both the factor and the correction are zero, so the probability still contributes to the value gradient.
#[kernel(inline)]
pub(super) fn gradient_weights(
    scores: &Array,
    gradient: &Array,
    allowed: &Array,
    maximum: &Array,
    inverse_normalizer: &Array,
    factor: &Array,
    correction: &Array,
) -> (Array, Array) {
    let weights = select(allowed, (scores - maximum).exp() * inverse_normalizer, 0.0);
    let derivative = weights * (gradient * factor - correction);
    let score_cotangents = derivative.maximum(-448.0).minimum(448.0) as f8e4m3fn;
    let probabilities = weights.maximum(-448.0).minimum(448.0) as f8e4m3fn;
    (score_cotangents, probabilities)
}

/// Computes the online softmax and saves each row's maximum and normalizer for the backward pass.
#[kernel(
    inline_helpers(tree_mask),
    grid(tile = queries.shape()[0] / ROWS, group = queries.shape()[1] / (MEMBERS * SIZE), member = MEMBERS),
    requires = queries.shape()[0] % ROWS == 0 && queries.shape()[1] % (MEMBERS * SIZE) == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * MEMBERS == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && subtree_ends.shape()[0] == 1 && subtree_ends.shape()[1] == queries.shape()[0]
        && tiles.shape()[0] * ROWS == queries.shape()[0]
        && tile_counts.shape()[0] == tiles.shape()[0] && tile_counts.shape()[1] > 0
        && tiles.shape()[1] % tile_counts.shape()[1] == 0,
)]
pub(super) fn forward<Index: ArrayElement, const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = Index, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2)] tile_counts: &Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [ROWS, SIZE],
        index = [tile, group * MEMBERS + member],
    )]
    outputs: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / SIZE, queries.shape()[0]],
        block = [1, ROWS],
        index = [group * MEMBERS + member, tile],
    )]
    maxima: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / SIZE, queries.shape()[0]],
        block = [1, ROWS],
        index = [group * MEMBERS + member, tile],
    )]
    normalizers: &mut Array,
) {
    let query = queries.load();
    let slots = tiles.tiles([1, 1]).pad(0);
    let counts = tile_counts.tiles([1, 1]).pad(0);
    let end_tiles = subtree_ends.tiles([1, WIDTH]).pad(0);
    let key_tiles = keys.tiles([WIDTH, SIZE]).pad(0.0);
    let value_tiles = values.tiles([WIDTH, SIZE]).pad(0.0);
    let query_tile = tile as u32;

    // A finite minimum keeps the rescaling well-defined when the first tile has no visible keys for this row.
    // Mask the weights explicitly too, since subtracting equal minima would give an exponential of one.
    let mut maximum = full::<f32>([ROWS, 1], -3.4028235e38);

    // The sums are relative to a reference that follows the maximum only once it trails by more than 5.5. Most
    // iterations then leave the sums unscaled, and Mosaic GPU skips the round trip of the weighted sum through tensor
    // memory. The weights stay below 245, though the largest one is no longer exactly one before rounding to `BF16`.
    // `lead` is the exponential of the remaining difference, which converts the normalizer back for the saved
    // statistics. The loop computes it because the product pipeline of Mosaic GPU only accepts divisions of row
    // values after the loop.
    let mut reference = full::<f32>([ROWS, 1], -3.4028235e38);
    let mut lead = full::<f32>([ROWS, 1], 1.0);
    let mut normalizer = zeros::<f32>([ROWS, 1]);
    let mut weighted = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window * (tiles.shape()[1] / tile_counts.shape()[1]));
        let count = counts.load([query_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(tiles.shape()[1] / tile_counts.shape()[1])]
        while slot < count {
            let row = slots.load([query_tile, first + slot]).reshape([]);
            let key_tile = first + (row as u32);
            let key = key_tiles.load([key_tile, group as u32]);
            let value = value_tiles.load([key_tile, group as u32]);
            let ends = end_tiles.load([0u32, key_tile]).reshape([WIDTH]);
            let allowed = tree_mask::<ROWS, WIDTH>(query_tile, key_tile, ends);

            let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
            let next = maximum.maximum(scores.max_keep_dims([1]));
            let moved = select(next > reference + 5.5, next, reference);
            let weights = select(allowed, (scores - moved).exp(), 0.0);
            let decay = (reference - moved).exp();
            normalizer = normalizer * decay + weights.sum_keep_dims([1]);
            weighted = weighted * decay + (weights as bf16).dot::<f32>(value);
            lead = (next - moved).exp();
            maximum = next;
            reference = moved;
            slot += 1u32;
        }
    }

    outputs.store((weighted / normalizer) as bf16);
    maxima.store(maximum.reshape([1, ROWS]));
    normalizers.store((normalizer / lead).reshape([1, ROWS]));
}

/// Multiplies each score cotangent by its key and sums over the visible keys.
#[kernel(
    inline_helpers(tree_mask),
    grid(tile = queries.shape()[0] / ROWS, group = queries.shape()[1] / (MEMBERS * SIZE), member = MEMBERS),
    requires = queries.shape()[0] % ROWS == 0 && queries.shape()[1] % (MEMBERS * SIZE) == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * MEMBERS == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && subtree_ends.shape()[0] == 1 && subtree_ends.shape()[1] == queries.shape()[0]
        && tiles.shape()[0] * ROWS == queries.shape()[0]
        && tile_counts.shape()[0] == tiles.shape()[0] && tile_counts.shape()[1] > 0
        && tiles.shape()[1] % tile_counts.shape()[1] == 0,
)]
pub(super) fn query_gradients<Index: ArrayElement, const WIDTH: usize, const SIZE: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    cotangents: &Array,
    #[input(data_type = F32, rank = 2, block = [1, ROWS], index = [group * MEMBERS + member, tile])] maxima: &Array,
    #[input(data_type = F32, rank = 2, block = [1, ROWS], index = [group * MEMBERS + member, tile])]
    normalizers: &Array,
    #[input(data_type = F32, rank = 2, block = [1, ROWS], index = [group * MEMBERS + member, tile])]
    projections: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = Index, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2)] tile_counts: &Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [ROWS, SIZE],
        index = [tile, group * MEMBERS + member],
    )]
    gradients: &mut Array,
) {
    let query = queries.load();
    let cotangent = cotangents.load();
    let maximum = maxima.load().reshape([ROWS, 1]);
    let normalizer = normalizers.load().reshape([ROWS, 1]);
    let projection = projections.load().reshape([ROWS, 1]);
    let slots = tiles.tiles([1, 1]).pad(0);
    let counts = tile_counts.tiles([1, 1]).pad(0);
    let end_tiles = subtree_ends.tiles([1, WIDTH]).pad(0);
    let key_tiles = keys.tiles([WIDTH, SIZE]).pad(0.0);
    let value_tiles = values.tiles([WIDTH, SIZE]).pad(0.0);
    let query_tile = tile as u32;

    let mut gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window * (tiles.shape()[1] / tile_counts.shape()[1]));
        let count = counts.load([query_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(tiles.shape()[1] / tile_counts.shape()[1])]
        #[pipeline(stages = STAGES)]
        while slot < count {
            let row = slots.load([query_tile, first + slot]).reshape([]);
            let key_tile = first + (row as u32);
            let key = key_tiles.load([key_tile, group as u32]);
            let value = value_tiles.load([key_tile, group as u32]);
            let ends = end_tiles.load([0u32, key_tile]).reshape([WIDTH]);
            let allowed = tree_mask::<ROWS, WIDTH>(query_tile, key_tile, ends);

            let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
            let weights = select(allowed, (scores - maximum).exp() / normalizer, 0.0);
            let score_cotangents = weights * (cotangent.dot::<f32>(value.transpose([1, 0])) - projection);
            gradient += (score_cotangents as bf16).dot::<f32>(key);
            slot += 1u32;
        }
    }

    gradients.store(gradient as bf16);
}

/// Accumulates each key's score cotangents times the corresponding queries, with one partial sum per head.
#[kernel(
    inline_helpers(reverse_mask),
    grid(tile = keys.shape()[0] / ROWS, group = keys.shape()[1] / SIZE, member = MEMBERS),
    requires = keys.shape()[0] % ROWS == 0 && keys.shape()[1] % SIZE == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == keys.shape()[1] * MEMBERS && maxima.shape()[1] == keys.shape()[0]
        && normalizers.shape()[0] == maxima.shape()[0] && normalizers.shape()[1] == maxima.shape()[1]
        && projections.shape()[0] == maxima.shape()[0] && projections.shape()[1] == maxima.shape()[1]
        && tiles.shape()[0] * ROWS == keys.shape()[0]
        && tile_counts.shape()[0] == tiles.shape()[0] && tile_counts.shape()[1] > 0
        && tiles.shape()[1] % tile_counts.shape()[1] == 0,
)]
pub(super) fn key_gradients<Index: ArrayElement, const WIDTH: usize, const SIZE: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] values: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[input(data_type = Index, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2)] tile_counts: &Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1] * MEMBERS],
        block = [ROWS, SIZE],
        index = [tile, group * MEMBERS + member],
    )]
    key_gradients: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    let ends = subtree_ends.load();
    let slots = tiles.tiles([1, 1]).pad(0);
    let counts = tile_counts.tiles([1, 1]).pad(0);
    let query_tiles = queries.tiles([WIDTH, SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([WIDTH, SIZE]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, WIDTH]).pad(1.0);
    let projection_tiles = projections.tiles([1, WIDTH]).pad(0.0);
    let key_tile = tile as u32;
    let head = (group as u32) * scalar::<u32>(MEMBERS) + (member as u32);

    let mut key_gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window * (tiles.shape()[1] / tile_counts.shape()[1]));
        let count = counts.load([key_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(tiles.shape()[1] / tile_counts.shape()[1])]
        #[pipeline(stages = STAGES)]
        while slot < count {
            let row = slots.load([key_tile, first + slot]).reshape([]);
            let query_tile = first + (row as u32);
            let query = query_tiles.load([query_tile, head]);
            let cotangent = cotangent_tiles.load([query_tile, head]);
            let maximum = maximum_tiles.load([head, query_tile]);
            let normalizer = normalizer_tiles.load([head, query_tile]);
            let projection = projection_tiles.load([head, query_tile]);
            let allowed = reverse_mask::<WIDTH, ROWS>(query_tile, key_tile, ends);

            let scores = select(allowed, key.dot::<f32>(query.transpose([1, 0])), -3.4028235e38);
            let weights = select(allowed, (scores - maximum).exp() / normalizer, 0.0);
            let score_cotangents = weights * (value.dot::<f32>(cotangent.transpose([1, 0])) - projection);
            key_gradient += (score_cotangents as bf16).dot::<f32>(query);
            slot += 1u32;
        }
    }

    key_gradients.store(key_gradient as bf16);
}

/// Accumulates output cotangents weighted by the normalized probabilities, with one partial sum per head.
#[kernel(
    inline_helpers(reverse_mask),
    grid(tile = keys.shape()[0] / ROWS, group = keys.shape()[1] / SIZE, member = MEMBERS),
    requires = keys.shape()[0] % ROWS == 0 && keys.shape()[1] % SIZE == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == keys.shape()[1] * MEMBERS && maxima.shape()[1] == keys.shape()[0]
        && normalizers.shape()[0] == maxima.shape()[0] && normalizers.shape()[1] == maxima.shape()[1]
        && tiles.shape()[0] * ROWS == keys.shape()[0]
        && tile_counts.shape()[0] == tiles.shape()[0] && tile_counts.shape()[1] > 0
        && tiles.shape()[1] % tile_counts.shape()[1] == 0,
)]
pub(super) fn value_gradients<Index: ArrayElement, const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[input(data_type = Index, rank = 2)] tiles: &Array,
    #[input(data_type = U32, rank = 2)] tile_counts: &Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1] * MEMBERS],
        block = [ROWS, SIZE],
        index = [tile, group * MEMBERS + member],
    )]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let ends = subtree_ends.load();
    let slots = tiles.tiles([1, 1]).pad(0);
    let counts = tile_counts.tiles([1, 1]).pad(0);
    let query_tiles = queries.tiles([WIDTH, SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([WIDTH, SIZE]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, WIDTH]).pad(1.0);
    let key_tile = tile as u32;
    let head = (group as u32) * scalar::<u32>(MEMBERS) + (member as u32);

    let mut value_gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window * (tiles.shape()[1] / tile_counts.shape()[1]));
        let count = counts.load([key_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(tiles.shape()[1] / tile_counts.shape()[1])]
        while slot < count {
            let row = slots.load([key_tile, first + slot]).reshape([]);
            let query_tile = first + (row as u32);
            let query = query_tiles.load([query_tile, head]);
            let cotangent = cotangent_tiles.load([query_tile, head]);
            let maximum = maximum_tiles.load([head, query_tile]);
            let normalizer = normalizer_tiles.load([head, query_tile]);
            let allowed = reverse_mask::<WIDTH, ROWS>(query_tile, key_tile, ends);

            let scores = select(allowed, key.dot::<f32>(query.transpose([1, 0])), -3.4028235e38);
            let weights = select(allowed, (scores - maximum).exp() / normalizer, 0.0);
            value_gradient += (weights as bf16).dot::<f32>(cotangent);
            slot += 1u32;
        }
    }

    value_gradients.store(value_gradient as bf16);
}
