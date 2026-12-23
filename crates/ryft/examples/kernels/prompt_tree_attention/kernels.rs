//! The forward and query gradient kernels visit key tiles. The key and value gradient kernels visit query tiles.
//! Each program owns 128 output rows of one head. Tile indices select a subset of the rows to visit, and the
//! subtree mask handles branch boundaries inside those tiles.

use ryft::kernel;

use super::MEMBERS;

/// Number of output rows per program.
pub(super) const ROWS: usize = 128;

/// Number of tiles that an unsigned byte can address in one window.
pub(super) const WINDOW_TILES: usize = 256;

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

/// Restores a matrix from one row of cells, each containing eight channels of eight consecutive tokens.
#[kernel(inline)]
fn token_tile<const WIDTH: usize, const SIZE: usize>(row: &Array) -> Array {
    row.reshape([SIZE / 8, WIDTH / 8, 8, 8]).transpose([1, 2, 0, 3]).reshape([WIDTH, SIZE])
}

/// Computes the online softmax and saves each row's maximum and normalizer for the backward pass.
#[kernel(
    inline_helpers(tree_mask, token_tile),
    grid(tile = queries.shape()[0] / ROWS, group = queries.shape()[1] / (MEMBERS * SIZE), member = MEMBERS),
    requires = queries.shape()[0] % ROWS == 0 && queries.shape()[1] % (MEMBERS * SIZE) == 0
        && keys.shape()[0] * WIDTH * MEMBERS * SIZE == queries.shape()[0] * queries.shape()[1]
        && keys.shape()[1] == WIDTH * SIZE && values.shape()[0] == keys.shape()[0] && values.shape()[1] == WIDTH * SIZE
        && subtree_ends.shape()[0] == 1 && subtree_ends.shape()[1] == queries.shape()[0]
        && tiles.shape()[0] * ROWS == queries.shape()[0]
        && tiles.shape()[1] == tile_counts.shape()[1] * WINDOW_TILES && tile_counts.shape()[0] == tiles.shape()[0],
)]
pub(super) fn forward<const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = U8, rank = 2)] tiles: &Array,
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
    let key_tiles = keys.tiles([1, WIDTH * SIZE]).pad(0.0);
    let value_tiles = values.tiles([1, WIDTH * SIZE]).pad(0.0);
    let query_tile = tile as u32;
    let first_row = (group as u32) * scalar::<u32>(queries.shape()[0] / WIDTH);

    // A finite minimum keeps the rescaling well-defined when the first tile has no visible keys for this row.
    // Mask the weights explicitly too, since subtracting equal minima would give an exponential of one.
    let mut maximum = full::<f32>([ROWS, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([ROWS, 1]);
    let mut weighted = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window) * scalar::<u32>(WINDOW_TILES);
        let count = counts.load([query_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(WINDOW_TILES)]
        while slot < count {
            let row = slots.load([query_tile, first + slot]).reshape([]);
            let key_tile = first + (row as u32);
            let key = token_tile::<WIDTH, SIZE>(key_tiles.load([first_row + key_tile, 0u32]));
            let value = token_tile::<WIDTH, SIZE>(value_tiles.load([first_row + key_tile, 0u32]));
            let ends = end_tiles.load([0u32, key_tile]).reshape([WIDTH]);
            let allowed = tree_mask::<ROWS, WIDTH>(query_tile, key_tile, ends);

            let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
            let next = maximum.maximum(scores.max_keep_dims([1]));
            let weights = select(allowed, (scores - next).exp(), 0.0);
            let decay = (maximum - next).exp();
            normalizer = normalizer * decay + weights.sum_keep_dims([1]);
            weighted = weighted * decay + (weights as bf16).dot::<f32>(value);
            maximum = next;
            slot += 1u32;
        }
    }

    outputs.store((weighted / normalizer) as bf16);
    maxima.store(maximum.reshape([1, ROWS]));
    normalizers.store(normalizer.reshape([1, ROWS]));
}

/// Multiplies each score cotangent by its key and sums over the visible keys.
#[kernel(
    inline_helpers(tree_mask, token_tile),
    grid(tile = queries.shape()[0] / ROWS, group = queries.shape()[1] / (MEMBERS * SIZE), member = MEMBERS),
    requires = queries.shape()[0] % ROWS == 0 && queries.shape()[1] % (MEMBERS * SIZE) == 0
        && keys.shape()[0] * WIDTH * MEMBERS * SIZE == queries.shape()[0] * queries.shape()[1]
        && keys.shape()[1] == WIDTH * SIZE && values.shape()[0] == keys.shape()[0] && values.shape()[1] == WIDTH * SIZE
        && subtree_ends.shape()[0] == 1 && subtree_ends.shape()[1] == queries.shape()[0]
        && tiles.shape()[0] * ROWS == queries.shape()[0]
        && tiles.shape()[1] == tile_counts.shape()[1] * WINDOW_TILES && tile_counts.shape()[0] == tiles.shape()[0],
)]
pub(super) fn query_gradients<const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group * MEMBERS + member])]
    cotangents: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [tile, group * MEMBERS + member])] maxima: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [tile, group * MEMBERS + member])]
    normalizers: &Array,
    #[input(data_type = F32, rank = 2, block = [ROWS, 1], index = [tile, group * MEMBERS + member])]
    projections: &Array,
    #[input(data_type = U32, rank = 2)] subtree_ends: &Array,
    #[input(data_type = U8, rank = 2)] tiles: &Array,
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
    let maximum = maxima.load();
    let normalizer = normalizers.load();
    let projection = projections.load();
    let slots = tiles.tiles([1, 1]).pad(0);
    let counts = tile_counts.tiles([1, 1]).pad(0);
    let end_tiles = subtree_ends.tiles([1, WIDTH]).pad(0);
    let key_tiles = keys.tiles([1, WIDTH * SIZE]).pad(0.0);
    let value_tiles = values.tiles([1, WIDTH * SIZE]).pad(0.0);
    let query_tile = tile as u32;
    let first_row = (group as u32) * scalar::<u32>(queries.shape()[0] / WIDTH);

    let mut gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window) * scalar::<u32>(WINDOW_TILES);
        let count = counts.load([query_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(WINDOW_TILES)]
        #[pipeline(stages = 4)]
        while slot < count {
            let row = slots.load([query_tile, first + slot]).reshape([]);
            let key_tile = first + (row as u32);
            let key = token_tile::<WIDTH, SIZE>(key_tiles.load([first_row + key_tile, 0u32]));
            let value = token_tile::<WIDTH, SIZE>(value_tiles.load([first_row + key_tile, 0u32]));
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
    inline_helpers(reverse_mask, token_tile),
    grid(tile = keys.shape()[0] / ROWS, group = keys.shape()[1] / SIZE, member = MEMBERS),
    requires = keys.shape()[0] % ROWS == 0 && keys.shape()[1] % SIZE == 0
        && queries.shape()[0] * WIDTH * SIZE == keys.shape()[0] * keys.shape()[1] * MEMBERS
        && queries.shape()[1] == WIDTH * SIZE && cotangents.shape()[0] == queries.shape()[0]
        && cotangents.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == keys.shape()[1] * MEMBERS && maxima.shape()[1] == keys.shape()[0]
        && normalizers.shape()[0] == maxima.shape()[0] && normalizers.shape()[1] == maxima.shape()[1]
        && projections.shape()[0] == maxima.shape()[0] && projections.shape()[1] == maxima.shape()[1]
        && tiles.shape()[0] * ROWS == keys.shape()[0]
        && tiles.shape()[1] == tile_counts.shape()[1] * WINDOW_TILES && tile_counts.shape()[0] == tiles.shape()[0],
)]
pub(super) fn key_gradients<const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] values: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[input(data_type = U8, rank = 2)] tiles: &Array,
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
    let query_tiles = queries.tiles([1, WIDTH * SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([1, WIDTH * SIZE]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, WIDTH]).pad(1.0);
    let projection_tiles = projections.tiles([1, WIDTH]).pad(0.0);
    let key_tile = tile as u32;
    let head = (group as u32) * scalar::<u32>(MEMBERS) + (member as u32);
    let first_row = head * scalar::<u32>(keys.shape()[0] / WIDTH);

    let mut key_gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window) * scalar::<u32>(WINDOW_TILES);
        let count = counts.load([key_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(WINDOW_TILES)]
        #[pipeline(stages = 4)]
        while slot < count {
            let row = slots.load([key_tile, first + slot]).reshape([]);
            let query_tile = first + (row as u32);
            let query = token_tile::<WIDTH, SIZE>(query_tiles.load([first_row + query_tile, 0u32]));
            let cotangent = token_tile::<WIDTH, SIZE>(cotangent_tiles.load([first_row + query_tile, 0u32]));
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
    inline_helpers(reverse_mask, token_tile),
    grid(tile = keys.shape()[0] / ROWS, group = keys.shape()[1] / SIZE, member = MEMBERS),
    requires = keys.shape()[0] % ROWS == 0 && keys.shape()[1] % SIZE == 0
        && queries.shape()[0] * WIDTH * SIZE == keys.shape()[0] * keys.shape()[1] * MEMBERS
        && queries.shape()[1] == WIDTH * SIZE && cotangents.shape()[0] == queries.shape()[0]
        && cotangents.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == keys.shape()[1] * MEMBERS && maxima.shape()[1] == keys.shape()[0]
        && normalizers.shape()[0] == maxima.shape()[0] && normalizers.shape()[1] == maxima.shape()[1]
        && tiles.shape()[0] * ROWS == keys.shape()[0]
        && tiles.shape()[1] == tile_counts.shape()[1] * WINDOW_TILES && tile_counts.shape()[0] == tiles.shape()[0],
)]
pub(super) fn value_gradients<const WIDTH: usize, const SIZE: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [ROWS, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = U32, rank = 1, block = [ROWS], index = [tile])] subtree_ends: &Array,
    #[input(data_type = U8, rank = 2)] tiles: &Array,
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
    let query_tiles = queries.tiles([1, WIDTH * SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([1, WIDTH * SIZE]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, WIDTH]).pad(1.0);
    let key_tile = tile as u32;
    let head = (group as u32) * scalar::<u32>(MEMBERS) + (member as u32);
    let first_row = head * scalar::<u32>(keys.shape()[0] / WIDTH);

    let mut value_gradient = zeros::<f32>([ROWS, SIZE]);

    #[unroll]
    for window in 0..tile_counts.shape()[1] {
        let first = scalar::<u32>(window) * scalar::<u32>(WINDOW_TILES);
        let count = counts.load([key_tile, scalar::<u32>(window)]).reshape([]);
        let mut slot = 0u32;

        #[bound(WINDOW_TILES)]
        while slot < count {
            let row = slots.load([key_tile, first + slot]).reshape([]);
            let query_tile = first + (row as u32);
            let query = token_tile::<WIDTH, SIZE>(query_tiles.load([first_row + query_tile, 0u32]));
            let cotangent = token_tile::<WIDTH, SIZE>(cotangent_tiles.load([first_row + query_tile, 0u32]));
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
