//! The same forward pass supplies both implementations with its log normalizer and rounded output. The backward kernel
//! chooses the tile pullback at trace time. Its five products may therefore appear in different orders. Both produce
//! the same packed gradient layouts.

// The kernel macro requires a literal for LOG2_E and generates one argument per GPU buffer.
#![allow(clippy::approx_constant, clippy::too_many_arguments)]

use std::error::Error;

use ryft::kernels::{KernelDefinition, KernelOperation};
use ryft::{
    Array, ArrayIrType, ArrayIrValue, ArrayType, CapturePlacementContext, ConvertElementType, DataType, Div, NamedAxes,
    OneLike, ProgramError, ProjectedValue, Reshape, StagingContext, Tracer, Transpose, Typed, ValueProjection,
    differentiate_at, kernel,
};

type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Source of the five products in the backward loop.
#[derive(Copy, Clone, Debug)]
pub(super) enum Backward {
    /// Write the matrix products and cotangents directly.
    Explicit,

    /// Inline the pullback with the saved forward outputs.
    Derived,
}

/// Compute all query heads of one key/value head together. Each token occupies MEMBERS consecutive matrix rows. The
/// stores use the original token-major matrix and head-major statistics, including between groups.
#[kernel(
    grid(
        section = keys.shape()[1] / (CHANNELS * HEADS),
        tile = queries.shape()[0] / TOKENS,
        group = HEADS,
    ),
    requires = RECIPROCAL <= 1 && HEADS > 0 && MEMBERS > 0 && TOKENS > 0 && KEYS > 0 && KEYS % TOKENS == 0
        && queries.shape()[0] % KEYS == 0 && keys.shape()[1] % (CHANNELS * HEADS) == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * MEMBERS == queries.shape()[1]
        && values.shape()[0] == queries.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn paired<
    const KEYS: usize,
    const TOKENS: usize,
    const CHANNELS: usize,
    const MEMBERS: usize,
    const HEADS: usize,
    const RECIPROCAL: usize,
>(
    #[input(
        data_type = BF16,
        rank = 2,
        block = [TOKENS, MEMBERS * CHANNELS],
        index = [queries.shape()[0] / TOKENS - (tile + 1), section * HEADS + group],
    )]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / CHANNELS, queries.shape()[0]],
        block = [MEMBERS, TOKENS],
        index = [section * HEADS + group, queries.shape()[0] / TOKENS - (tile + 1)],
    )]
    log_sums: &mut Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [TOKENS, MEMBERS * CHANNELS],
        index = [queries.shape()[0] / TOKENS - (tile + 1), section * HEADS + group],
    )]
    outputs: &mut Array,
) {
    let query = queries.load().reshape([TOKENS * MEMBERS, CHANNELS]);
    let key_tiles = keys.tiles([KEYS, CHANNELS]).pad(0.0);
    let value_tiles = values.tiles([KEYS, CHANNELS]).pad(0.0);
    let head = (section as u32) * scalar::<u32>(HEADS) + group as u32;
    let query_tile = scalar::<u32>(queries.shape()[0] / TOKENS) - (tile as u32 + 1u32);
    let count = query_tile / scalar::<u32>(KEYS / TOKENS) + 1u32;

    let mut shift = full::<f32>([TOKENS * MEMBERS, 1], -3.4028235e38);
    let mut numerator = zeros::<f32>([TOKENS * MEMBERS, CHANNELS]);
    let mut denominator = zeros::<f32>([TOKENS * MEMBERS, 1]);
    let mut visit = 0u32;

    #[bound(keys.shape()[0] / KEYS)]
    while visit < count {
        let key_tile = count - 1u32 - visit;
        let key = key_tiles.load([key_tile, head]);
        let value = value_tiles.load([key_tile, head]);
        let rows = iota::<u32>(TOKENS * MEMBERS) / scalar::<u32>(MEMBERS) + query_tile * scalar::<u32>(TOKENS);
        let columns = iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS);
        let allowed = columns.broadcast([TOKENS * MEMBERS, KEYS], [1]) <= rows.broadcast([TOKENS * MEMBERS, KEYS], [0]);
        let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
        let candidate = shift.maximum(scores.max_keep_dims([1]));
        let next = select((shift - candidate) * 1.442695f32 >= -8.0f32, shift, candidate);
        let decay = (shift - next).exp();
        let weight = select(allowed, (scores - next).exp(), 0.0);

        numerator = numerator * decay + (weight as bf16).dot::<f32>(value);
        denominator = denominator * decay + weight.sum_keep_dims([1]);
        shift = next;
        visit += 1u32;
    }

    let log_sum = shift + denominator.log();
    log_sums.store(log_sum.reshape([TOKENS, MEMBERS]).transpose([1, 0]));
    // Multiplying by a rounded reciprocal can change the result. Make it a program choice.
    #[specialize]
    let normalized = if RECIPROCAL == 1 { numerator * (1.0f32 / denominator) } else { numerator / denominator };
    outputs.store((normalized as bf16).reshape([TOKENS, MEMBERS * CHANNELS]));
}

/// Evaluates the masked probabilities using the saved shift.
#[kernel(inline)]
fn weights(query: &Array, key: &Array, shift: &Array, mask: &Array) -> Array {
    let product = key.dot::<f32>(query, contracting = ([1], [1]), cotangent = bf16);
    // Mask the saved shift so the score pullback only needs the saved probability. For finite products, subtracting
    // positive infinity gives zero weight even at the largest finite score.
    let infinity = 1.0f32 / 0.0f32;
    (product - select(mask, shift, infinity)).exp()
}

/// Multiplies the weights by the values and rounds the output for the pullback.
#[kernel(inline)]
fn apply_weights(weight: &Array, value: &Array) -> Array {
    // A `BF16` result lets the pullback consume the rounded seed directly. The forward loop sums in `F32`.
    weight.dot::<f32>(value, contracting = ([0], [0]), cotangent = bf16) as bf16
}

/// Save the probabilities so that the two pullbacks use the same score product.
#[kernel]
fn probabilities(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = F32, rank = 2)] log_sums: &Array,
    #[input(data_type = Boolean, rank = 2)] mask: &Array,
    #[output(data_type = F32, shape = [keys.shape()[0], queries.shape()[0]])] probability: &mut Array,
    #[output(data_type = F32, shape = [1, queries.shape()[0]])] mass: &mut Array,
) {
    let weight = weights(queries.load(), keys.load(), log_sums.load(), mask.load());
    probability.store(weight);
    mass.store(weight.sum_keep_dims([0]));
}

/// Writes the weighted value product used to differentiate the numerator.
#[kernel]
fn weighted_values(
    #[input(data_type = BF16, rank = 2)] probability: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(data_type = BF16, shape = [probability.shape()[1], values.shape()[1]])] numerator: &mut Array,
) {
    numerator.store(apply_weights(probability.load(), values.load()));
}

/// This runs once while tracing the loop body. Each iteration evaluates the inlined operations on its own tiles.
fn gradients<C>(
    query: &Tile<C>,
    key: &Tile<C>,
    value: &Tile<C>,
    maximum: &Tile<C>,
    mask: &Tile<C>,
    numerator_cotangent: &Tile<C>,
    denominator_cotangent: &Tile<C>,
) -> Result<(Tile<C>, Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>
        + NamedAxes
        + CapturePlacementContext,
{
    let probability = weights(query, key, maximum, mask)?;
    let rounded = probability.convert_element_type(DataType::BF16)?;
    let product = weighted_values::definition(&rounded.r#type(), &value.r#type()).map_err(ProgramError::custom)?;
    let verified = product.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback(&[0, 1], &[0]).map_err(ProgramError::custom)?;
    let inputs = [&rounded, value, numerator_cotangent].map(|tile| tile.value().clone());
    let outputs = pullback.inline_for_accumulation(query.value().context(), &inputs)?;
    let [dp, dv] = outputs.try_into().unwrap_or_else(|_| unreachable!());

    // Keep the product accumulator in `F32` until the mass cotangent has been added and the exponential differentiated.
    // The two remaining products still round their inputs to `BF16`.
    let scores = probabilities::definition(&query.r#type(), &key.r#type(), &maximum.r#type(), &mask.r#type())
        .map_err(ProgramError::custom)?;
    let verified = scores.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback_with_saved_outputs(&[0, 1], &[0, 1], &[0]).map_err(ProgramError::custom)?;
    let inputs = [
        query.value().clone(),
        key.value().clone(),
        maximum.value().clone(),
        mask.value().clone(),
        probability.value().clone(),
        dp,
        denominator_cotangent.value().clone(),
    ];
    let outputs = pullback.inline_for_accumulation(query.value().context(), &inputs)?;
    let [dq, dk] = outputs.try_into().unwrap_or_else(|_| unreachable!());
    Ok((dq.into_projected()?, dk.into_projected()?, dv.into_projected()?))
}

/// Convert the physical gradient tile back to token-major, head-major order. The query rows within a tile are split by
/// block rank. Consecutive lanes write four channels each into the same stripe.
fn unpack_queries<V: Reshape + Transpose>(
    x: &V,
    [tokens, heads, channels]: [usize; 3],
    pack: usize,
    queries: usize,
) -> Result<V, ProgramError> {
    let rows = if queries.is_multiple_of(2) && channels.is_multiple_of(8) {
        x.reshape([heads * tokens / queries, 2, channels / 8, 2, queries / 2, 4])?
            .transpose([0, 1, 4, 3, 2, 5])?
            .reshape([heads / pack, tokens, pack, channels])?
    } else {
        x.reshape([heads / pack, tokens, pack, channels])?
    };
    rows.transpose([1, 0, 2, 3])?.reshape([tokens, heads * channels])
}

/// A program owns one subgroup and 128 packed query rows. Each rank wrote 64 rows of four-channel stripes. Undo the
/// stripe permutation before merging PACK neighboring heads into one token row.
#[kernel(
    grid(subgroup = HEADS / PACK, tile = TOKENS / (128 / PACK)),
    requires = (PACK == 1 || PACK == 2) && HEADS > 0 && HEADS % PACK == 0
        && TOKENS > 0 && TOKENS % (128 / PACK) == 0
        && stripes.shape()[0] == HEADS * TOKENS && stripes.shape()[1] == 128,
)]
fn query_rows<const TOKENS: usize, const HEADS: usize, const PACK: usize>(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [subgroup * (TOKENS / (128 / PACK)) + tile, 0],
    )]
    stripes: &Array,
    #[output(
        data_type = BF16,
        shape = [TOKENS, HEADS * 128],
        block = [128 / PACK, PACK * 128],
        index = [tile, subgroup],
    )]
    output: &mut Array,
) {
    let rows = stripes
        .load()
        .reshape([2, 16, 2, 64, 4])
        .transpose([0, 3, 2, 1, 4])
        .reshape([128 / PACK, PACK * 128]);
    output.store(rows as bf16);
}

/// Builds the query gradient store for the head packing used at this sequence length.
pub(super) fn unpack_definition(tokens: usize) -> Result<KernelDefinition, Box<dyn Error>> {
    let build = match tokens {
        2048 => query_rows::definition::<2048, 32, 2>,
        8192 => query_rows::definition::<8192, 32, 2>,
        32768 => query_rows::definition::<32768, 32, 1>,
        _ => return Err("expected a sequence length of 2048, 8192 or 32768".into()),
    };
    Ok(build(&ArrayType::new_static(DataType::F32, [32 * tokens, 128]))?)
}

/// Fold each token's consecutive head pairs into their destination rows. Keep the preceding row reduction contiguous,
/// with one independent scalar per output.
#[cfg(test)]
#[kernel(
    grid(tile = TOKENS / 32),
    requires = TOKENS > 0 && TOKENS % 32 == 0 && totals.shape()[0] == TOKENS && totals.shape()[1] == 32,
)]
fn packed_totals<const TOKENS: usize>(
    #[input(data_type = F32, rank = 2, block = [32, 32], index = [tile, 0])] totals: &Array,
    #[output(data_type = F32, shape = [16, 2 * TOKENS], block = [16, 64], index = [0, tile])] output: &mut Array,
) {
    output.store(totals.load().reshape([32, 16, 2]).transpose([1, 0, 2]).reshape([16, 64]));
}

/// Reorders per-token statistics to match the query heads packed into each backward tile.
fn pack_stats<V: Reshape + Transpose>(x: &V, [tokens, heads, _]: [usize; 3], pack: usize) -> Result<V, ProgramError> {
    if pack == 1 {
        return x.reshape([heads, tokens]);
    }
    x.reshape([heads / pack, pack, tokens])?
        .transpose([0, 2, 1])?
        .reshape([heads / pack, tokens * pack])
}

/// Undo the stripes of four channels written by a rank's rows, then return to token-major order.
fn unpack_fixed<V: Reshape + Transpose>(
    x: &V,
    [tokens, heads, channels]: [usize; 3],
    members: usize,
    keys: usize,
) -> Result<V, ProgramError> {
    let groups = heads / members;
    let rows = if keys.is_multiple_of(2) && channels.is_multiple_of(4) {
        x.reshape([groups * tokens / keys, 2, channels / 4, keys / 2, 4])?
            .transpose([0, 1, 3, 2, 4])?
            .reshape([groups, tokens, channels])?
    } else {
        x.reshape([groups, tokens, channels])?
    };
    rows.transpose([1, 0, 2])?.reshape([tokens, groups * channels])
}

/// Each cluster owns a key tile and PACK adjacent heads. All subgroups add to the same `F32` gradients of the two fixed
/// operands. They also contribute to each dQ tile in their causal suffix. Set DERIVED to one to obtain the five
/// products from the normalized pullback.
#[kernel(
    grid(group = keys.shape()[1] / CHANNELS, subgroup = MEMBERS / PACK, tile = keys.shape()[0] / KEYS),
    requires = QUERIES > 0 && KEYS > 0 && CHANNELS > 0 && PACK > 0
        && MEMBERS > 0 && MEMBERS % PACK == 0 && DERIVED <= 1 && BASE_TWO <= 1
        && QUERIES % PACK == 0 && (KEYS * PACK) % QUERIES == 0
        && keys.shape()[0] % KEYS == 0 && keys.shape()[1] % CHANNELS == 0
        && queries.shape()[0] % (QUERIES / PACK) == 0 && queries.shape()[0] == keys.shape()[0]
        && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && queries.shape()[0] <= 4294967295 / PACK && queries.shape()[1] / CHANNELS / PACK <= 4294967295
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && maxima.shape()[0] == queries.shape()[1] / CHANNELS / PACK && maxima.shape()[1] == queries.shape()[0] * PACK
        && numerator_cotangents.shape()[0] == queries.shape()[0]
        && numerator_cotangents.shape()[1] == queries.shape()[1]
        && denominator_cotangents.shape()[0] == maxima.shape()[0]
        && denominator_cotangents.shape()[1] == maxima.shape()[1]
        && query_gradients.shape()[0] == maxima.shape()[0] * maxima.shape()[1]
        && query_gradients.shape()[1] == CHANNELS && query_gradients.shape()[0] / QUERIES <= 4294967295
        && key_gradients.shape()[0] == (keys.shape()[1] / CHANNELS) * keys.shape()[0]
        && key_gradients.shape()[1] == CHANNELS && key_gradients.shape()[0] / KEYS <= 4294967295
        && value_gradients.shape()[0] == key_gradients.shape()[0] && value_gradients.shape()[1] == CHANNELS,
)]
fn packed_backward<
    const QUERIES: usize,
    const KEYS: usize,
    const CHANNELS: usize,
    const MEMBERS: usize,
    const PACK: usize,
    const DERIVED: usize,
    const BASE_TWO: usize,
>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [KEYS, CHANNELS], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [KEYS, CHANNELS], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = BF16, rank = 2)] numerator_cotangents: &Array,
    #[input(data_type = F32, rank = 2)] denominator_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[inout(data_type = F32, rank = 2)] key_gradients: &mut Array,
    #[inout(data_type = F32, rank = 2)] value_gradients: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    // A physical row contains PACK neighboring heads. Reshaping just the loaded tile gives one row per head without
    // transposing either input before the loop.
    let query_tiles = queries.tiles([QUERIES / PACK, CHANNELS * PACK]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, QUERIES]).pad(0.0);
    let numerator_tiles = numerator_cotangents.tiles([QUERIES / PACK, CHANNELS * PACK]).pad(0.0);
    let denominator_tiles = denominator_cotangents.tiles([1, QUERIES]).pad(0.0);
    let updates = query_gradients.tiles([QUERIES, CHANNELS]);

    let mut key_gradient = zeros::<f32>([KEYS, CHANNELS]);
    let mut value_gradient = zeros::<f32>([KEYS, CHANNELS]);
    let key_tile = tile as u32;
    let key_updates = key_gradients.tiles([KEYS, CHANNELS]);
    let value_updates = value_gradients.tiles([KEYS, CHANNELS]);
    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / KEYS) + key_tile;
    let query_head = (group as u32) * scalar::<u32>(MEMBERS / PACK) + (subgroup as u32);
    // Only key tiles at or before the query token can contribute. Start at the diagonal, then visit successively later
    // query tiles. A tile boundary never divides a token's packed query heads.
    let tiles = scalar::<u32>(queries.shape()[0] / (QUERIES / PACK));
    let diagonal = key_tile * scalar::<u32>(KEYS * PACK / QUERIES);
    let count = tiles - diagonal;

    let mut visit = 0u32;
    #[bound(queries.shape()[0] / (QUERIES / PACK))]
    while visit < count {
        let query_tile = diagonal + visit;
        let raw_query = query_tiles.load([query_tile, query_head]);
        #[specialize]
        let query = if PACK == 1 { raw_query } else { raw_query.reshape([QUERIES, CHANNELS]) };
        let statistic = maximum_tiles.load([query_head, query_tile]);
        // Restore natural units for the portable probability function and its saved-output pullback.
        #[specialize]
        let maximum = if BASE_TWO == 1 { statistic * 0.6931472f32 } else { statistic };
        let raw_numerator_cotangent = numerator_tiles.load([query_tile, query_head]);
        #[specialize]
        let numerator_cotangent =
            if PACK == 1 { raw_numerator_cotangent } else { raw_numerator_cotangent.reshape([QUERIES, CHANNELS]) };
        let denominator_cotangent = denominator_tiles.load([query_head, query_tile]);

        // Compare against the first packed row of each key token. This is equivalent to dividing the packed query row
        // by PACK and testing key <= query, including every head on the diagonal.
        let rows = (iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS)) * scalar::<u32>(PACK);
        let columns = iota::<u32>(QUERIES) + query_tile * scalar::<u32>(QUERIES);
        let mask = rows.broadcast([KEYS, QUERIES], [0]) <= columns.broadcast([KEYS, QUERIES], [1]);

        #[specialize]
        if DERIVED == 1 {
            let (dq, dk, dv) = gradients(query, key, value, maximum, mask, numerator_cotangent, denominator_cotangent);
            key_gradient += dk;
            value_gradient += dv;
            #[specialize]
            let stored = if QUERIES % 2 == 0 && CHANNELS % 8 == 0 {
                dq.reshape([2, QUERIES / 2, 2, CHANNELS / 8, 4])
                    .transpose([0, 3, 2, 1, 4])
                    .reshape([QUERIES, CHANNELS])
            } else {
                dq
            };
            updates.reduce_sum([query_head * tiles + query_tile, 0u32], stored);
        } else {
            let probability = weights(query, key, maximum, mask);
            let dp = value.dot::<f32>(numerator_cotangent, contracting = ([1], [1]));
            let dv = (probability as bf16).dot::<f32>(numerator_cotangent);
            // Keep the unrounded probability for the score derivative. Both remaining products consume a single rounded
            // copy of that derivative.
            let ds = (probability * (dp + denominator_cotangent)) as bf16;
            let dk = ds.dot::<f32>(query);
            let dq = ds.dot::<f32>(key, contracting = ([0], [0]));
            key_gradient += dk;
            value_gradient += dv;
            #[specialize]
            let stored = if QUERIES % 2 == 0 && CHANNELS % 8 == 0 {
                dq.reshape([2, QUERIES / 2, 2, CHANNELS / 8, 4])
                    .transpose([0, 3, 2, 1, 4])
                    .reshape([QUERIES, CHANNELS])
            } else {
                dq
            };
            updates.reduce_sum([query_head * tiles + query_tile, 0u32], stored);
        }
        visit += 1u32;
    }

    #[specialize]
    let dk = if KEYS % 2 == 0 && CHANNELS % 4 == 0 {
        key_gradient
            .reshape([2, KEYS / 2, CHANNELS / 4, 4])
            .transpose([0, 2, 1, 3])
            .reshape([KEYS, CHANNELS])
    } else {
        key_gradient
    };
    key_updates.reduce_sum([offset, 0u32], dk);
    #[specialize]
    let dv = if KEYS % 2 == 0 && CHANNELS % 4 == 0 {
        value_gradient
            .reshape([2, KEYS / 2, CHANNELS / 4, 4])
            .transpose([0, 2, 1, 3])
            .reshape([KEYS, CHANNELS])
    } else {
        value_gradient
    };
    value_updates.reduce_sum([offset, 0u32], dv);
}

/// Direct division preserves the default arithmetic.
pub(super) fn definitions(
    tokens: usize,
    implementation: Backward,
) -> Result<(KernelDefinition, KernelDefinition), Box<dyn Error>> {
    normalized_definitions::<0>(tokens, implementation)
}

/// Number of neighboring query heads per backward row group.
fn pack_width(tokens: usize) -> Result<usize, Box<dyn Error>> {
    match tokens {
        2048 | 8192 => Ok(2),
        32768 => Ok(1),
        _ => Err("expected a sequence length of 2048, 8192 or 32768".into()),
    }
}

/// Select the same grid and tiling for either implementation. The long sequence needs fewer simultaneous key heads in
/// forward, and one query head per packed row group in backward.
pub(super) fn normalized_definitions<const RECIPROCAL: usize>(
    tokens: usize,
    implementation: Backward,
) -> Result<(KernelDefinition, KernelDefinition), Box<dyn Error>> {
    scaled_definitions::<RECIPROCAL, 0>(tokens, implementation)
}

/// With BASE_TWO set, the caller converts the saved natural logarithm once per row.
pub(super) fn scaled_definitions<const RECIPROCAL: usize, const BASE_TWO: usize>(
    tokens: usize,
    implementation: Backward,
) -> Result<(KernelDefinition, KernelDefinition), Box<dyn Error>> {
    let q = ArrayType::new_static(DataType::BF16, [tokens, 4096]);
    let k = ArrayType::new_static(DataType::BF16, [tokens, 1024]);
    let pack = pack_width(tokens)?;
    let forward = if pack == 2 {
        paired::definition::<128, 64, 128, 4, 8, RECIPROCAL>(&q, &k, &k)?
    } else {
        paired::definition::<128, 64, 128, 4, 2, RECIPROCAL>(&q, &k, &k)?
    };
    let stats = ArrayType::new_static(DataType::F32, [32 / pack, tokens * pack]);
    let dq = ArrayType::new_static(DataType::F32, [tokens * 32, 128]);
    let build = match (pack, implementation) {
        (1, Backward::Explicit) => packed_backward::definition::<128, 256, 128, 4, 1, 0, BASE_TWO>,
        (1, Backward::Derived) => packed_backward::definition::<128, 256, 128, 4, 1, 1, BASE_TWO>,
        (2, Backward::Explicit) => packed_backward::definition::<128, 256, 128, 4, 2, 0, BASE_TWO>,
        (2, Backward::Derived) => packed_backward::definition::<128, 256, 128, 4, 2, 1, BASE_TWO>,
        _ => return Err("unsupported benchmark pack width".into()),
    };
    let fixed = ArrayType::new_static(DataType::F32, [tokens * 8, 128]);
    let backward = build(&q, &k, &k, &stats, &q, &stats, &dq, &fixed, &fixed)?;
    Ok((forward, backward))
}

/// With a shared divisor the pullback sums channels. With a divisor per channel it returns the individual contributions
/// and the caller chooses their addition order.
pub(super) fn channel_quotients<V: ConvertElementType + Div>(rows: &V, divisor: &V) -> Result<V, ProgramError> {
    rows.div(divisor)?.convert_element_type(DataType::BF16)
}

/// Transpose inside the differentiated function to keep the mass cotangent in the original head-major layout.
fn quotient<V>(numerator: &V, denominator: &V, [tokens, heads, channels]: [usize; 3]) -> Result<V, ProgramError>
where
    V: ConvertElementType + Div + Reshape + Transpose,
{
    let rows = numerator.reshape([tokens, heads, channels])?;
    let divisor = denominator.transpose([1, 0])?.reshape([tokens, heads, 1])?;
    channel_quotients(&rows, &divisor)?.reshape([tokens, heads * channels])
}

/// Two tokens and four query heads make the complete gradient calculation small enough to inspect. The query and key
/// vectors are orthogonal, so each causal prefix has equal scores. The values 1 and 3 give outputs 1 and 2. The four
/// heads send output cotangents 1, 2, 3 and 4.
pub(super) fn example<const RECIPROCAL: usize>(implementation: Backward) -> Result<[Array; 4], Box<dyn Error>> {
    let shape = [2, 4, 8];
    let vectors = |columns: usize, lane: usize, values: &[f32]| {
        let mut elements = vec![0f32; values.len() * 8];
        for (row, &value) in values.iter().enumerate() {
            elements[row * 8 + lane] = value;
        }
        Array::matrix(2, columns, elements)?.convert_element_type(DataType::BF16)
    };
    let queries = vectors(32, 0, &[1.; 8])?;
    let keys = vectors(8, 1, &[1., 3.])?;
    let values = vectors(8, 0, &[1., 3.])?;
    let dy = vectors(32, 0, &[1., 2., 3., 4., 1., 2., 3., 4.])?;
    let (log_sums, rounded_output) = paired::<2, 1, 8, 4, 1, RECIPROCAL, _>(&queries, &keys, &values)?;

    // Express each normalized row with unit mass. Differentiating the quotient supplies both the output cotangent and
    // its negative inner product with the rounded output.
    let normalized = rounded_output.convert_element_type(DataType::F32)?;
    let (output, pullback) =
        differentiate_at((normalized, log_sums.one_like()?)).vjp(|(sums, total)| quotient(&sums, &total, shape))?;
    let (seed, correction) = pullback.apply_materialized(dy)?;

    let backward = match implementation {
        Backward::Explicit => packed_backward::<2, 2, 8, 4, 2, 0, 0, Array>,
        Backward::Derived => packed_backward::<2, 2, 8, 4, 2, 1, 0, Array>,
    };
    let (dq, dk, dv) = backward(
        &queries,
        &keys,
        &values,
        &pack_stats(&log_sums, shape, 2)?,
        &seed.convert_element_type(DataType::BF16)?,
        &pack_stats(&correction, shape, 2)?,
        &Array::matrix(8, 8, vec![0f32; 64])?,
        &Array::matrix(2, 8, vec![0f32; 16])?,
        &Array::matrix(2, 8, vec![0f32; 16])?,
    )?;
    Ok([
        output,
        unpack_queries(&dq, shape, 2, 2)?.convert_element_type(DataType::BF16)?,
        unpack_fixed(&dk, shape, 4, 2)?.convert_element_type(DataType::BF16)?,
        unpack_fixed(&dv, shape, 4, 2)?.convert_element_type(DataType::BF16)?,
    ])
}

#[cfg(test)]
mod device;

#[cfg(test)]
mod tests {
    use std::f32::consts::LN_2;

    use super::*;

    #[test]
    fn test_query_rows() -> Result<(), Box<dyn Error>> {
        // Multiple subgroups, ranks and tiles. Include signed zeros and `BF16` ties.
        let mut values: Vec<f32> =
            (0..4 * 256 * 128).map(|i| ((i * 257 + i / 65) % 32749) as f32 / 13.0 - 625.0).collect();
        values[..4].copy_from_slice(&[0.0, -0.0, 257.0 / 256.0, -259.0 / 256.0]);
        let stripes = Array::matrix(4 * 256, 128, values)?;
        for (pack, actual) in [(1, query_rows::<256, 4, 1, _>(&stripes)?), (2, query_rows::<256, 4, 2, _>(&stripes)?)] {
            let expected = unpack_queries(&stripes, [256, 4, 128], pack, 128)?.convert_element_type(DataType::BF16)?;
            assert_eq!(actual.r#type(), expected.r#type());
            assert!(actual.storage_bytes() == expected.storage_bytes(), "packed width {pack}");
        }
        Ok(())
    }

    #[test]
    fn test_packed_totals() -> Result<(), Box<dyn Error>> {
        // Cross a tile boundary and check the placement of every head, including both signed zeros.
        let mut values = (0..64 * 32).map(|i| i as f32 - 512.0).collect::<Vec<_>>();
        values[1023] = -0.0;
        let totals = Array::matrix(64, 32, values)?;
        let head_major = totals.transpose([1, 0])?;
        let pairs = packed_totals::<64, _>(&totals)?;
        let expected = pack_stats(&head_major, [64, 32, 128], 2)?;
        assert_eq!(pairs.r#type(), expected.r#type());
        assert_eq!(pairs.storage_bytes(), expected.storage_bytes());

        // The single-head layout is already head-major and needs no extra kernel.
        let single = pack_stats(&head_major, [64, 32, 128], 1)?;
        assert_eq!(single.r#type(), head_major.r#type());
        assert_eq!(single.storage_bytes(), head_major.storage_bytes());
        Ok(())
    }

    #[test]
    fn test_probabilities_mask_extreme_scores() -> Result<(), Box<dyn Error>> {
        // Three exact `BF16` terms sum to f32::MAX. A finite replacement shift would leak unit weight.
        let high = 2f32.powi(127);
        let queries = Array::matrix(1, 3, vec![high, high, high])?.convert_element_type(DataType::BF16)?;
        let terms: [f32; 3] = [255. / 128., 255. / 32768., 255. / 8388608.];
        let keys = Array::matrix(2, 3, [terms.map(|x| -x), terms].concat())?.convert_element_type(DataType::BF16)?;
        let shifts = Array::matrix(1, 1, vec![-f32::MAX])?;
        let mask = Array::matrix(2, 1, vec![true, false])?;
        let (weights, mass) = probabilities(&queries, &keys, &shifts, &mask)?;
        assert_eq!(weights.elements::<f32>()?, [1., 0.]);
        assert_eq!(mass.elements::<f32>()?, [1.]);
        Ok(())
    }

    #[test]
    fn test_paired_log_sums() -> Result<(), Box<dyn Error>> {
        // Equal keys give each query a known shift. Only the second token has mass two.
        let queries = Array::matrix(2, 3, vec![1.0f32, 2., 3., 4., 5., 6.])?.convert_element_type(DataType::BF16)?;
        let keys = Array::matrix(2, 1, vec![1.0f32, 1.])?.convert_element_type(DataType::BF16)?;
        let values = Array::matrix(2, 1, vec![1.0f32, 3.])?.convert_element_type(DataType::BF16)?;
        let ln2 = LN_2;
        for (log_sums, output) in [
            paired::<2, 2, 1, 3, 1, 0, _>(&queries, &keys, &values)?,
            paired::<2, 2, 1, 3, 1, 1, _>(&queries, &keys, &values)?,
        ] {
            assert_eq!(*log_sums.r#type(), ArrayType::new_static(DataType::F32, [3, 2]));
            assert_eq!(log_sums.elements::<f32>()?, [1., 4. + ln2, 2., 5. + ln2, 3., 6. + ln2]);
            assert_eq!(*output.r#type(), ArrayType::new_static(DataType::BF16, [2, 3]));
            assert_eq!(output.convert_element_type(DataType::F32)?.elements::<f32>()?, [1., 1., 1., 2., 2., 2.]);
        }
        Ok(())
    }

    #[test]
    fn test_grouped_gradients() -> Result<(), Box<dyn Error>> {
        // The first token has no score gradient. For the second, the score gradients are -dy/2 and +dy/2. Their product
        // with the keys gives dy in the second channel of dQ.
        for implementation in [Backward::Explicit, Backward::Derived] {
            for [output, dq, dk, dv] in [example::<0>(implementation)?, example::<1>(implementation)?] {
                let check = |array: &Array, lane: usize, expected: &[f32]| -> Result<(), Box<dyn Error>> {
                    let actual = array.convert_element_type(DataType::F32)?.elements::<f32>()?;
                    assert_eq!(actual.len(), expected.len() * 8);
                    for (&row, &entry) in actual.as_chunks::<8>().0.iter().zip(expected) {
                        let mut vector = [0f32; 8];
                        vector[lane] = entry;
                        assert_eq!(row, vector);
                    }
                    Ok(())
                };
                check(&output, 0, &[1., 1., 1., 1., 2., 2., 2., 2.])?;
                check(&dq, 1, &[0., 0., 0., 0., 1., 2., 3., 4.])?;
                check(&dk, 0, &[-5., 5.])?;
                check(&dv, 0, &[15., 5.])?;
            }
        }
        Ok(())
    }
}
