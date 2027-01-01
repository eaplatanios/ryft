//! Portable definitions of the pass, whose tile gradients can come from automatic differentiation.
//!
//! A [`KernelDefinition`] states what a kernel computes and leaves the schedule open. The definitions here follow the
//! `guided_attention` example, reduced to the shapes of this one. An example cannot import another one. Those of
//! [`statistics`] and [`backward`] exist in two forms:
//!
//! - The derived form differentiates the inlined forward functions `weights`, `apply_weights` and `normalize`.
//! - The explicit form writes the same products and cotangents by hand.
//!
//! The order of the tiles, the interleaved query heads and the layout of the accumulators are written by hand in both.
//! Differentiation of a complete array program does not produce them. [`forward`] and [`conversion`] have one form,
//! which contains no gradient.
//!
//! All definitions describe a single sequence. For a workload with [`Mask::Lengths`], they have the length of the
//! sequence as an additional input, and the PTX kernels compute the definition once for each sequence.

// The kernel macro needs a literal for each constant and generates one argument for each array.
#![allow(clippy::approx_constant, clippy::too_many_arguments)]

use std::error::Error;

use ryft::kernels::{KernelDefinition, KernelOperation};
use ryft::{
    Array, ArrayIrType, ArrayIrValue, ArrayType, CapturePlacementContext, ConvertElementType, DataType, NamedAxes,
    ProgramError, ProjectedValue, StagingContext, Tracer, Typed, ValueProjection, kernel,
};

use super::workload::{self, Mask, Workload};

/// Array inside a kernel that is being traced.
type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Roles of the parameters of [`forward`]. With [`Mask::Lengths`], the length of the sequence follows them, as in the
/// next two definitions.
pub(super) const FORWARD_PARAMETERS: [workload::Array; 5] = [
    workload::Array::Query,
    workload::Array::Key,
    workload::Array::Value,
    workload::Array::LogNormalizer,
    workload::Array::Output,
];

/// Roles of the parameters of [`backward`]. The normalizers are in base two and the row sums are negated.
pub(super) const BACKWARD_PARAMETERS: [workload::Array; 9] = [
    workload::Array::Query,
    workload::Array::Key,
    workload::Array::Value,
    workload::Array::RowNormalizer,
    workload::Array::OutputCotangent,
    workload::Array::RowSum,
    workload::Array::QueryAccumulator,
    workload::Array::KeyAccumulator,
    workload::Array::ValueAccumulator,
];

/// Roles of the parameters of [`statistics`]. The fourth one receives the cotangent of the unnormalized sums, which is
/// the output cotangent again because the output is already normalized.
pub(super) const STATISTICS_PARAMETERS: [workload::Array; 6] = [
    workload::Array::Output,
    workload::Array::OutputCotangent,
    workload::Array::LogNormalizer,
    workload::Array::OutputCotangent,
    workload::Array::RowNormalizer,
    workload::Array::RowSum,
];

/// Source of the cotangents in a definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Derivation {
    /// The definition writes every product and cotangent.
    Explicit,

    /// Automatic differentiation of the forward functions.
    Derived,
}

/// Returns the definition of the forward kernel with the parameters [`FORWARD_PARAMETERS`].
pub(super) fn forward(workload: &Workload) -> Result<KernelDefinition, Box<dyn Error>> {
    let [tokens, query_heads, key_value_heads] =
        [workload.tokens(), workload.query_heads(), workload.key_value_heads()].map(|extent| extent as usize);
    let queries = ArrayType::new_static(DataType::BF16, [tokens, query_heads * 128]);
    let keys = ArrayType::new_static(DataType::BF16, [tokens, key_value_heads * 128]);
    Ok(match workload.mask() {
        Mask::Causal => grouped_attention::definition(&queries, &keys, &keys)?,
        Mask::Lengths { .. } => padded_attention::definition(&queries, &keys, &keys, &length())?,
    })
}

/// Returns the definition of the backward kernel with the parameters [`BACKWARD_PARAMETERS`].
pub(super) fn backward(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    let [tokens, query_heads, key_value_heads] =
        [workload.tokens(), workload.query_heads(), workload.key_value_heads()].map(|extent| extent as usize);
    let queries = ArrayType::new_static(DataType::BF16, [tokens, query_heads * 128]);
    let keys = ArrayType::new_static(DataType::BF16, [tokens, key_value_heads * 128]);
    let statistics = ArrayType::new_static(DataType::F32, [workload.row_heads() as usize, workload.rows() as usize]);
    let query_accumulator = ArrayType::new_static(DataType::F32, [tokens * query_heads, 128]);
    let key_accumulator = ArrayType::new_static(DataType::F32, [tokens * key_value_heads, 128]);

    if let Mask::Lengths { .. } = workload.mask() {
        let build = match (workload.pack_factor(), derivation) {
            (1, Derivation::Explicit) => padded_backward::definition::<1, 0>,
            (1, Derivation::Derived) => padded_backward::definition::<1, 1>,
            (2, Derivation::Explicit) => padded_backward::definition::<2, 0>,
            (2, Derivation::Derived) => padded_backward::definition::<2, 1>,
            (_, Derivation::Explicit) => padded_backward::definition::<4, 0>,
            (_, Derivation::Derived) => padded_backward::definition::<4, 1>,
        };

        return Ok(build(
            &queries,
            &keys,
            &keys,
            &statistics,
            &queries,
            &statistics,
            &query_accumulator,
            &key_accumulator,
            &key_accumulator,
            &length(),
        )?);
    }

    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => packed_backward::definition::<1, 0>,
        (1, Derivation::Derived) => packed_backward::definition::<1, 1>,
        (_, Derivation::Explicit) => packed_backward::definition::<2, 0>,
        (_, Derivation::Derived) => packed_backward::definition::<2, 1>,
    };

    Ok(build(
        &queries,
        &keys,
        &keys,
        &statistics,
        &queries,
        &statistics,
        &query_accumulator,
        &key_accumulator,
        &key_accumulator,
    )?)
}

/// Returns the definition of the row statistics with the parameters [`STATISTICS_PARAMETERS`].
pub(super) fn statistics(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    let [tokens, query_heads] = [workload.tokens(), workload.query_heads()].map(|extent| extent as usize);
    let outputs = ArrayType::new_static(DataType::BF16, [tokens, query_heads * 128]);
    let normalizers = ArrayType::new_static(DataType::F32, [query_heads, tokens]);
    if let Mask::Lengths { .. } = workload.mask() {
        let build = match (workload.pack_factor(), derivation) {
            (1, Derivation::Explicit) => padded_statistics::definition::<1, 0>,
            (1, Derivation::Derived) => padded_statistics::definition::<1, 1>,
            (2, Derivation::Explicit) => padded_statistics::definition::<2, 0>,
            (2, Derivation::Derived) => padded_statistics::definition::<2, 1>,
            (_, Derivation::Explicit) => padded_statistics::definition::<4, 0>,
            (_, Derivation::Derived) => padded_statistics::definition::<4, 1>,
        };

        return Ok(build(&outputs, &outputs, &normalizers, &length())?);
    }

    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => row_statistics::definition::<1, 0>,
        (1, Derivation::Derived) => row_statistics::definition::<1, 1>,
        (_, Derivation::Explicit) => row_statistics::definition::<2, 0>,
        (_, Derivation::Derived) => row_statistics::definition::<2, 1>,
    };

    Ok(build(&outputs, &outputs, &normalizers)?)
}

/// Returns the definition of the conversion of an accumulator, whose parameters are the accumulator and its result.
/// Nothing in it depends on a [`Derivation`].
pub(super) fn conversion(
    workload: &Workload,
    [accumulator, cotangent]: [workload::Array; 2],
) -> Result<KernelDefinition, Box<dyn Error>> {
    let (tokens, heads) = (workload.tokens() as usize, workload.shape(cotangent)[1] as usize);
    let sums = ArrayType::new_static(DataType::F32, [tokens * heads, 128]);
    let cotangents = ArrayType::new_static(DataType::BF16, [tokens, heads * 128]);
    if let Mask::Lengths { .. } = workload.mask() {
        let build = match (accumulator, workload.pack_factor()) {
            (workload::Array::QueryAccumulator, 1) => padded_tile::definition::<128, 2>,
            (workload::Array::QueryAccumulator, 2) => padded_tile::definition::<64, 2>,
            (workload::Array::QueryAccumulator, _) => padded_tile::definition::<32, 2>,
            _ => padded_tile::definition::<128, 1>,
        };

        return Ok(build(&sums, &cotangents, &length())?);
    }

    let build = match (accumulator, workload.pack_factor()) {
        (workload::Array::QueryAccumulator, 1) => rounded_tile::definition::<128, 2>,
        (workload::Array::QueryAccumulator, _) => rounded_tile::definition::<64, 2>,
        _ => rounded_tile::definition::<128, 1>,
    };

    Ok(build(&sums, &cotangents)?)
}

/// Returns the type of the length of a sequence.
fn length() -> ArrayType {
    ArrayType::new_static(DataType::U32, [])
}

/// Adds the products of one block of 128 keys to the sums of 256 query rows. Returns the new shift, sums and total.
#[kernel(inline)]
fn attend(
    query: &Array,
    key: &Array,
    value: &Array,
    mask: &Array,
    shift: &Array,
    sums: &Array,
    total: &Array,
) -> (Array, Array, Array) {
    let hidden = -1.0f32 / 0.0f32;
    let scores = select(mask, query.dot::<f32>(key, contracting = ([1], [1])), hidden);
    let maximum = shift.maximum(scores.max_keep_dims([1]));
    let next = select((shift - maximum) * 1.442695f32 >= -8.0f32, shift, maximum);
    let factor = (shift - next).exp();
    let weight = (scores - next).exp();
    let next_sums = sums * factor + (weight as bf16).dot::<f32>(value);
    let next_total = total * factor + weight.sum_keep_dims([1]);
    (next, next_sums, next_total)
}

/// Computes the attention of 64 tokens for the four query heads of one key/value head. Each token occupies four rows.
/// Two neighboring tiles attend to the same blocks of 128 keys, and only the last of these blocks has hidden keys.
///
/// The probabilities are relative to a shift that follows the largest score of each row, so they stay finite. It only
/// changes when the maximum has grown by more than eight in base two, which keeps most corrections equal to one.
#[kernel(
    grid(head = keys.shape()[1] / 128, pair = queries.shape()[0] / 128, half = 2),
    requires = queries.shape()[0] % 128 == 0 && keys.shape()[1] % 128 == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * 4 == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn grouped_attention(
    #[input(data_type = BF16, rank = 2, block = [64, 512], index = [pair * 2 + half, head])] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / 128, queries.shape()[0]],
        block = [4, 64],
        index = [head, pair * 2 + half],
    )]
    log_normalizers: &mut Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [64, 512],
        index = [pair * 2 + half, head],
    )]
    outputs: &mut Array,
) {
    let query = queries.load().reshape([256, 128]);
    let key_tiles = keys.tiles([128, 128]).pad(0.0);
    let value_tiles = values.tiles([128, 128]).pad(0.0);
    let last = pair as u32;
    let count = last + 1u32;

    let mut shift = (-1.0f32 / 0.0f32).broadcast([256, 1], []);
    let mut sums = zeros::<f32>([256, 128]);
    let mut total = zeros::<f32>([256, 1]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] / 128)]
    while visit < count {
        // The last block of keys comes first.
        let key_tile = last - visit;
        let key = key_tiles.load([key_tile, head]);
        let value = value_tiles.load([key_tile, head]);
        let columns = (iota::<u32>(128) + key_tile * 128u32) * 4u32;
        let rows = iota::<u32>(256) + (last * 2u32 + (half as u32)) * 256u32;
        let mask = columns.broadcast([256, 128], [1]) <= rows.broadcast([256, 128], [0]);

        let (next_shift, next_sums, next_total) = attend(query, key, value, mask, shift, sums, total);
        shift = next_shift;
        sums = next_sums;
        total = next_total;
        visit += 1u32;
    }

    log_normalizers.store((shift + total.log()).reshape([64, 4]).transpose([1, 0]));
    outputs.store(((sums * (1.0f32 / total)) as bf16).reshape([64, 512]));
}

/// Computes the attention of 64 tokens for the four query heads of one key/value head in a sequence with padding.
/// Every row attends to all keys in front of the length. The rows behind it have an output of zero and a log normalizer
/// of negative infinity. A tile without tokens attends to one block, whose results have no effect.
#[kernel(
    grid(head = keys.shape()[1] / 128, tile = queries.shape()[0] / 64),
    requires = queries.shape()[0] % 128 == 0 && keys.shape()[1] % 128 == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * 4 == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn padded_attention(
    #[input(data_type = BF16, rank = 2, block = [64, 512], index = [tile, head])] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / 128, queries.shape()[0]],
        block = [4, 64],
        index = [head, tile],
    )]
    log_normalizers: &mut Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [64, 512],
        index = [tile, head],
    )]
    outputs: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let query = queries.load().reshape([256, 128]);
    let key_tiles = keys.tiles([128, 128]).pad(0.0);
    let value_tiles = values.tiles([128, 128]).pad(0.0);
    let end = length.load();
    let first_token = (tile as u32) * 64u32;
    let count = select(first_token < end, (end + 127u32) / 128u32, 1u32);
    let last = count - 1u32;

    let mut shift = (-1.0f32 / 0.0f32).broadcast([256, 1], []);
    let mut sums = zeros::<f32>([256, 128]);
    let mut total = zeros::<f32>([256, 1]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] / 128)]
    while visit < count {
        // The last block of keys comes first. It is the only one with padding.
        let key_tile = last - visit;
        let key = key_tiles.load([key_tile, head]);
        let value = value_tiles.load([key_tile, head]);
        let columns = iota::<u32>(128) + key_tile * 128u32;
        let mask = columns.broadcast([256, 128], [1]) < end.broadcast([256, 128], []);
        let (next_shift, next_sums, next_total) = attend(query, key, value, mask, shift, sums, total);
        shift = next_shift;
        sums = next_sums;
        total = next_total;
        visit += 1u32;
    }

    let tokens = iota::<u32>(64) + first_token;
    let logarithms = (shift + total.log()).reshape([64, 4]).transpose([1, 0]);
    let has_logarithm = tokens.broadcast([4, 64], [1]) < end.broadcast([4, 64], []);
    log_normalizers.store(select(has_logarithm, logarithms, -1.0f32 / 0.0f32));
    let normalized = (sums * (1.0f32 / total)).reshape([64, 512]);
    let has_output = tokens.broadcast([64, 512], [0]) < end.broadcast([64, 512], []);
    outputs.store(select(has_output, normalized, 0.0f32) as bf16);
}

/// Computes the probabilities of a tile. Hidden scores have an infinite normalizer, so that the pullback of the scores
/// needs no mask besides the saved probabilities.
#[kernel(inline)]
fn weights(query: &Array, key: &Array, normalizer: &Array, mask: &Array) -> Array {
    let product = key.dot::<f32>(query, contracting = ([1], [1]), cotangent = bf16);
    let infinity = 1.0f32 / 0.0f32;
    (product - select(mask, normalizer, infinity)).exp()
}

/// Multiplies the probabilities by the values.
#[kernel(inline)]
fn apply_weights(weight: &Array, value: &Array) -> Array {
    weight.dot::<f32>(value, contracting = ([0], [0]), cotangent = bf16) as bf16
}

/// Kernel around [`weights`], whose pullback reuses the probabilities.
#[kernel]
fn probabilities(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = Boolean, rank = 2)] mask: &Array,
    #[output(data_type = F32, shape = [keys.shape()[0], queries.shape()[0]])] probability: &mut Array,
    #[output(data_type = F32, shape = [1, queries.shape()[0]])] mass: &mut Array,
) {
    let weight = weights(queries.load(), keys.load(), normalizers.load(), mask.load());
    probability.store(weight);
    mass.store(weight.sum_keep_dims([0]));
}

/// Kernel around [`apply_weights`].
#[kernel]
fn weighted_values(
    #[input(data_type = BF16, rank = 2)] probability: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(data_type = BF16, shape = [probability.shape()[1], values.shape()[1]])] numerator: &mut Array,
) {
    numerator.store(apply_weights(probability.load(), values.load()));
}

/// Divides the weighted sums of each row by its total weight.
#[kernel]
fn normalize(
    #[input(data_type = F32, rank = 2)] sums: &Array,
    #[input(data_type = F32, rank = 2)] totals: &Array,
    #[output(data_type = BF16, shape = [sums.shape()[0], sums.shape()[1]])] outputs: &mut Array,
) {
    outputs.store((sums.load() / totals.load()) as bf16);
}

/// Inlines the pullbacks of `weighted_values` and `probabilities`, and returns dQ, dK and dV of a tile.
fn tile_gradients<C>(
    query: &Tile<C>,
    key: &Tile<C>,
    value: &Tile<C>,
    normalizer: &Tile<C>,
    mask: &Tile<C>,
    numerator_cotangent: &Tile<C>,
    denominator_cotangent: &Tile<C>,
) -> Result<(Tile<C>, Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>
        + NamedAxes
        + CapturePlacementContext,
{
    let context = query.value().context();
    let probability = weights(query, key, normalizer, mask)?;
    let rounded = probability.convert_element_type(DataType::BF16)?;
    let product = weighted_values::definition(&rounded.r#type(), &value.r#type()).map_err(ProgramError::custom)?;
    let verified = product.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback(&[0, 1], &[0]).map_err(ProgramError::custom)?;
    let inputs = [&rounded, value, numerator_cotangent].map(|tile| tile.value().clone());
    let [probability_cotangent, value_cotangent] =
        pullback.inline_for_accumulation(context, &inputs)?.try_into().unwrap_or_else(|_| unreachable!());

    // The cotangent of the probabilities stays in `F32` until it has been multiplied by the unrounded probabilities.
    let scores = probabilities::definition(&query.r#type(), &key.r#type(), &normalizer.r#type(), &mask.r#type())
        .map_err(ProgramError::custom)?;
    let verified = scores.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback_with_saved_outputs(&[0, 1], &[0, 1], &[0]).map_err(ProgramError::custom)?;
    let inputs = [
        query.value().clone(),
        key.value().clone(),
        normalizer.value().clone(),
        mask.value().clone(),
        probability.value().clone(),
        probability_cotangent,
        denominator_cotangent.value().clone(),
    ];

    let [query_cotangent, key_cotangent] =
        pullback.inline_for_accumulation(context, &inputs)?.try_into().unwrap_or_else(|_| unreachable!());
    Ok((query_cotangent.into_projected()?, key_cotangent.into_projected()?, value_cotangent.into_projected()?))
}

/// Inlines the pullback of `normalize`, and returns the cotangents of the sums and of the totals.
fn row_gradients<C>(sums: &Tile<C>, totals: &Tile<C>, cotangent: &Tile<C>) -> Result<(Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>
        + NamedAxes
        + CapturePlacementContext,
{
    let quotient = normalize::definition(&sums.r#type(), &totals.r#type()).map_err(ProgramError::custom)?;
    let verified = quotient.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback(&[0, 1], &[0]).map_err(ProgramError::custom)?;
    let inputs = [sums, totals, cotangent].map(|tile| tile.value().clone());
    let outputs = pullback.inline_for_accumulation(sums.value().context(), &inputs)?;
    let [sums, totals] = outputs.try_into().unwrap_or_else(|_| unreachable!());
    Ok((sums.into_projected()?, totals.into_projected()?))
}

/// Returns the cotangents of the sums and of the totals of 128 rows, like [`row_gradients`] for a total of one.
#[kernel(inline)]
fn written_row_gradients(sums: &Array, cotangent: &Array) -> (Array, Array) {
    (cotangent, (-sums * (cotangent as f32)).sum_keep_dims([1]))
}

/// Returns dQ, dK and dV of a tile, like [`tile_gradients`].
#[kernel(inline)]
fn written_tile_gradients(
    query: &Array,
    key: &Array,
    value: &Array,
    normalizer: &Array,
    mask: &Array,
    numerator_cotangent: &Array,
    denominator_cotangent: &Array,
) -> (Array, Array, Array) {
    let probability = weights(query, key, normalizer, mask);
    let probability_cotangent = value.dot::<f32>(numerator_cotangent, contracting = ([1], [1]));
    let value_cotangent = (probability as bf16).dot::<f32>(numerator_cotangent);
    let score_cotangent = (probability * (probability_cotangent + denominator_cotangent)) as bf16;
    let key_cotangent = score_cotangent.dot::<f32>(query);
    (score_cotangent.dot::<f32>(key, contracting = ([0], [0])), key_cotangent, value_cotangent)
}

/// Computes the statistics of 128 rows, which interleave PACK query heads. The output is already normalized, so it
/// takes the place of the weighted sums with a total weight of one.
#[kernel(
    grid(row_head = outputs.shape()[1] / 128 / PACK, tile = outputs.shape()[0] * PACK / 128),
    requires = (PACK == 1 || PACK == 2) && DERIVED <= 1
        && outputs.shape()[1] % (128 * PACK) == 0 && outputs.shape()[0] % 128 == 0
        && cotangents.shape()[0] == outputs.shape()[0] && cotangents.shape()[1] == outputs.shape()[1]
        && log_normalizers.shape()[0] == outputs.shape()[1] / 128 && log_normalizers.shape()[1] == outputs.shape()[0],
)]
fn row_statistics<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] outputs: &Array,
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] cotangents: &Array,
    #[input(data_type = F32, rank = 2, block = [PACK, 128 / PACK], index = [row_head, tile])] log_normalizers: &Array,
    #[output(
        data_type = BF16,
        shape = [outputs.shape()[0], outputs.shape()[1]],
        block = [128 / PACK, 128 * PACK],
        index = [tile, row_head],
    )]
    sum_cotangents: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    normalizers: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    total_cotangents: &mut Array,
) {
    let sums = outputs.load().reshape([128, 128]) as f32;
    let cotangent = cotangents.load().reshape([128, 128]);
    #[specialize]
    if DERIVED == 1 {
        let totals = full::<f32>([128, 1], 1.0);
        let (sum_cotangent, total_cotangent) = row_gradients(sums, totals, cotangent);
        sum_cotangents.store((sum_cotangent as bf16).reshape([128 / PACK, 128 * PACK]));
        total_cotangents.store(total_cotangent.reshape([1, 128]));
    } else {
        let (sum_cotangent, total_cotangent) = written_row_gradients(sums, cotangent);
        sum_cotangents.store(sum_cotangent.reshape([128 / PACK, 128 * PACK]));
        total_cotangents.store(total_cotangent.reshape([1, 128]));
    }

    // The backward kernel evaluates powers of two.
    normalizers.store(log_normalizers.load().transpose([1, 0]).reshape([1, 128]) * 1.442695f32);
}

/// Computes the statistics of 128 rows like `row_statistics`, for a sequence with padding. The rows behind the length
/// have an infinite normalizer, so all of their probabilities are zero in the backward pass. The row sums of a tile
/// without tokens are zero, whatever the cotangent of the output contains there.
#[kernel(
    grid(row_head = outputs.shape()[1] / 128 / PACK, tile = outputs.shape()[0] * PACK / 128),
    requires = (PACK == 1 || PACK == 2 || PACK == 4) && DERIVED <= 1
        && outputs.shape()[1] % (128 * PACK) == 0 && outputs.shape()[0] % 128 == 0
        && cotangents.shape()[0] == outputs.shape()[0] && cotangents.shape()[1] == outputs.shape()[1]
        && log_normalizers.shape()[0] == outputs.shape()[1] / 128 && log_normalizers.shape()[1] == outputs.shape()[0],
)]
fn padded_statistics<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] outputs: &Array,
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] cotangents: &Array,
    #[input(data_type = F32, rank = 2, block = [PACK, 128 / PACK], index = [row_head, tile])] log_normalizers: &Array,
    #[output(
        data_type = BF16,
        shape = [outputs.shape()[0], outputs.shape()[1]],
        block = [128 / PACK, 128 * PACK],
        index = [tile, row_head],
    )]
    sum_cotangents: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    normalizers: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    total_cotangents: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let sums = outputs.load().reshape([128, 128]) as f32;
    let cotangent = cotangents.load().reshape([128, 128]);
    #[specialize]
    let total_cotangent = if DERIVED == 1 {
        let totals = full::<f32>([128, 1], 1.0);
        let (sum_cotangent, total_cotangent) = row_gradients(sums, totals, cotangent);
        sum_cotangents.store((sum_cotangent as bf16).reshape([128 / PACK, 128 * PACK]));
        total_cotangent
    } else {
        let (sum_cotangent, total_cotangent) = written_row_gradients(sums, cotangent);
        sum_cotangents.store(sum_cotangent.reshape([128 / PACK, 128 * PACK]));
        total_cotangent
    };

    let end = length.load();
    let first = (tile as u32) * scalar::<u32>(128 / PACK);
    let has_tokens = first.broadcast([1, 128], []) < end.broadcast([1, 128], []);
    total_cotangents.store(select(has_tokens, total_cotangent.reshape([1, 128]), 0.0f32));

    let tokens = iota::<u32>(128 / PACK) + first;
    let is_token = tokens.broadcast([PACK, 128 / PACK], [1]) < end.broadcast([PACK, 128 / PACK], []);
    let logarithms = select(is_token, log_normalizers.load(), 1.0f32 / 0.0f32);
    normalizers.store(logarithms.transpose([1, 0]).reshape([1, 128]) * 1.442695f32);
}

/// Computes the contribution of 256 keys and PACK neighboring query heads to all accumulators. The clusters of a group
/// add to the same tiles of dK and dV, and the clusters of a row head add to the same tiles of dQ. All three must be
/// zero before the first cluster.
#[kernel(
    grid(group = keys.shape()[1] / 128, subgroup = 4 / PACK, tile = keys.shape()[0] / 256),
    requires = (PACK == 1 || PACK == 2) && DERIVED <= 1
        && keys.shape()[0] % 256 == 0 && keys.shape()[1] % 128 == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * 4
        && queries.shape()[0] * queries.shape()[1] <= 4294967295
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && normalizers.shape()[0] == queries.shape()[1] / 128 / PACK
        && normalizers.shape()[1] == queries.shape()[0] * PACK
        && total_cotangents.shape()[0] == normalizers.shape()[0]
        && total_cotangents.shape()[1] == normalizers.shape()[1]
        && query_cotangents.shape()[0] == queries.shape()[0] * queries.shape()[1] / 128
        && query_cotangents.shape()[1] == 128
        && key_cotangents.shape()[0] == keys.shape()[0] * keys.shape()[1] / 128 && key_cotangents.shape()[1] == 128
        && value_cotangents.shape()[0] == key_cotangents.shape()[0] && value_cotangents.shape()[1] == 128,
)]
fn packed_backward<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] key_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] value_cotangents: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    let query_tiles = queries.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, 128]).pad(0.0);
    let total_cotangent_tiles = total_cotangents.tiles([1, 128]).pad(0.0);
    let query_updates = query_cotangents.tiles([128, 128]);
    let key_updates = key_cotangents.tiles([256, 128]);
    let value_updates = value_cotangents.tiles([256, 128]);

    // A key tile only contributes to query rows from its first token on.
    let key_tile = tile as u32;
    let row_head = (group as u32) * scalar::<u32>(4 / PACK) + (subgroup as u32);
    let tiles = scalar::<u32>(queries.shape()[0] * PACK / 128);
    let first_tile = key_tile * scalar::<u32>(2 * PACK);
    let count = tiles - first_tile;

    let mut key_sum = zeros::<f32>([256, 128]);
    let mut value_sum = zeros::<f32>([256, 128]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] * PACK / 128)]
    while visit < count {
        let query_tile = first_tile + visit;
        let query = query_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let normalizer = normalizer_tiles.load([row_head, query_tile]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let total_cotangent = total_cotangent_tiles.load([row_head, query_tile]);

        // The first of the interleaved rows of a key token is visible to all rows from there on.
        let rows = (iota::<u32>(256) + key_tile * 256u32) * scalar::<u32>(PACK);
        let columns = iota::<u32>(128) + query_tile * 128u32;
        let mask = rows.broadcast([256, 128], [0]) <= columns.broadcast([256, 128], [1]);

        #[specialize]
        let query_cotangent = if DERIVED == 1 {
            let (query_cotangent, key_cotangent, value_cotangent) =
                tile_gradients(query, key, value, normalizer, mask, cotangent, total_cotangent);
            key_sum += key_cotangent;
            value_sum += value_cotangent;
            query_cotangent
        } else {
            let (query_cotangent, key_cotangent, value_cotangent) =
                written_tile_gradients(query, key, value, normalizer, mask, cotangent, total_cotangent);
            key_sum += key_cotangent;
            value_sum += value_cotangent;
            query_cotangent
        };

        query_updates.reduce_sum([row_head * tiles + query_tile, 0u32], query_stripes(query_cotangent));
        visit += 1u32;
    }

    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + key_tile;
    key_updates.reduce_sum([offset, 0u32], key_stripes(key_sum));
    value_updates.reduce_sum([offset, 0u32], key_stripes(value_sum));
}

/// Computes the contribution of 256 keys like `packed_backward`, for a sequence with padding. The keys attend to all
/// query rows, and those of the padding have infinite normalizers. A cluster whose keys are all padding adds zeros.
/// The PTX kernel omits it. It also needs a second visit in short sequences, whose rows are all padding then.
#[kernel(
    grid(group = keys.shape()[1] / 128, subgroup = 4 / PACK, tile = keys.shape()[0] / 256),
    requires = (PACK == 1 || PACK == 2 || PACK == 4) && DERIVED <= 1
        && keys.shape()[0] % 256 == 0 && keys.shape()[1] % 128 == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * 4
        && queries.shape()[0] * queries.shape()[1] <= 4294967295
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && normalizers.shape()[0] == queries.shape()[1] / 128 / PACK
        && normalizers.shape()[1] == queries.shape()[0] * PACK
        && total_cotangents.shape()[0] == normalizers.shape()[0]
        && total_cotangents.shape()[1] == normalizers.shape()[1]
        && query_cotangents.shape()[0] == queries.shape()[0] * queries.shape()[1] / 128
        && query_cotangents.shape()[1] == 128
        && key_cotangents.shape()[0] == keys.shape()[0] * keys.shape()[1] / 128 && key_cotangents.shape()[1] == 128
        && value_cotangents.shape()[0] == key_cotangents.shape()[0] && value_cotangents.shape()[1] == 128,
)]
fn padded_backward<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] key_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] value_cotangents: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let key = keys.load();
    let value = values.load();
    let query_tiles = queries.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, 128]).pad(0.0);
    let total_cotangent_tiles = total_cotangents.tiles([1, 128]).pad(0.0);
    let query_updates = query_cotangents.tiles([128, 128]);
    let key_updates = key_cotangents.tiles([256, 128]);
    let value_updates = value_cotangents.tiles([256, 128]);

    let row_head = (group as u32) * scalar::<u32>(4 / PACK) + (subgroup as u32);
    let tiles = scalar::<u32>(queries.shape()[0] * PACK / 128);
    let end = length.load();
    let count = ((end * scalar::<u32>(PACK) + 127u32) / 128u32).maximum(2u32);

    let mut key_sum = zeros::<f32>([256, 128]);
    let mut value_sum = zeros::<f32>([256, 128]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] * PACK / 128)]
    while visit < count {
        let query = query_tiles.load([visit, row_head]).reshape([128, 128]);
        let normalizer = normalizer_tiles.load([row_head, visit]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([visit, row_head]).reshape([128, 128]);
        let total_cotangent = total_cotangent_tiles.load([row_head, visit]);
        let rows = iota::<u32>(256) + (tile as u32) * 256u32;
        let mask = rows.broadcast([256, 128], [0]) < end.broadcast([256, 128], []);

        #[specialize]
        let query_cotangent = if DERIVED == 1 {
            let (query_cotangent, key_cotangent, value_cotangent) =
                tile_gradients(query, key, value, normalizer, mask, cotangent, total_cotangent);
            key_sum += key_cotangent;
            value_sum += value_cotangent;
            query_cotangent
        } else {
            let (query_cotangent, key_cotangent, value_cotangent) =
                written_tile_gradients(query, key, value, normalizer, mask, cotangent, total_cotangent);
            key_sum += key_cotangent;
            value_sum += value_cotangent;
            query_cotangent
        };

        query_updates.reduce_sum([row_head * tiles + visit, 0u32], query_stripes(query_cotangent));
        visit += 1u32;
    }

    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + (tile as u32);
    key_updates.reduce_sum([offset, 0u32], key_stripes(key_sum));
    value_updates.reduce_sum([offset, 0u32], key_stripes(value_sum));
}

/// Puts 128 query rows into the order of the accumulator of the queries.
#[kernel(inline)]
fn query_stripes(cotangent: &Array) -> Array {
    cotangent.reshape([2, 64, 2, 16, 4]).transpose([0, 3, 2, 1, 4]).reshape([128, 128])
}

/// Puts 256 rows of keys into the order of the accumulators of the keys and values.
#[kernel(inline)]
fn key_stripes(cotangent: &Array) -> Array {
    cotangent.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128])
}

/// Rounds one tile of an accumulator and puts its values into the order of the array. The 128 rows of a tile belong to
/// TOKENS tokens of `128 / TOKENS` interleaved heads. A tile consists of HALVES groups of rows, and the channels of a
/// row of HALVES interleaved groups of columns. The function `packed_backward` stores its tiles like this.
///
/// The parameter is TOKENS and not the number of heads, so that the stride of the row heads is an extent divided by a
/// constant. The verifier recognizes such a tiling. It would have to visit every point of the grid for another stride,
/// and rejects grids with more than 10,000 points in that case.
///
/// The array is an `inout` argument because the grid needs its number of heads. The kernel does not read it.
#[kernel(
    grid(row_head = cotangents.shape()[1] / (16384 / TOKENS), tile = cotangents.shape()[0] / TOKENS),
    requires = (TOKENS == 64 || TOKENS == 128) && (HALVES == 1 || HALVES == 2)
        && cotangents.shape()[0] % 128 == 0 && cotangents.shape()[1] % (16384 / TOKENS) == 0
        && sums.shape()[0] == cotangents.shape()[0] * cotangents.shape()[1] / 128 && sums.shape()[1] == 128,
)]
fn rounded_tile<const TOKENS: usize, const HALVES: usize>(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [row_head * (cotangents.shape()[0] / TOKENS) + tile, 0],
    )]
    sums: &Array,
    #[inout(data_type = BF16, rank = 2, block = [TOKENS, 16384 / TOKENS], index = [tile, row_head])]
    cotangents: &mut Array,
) {
    let stripes = sums.load().reshape([HALVES, 32 / HALVES, HALVES, 128 / HALVES, 4]);
    let rows = stripes.transpose([0, 3, 2, 1, 4]).reshape([TOKENS, 16384 / TOKENS]);
    cotangents.store(rows as bf16);
}

/// Rounds one tile of an accumulator like `rounded_tile`, for a sequence with padding. The result is zero for a tile
/// without tokens, whatever the accumulator contains there.
#[kernel(
    grid(row_head = cotangents.shape()[1] / (16384 / TOKENS), tile = cotangents.shape()[0] / TOKENS),
    requires = (TOKENS == 32 || TOKENS == 64 || TOKENS == 128) && (HALVES == 1 || HALVES == 2)
        && cotangents.shape()[0] % 128 == 0 && cotangents.shape()[1] % (16384 / TOKENS) == 0
        && sums.shape()[0] == cotangents.shape()[0] * cotangents.shape()[1] / 128 && sums.shape()[1] == 128,
)]
fn padded_tile<const TOKENS: usize, const HALVES: usize>(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [row_head * (cotangents.shape()[0] / TOKENS) + tile, 0],
    )]
    sums: &Array,
    #[inout(data_type = BF16, rank = 2, block = [TOKENS, 16384 / TOKENS], index = [tile, row_head])]
    cotangents: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let first = (tile as u32) * scalar::<u32>(TOKENS);
    let has_tokens = first.broadcast([128, 128], []) < length.load().broadcast([128, 128], []);
    let stripes = select(has_tokens, sums.load(), 0.0f32).reshape([HALVES, 32 / HALVES, HALVES, 128 / HALVES, 4]);
    let rows = stripes.transpose([0, 3, 2, 1, 4]).reshape([TOKENS, 16384 / TOKENS]);
    cotangents.store(rows as bf16);
}
