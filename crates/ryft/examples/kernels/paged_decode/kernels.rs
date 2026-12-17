//! Shared attention kernels for the host example and the GPU qualification tests.

use ryft::{
    Add, ConvertElementType, DataType, Dot, DotDimensionNumbers, Exp, Max, Mul, ProgramError, Reduce, ReductionKind,
    Reshape, Sub, kernel,
};

/// Token offsets within each split and indices of splits and projection tiles must fit a `U32` scalar.
const MAX_INDEX: usize = u32::MAX as usize;

/// Number of output channels one worker projects. Triton's `BF16` dot requires at least sixteen columns.
#[cfg(test)]
pub(crate) const PROJECTION_TILE: usize = 16;

/// Streams one group's keys and values through an online softmax. The [`kernel`] macro generates both a host
/// callable and a portable definition that the GPU compiler can specialize to the inputs' shapes.
///
/// Set `BOUNDED` to one to stop at the last live page. Zero uses a fixed number of iterations and guards
/// each page load. Both paths use the same page update and skip empty splits.
///
/// # Parameters
///
///   - `queries`: Four query heads per key/value head, shaped `[batch, 4 * groups, 128]`.
///   - `keys`: Physical pages shaped `[groups, pages, tokens per page, 128]`.
///   - `values`: Values with the same shape and page order as `keys`.
///   - `table`: Physical page numbers in logical order, shaped `[batch, splits, slots per split]`.
///   - `lengths`: Number of live tokens in each split, shaped `[batch, splits]`.
///   - `maxima`: Largest logit seen by each query in each split, shaped `[batch, 4 * groups, splits]`.
///   - `sums`: Sums of weights relative to `maxima`, shaped `[batch, 4 * groups, splits]`.
///   - `partials`: Unnormalized weighted values, shaped `[batch, 4 * groups, splits, 128]`.
#[kernel(
    grid(row = queries.shape()[0], head = keys.shape()[0], split = table.shape()[1]),
    requires = queries.shape()[1] == 4 * keys.shape()[0] && queries.shape()[2] == 128
        && keys.shape()[0] > 0 && keys.shape()[3] == 128
        && (keys.shape()[2] == 16 || keys.shape()[2] == 32 || keys.shape()[2] == 64)
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1] && table.shape()[2] <= MAX_INDEX / keys.shape()[2] + 1
        && BOUNDED <= 1,
)]
pub(crate) fn paged_decode<const BOUNDED: usize>(
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4)] keys: &Array,
    #[input(data_type = BF16, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2, block = [1, 1], index = [row, split])] lengths: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], queries.shape()[1], table.shape()[1]],
        block = [1, 4, 1],
        index = [row, head, split],
    )]
    maxima: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], queries.shape()[1], table.shape()[1]],
        block = [1, 4, 1],
        index = [row, head, split],
    )]
    sums: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], queries.shape()[1], table.shape()[1], 128],
        block = [1, 4, 1, 128],
        index = [row, head, split, 0],
    )]
    partials: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let length = lengths.load().reshape([]);
    let pages = table.tiles([1, 1, 1]).pad(0);
    let key_pages = keys.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let value_pages = values.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);

    // The lowest finite `f32` keeps the rescaling of an entirely empty split well-defined. Its two sums stay zero.
    let mut maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([4, 1]);
    let mut weighted = zeros::<f32>([4, 128]);
    let score_scale = 128.0f32.rsqrt();
    let page_size = scalar::<u32>(keys.shape()[2]);
    #[specialize]
    if BOUNDED == 1 && table.shape()[2] > 0 {
        let mut slot = 0u32;
        #[bound(table.shape()[2])]
        while slot * page_size < length {
            let start = slot * page_size;

            // The page number selects the physical tile shared by all four queries. The token offset `start`
            // determines which positions of the tile are live.
            let page = pages.load([row, split, slot]).reshape([]);
            let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
            let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);

            let live = iota::<u32>(keys.shape()[2]) + start < length;
            (maximum, normalizer, weighted) =
                attend_page(query, key, value, live, score_scale, maximum, normalizer, weighted);
            slot += 1u32;
        }
    } else {
        for slot in 0..table.shape()[2] {
            let start = (slot as u32) * page_size;
            if start < length {
                let page = pages.load([row, split, slot as u32]).reshape([]);
                let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let live = iota::<u32>(keys.shape()[2]) + start < length;
                (maximum, normalizer, weighted) =
                    attend_page(query, key, value, live, score_scale, maximum, normalizer, weighted);
            }
        }
    }
    maxima.store(maximum.reshape([1, 4, 1]));
    sums.store(normalizer.reshape([1, 4, 1]));
    partials.store(weighted.reshape([1, 4, 1, 128]));
}

/// Processes all splits for four query heads in one program. Each worker owns its output until normalization. This
/// avoids the three intermediate arrays and the second launch at the cost of less parallel work. The host validates
/// live page numbers and lengths before submission, as for [`paged_decode`]. Empty splits contribute nothing. For more
/// than two splits, the order of `F32` additions can differ from [`merge`].
///
/// # Parameters
///
///   - `queries`: Four query heads per key/value head, shaped `[batch, 4 * groups, 128]`.
///   - `keys`: Physical pages shaped `[groups, pages, tokens per page, 128]`.
///   - `values`: Values with the same shape and page order as `keys`.
///   - `table`: Physical page numbers in logical order, shaped `[batch, splits, slots per split]`.
///   - `lengths`: Number of live tokens in each split, shaped `[batch, splits]`.
///   - `output`: Normalized values shaped `[batch, 4 * groups, 128]`.
#[kernel(
    grid(row = queries.shape()[0], head = keys.shape()[0]),
    requires = queries.shape()[1] == 4 * keys.shape()[0] && queries.shape()[2] == 128
        && keys.shape()[0] > 0 && keys.shape()[3] == 128
        && (keys.shape()[2] == 16 || keys.shape()[2] == 32 || keys.shape()[2] == 64)
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1] && table.shape()[2] <= MAX_INDEX / keys.shape()[2] + 1
        && table.shape()[1] > 0 && table.shape()[1] <= MAX_INDEX,
)]
pub(crate) fn fused_paged_decode(
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4)] keys: &Array,
    #[input(data_type = BF16, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2)] lengths: &Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1], 128],
        block = [1, 4, 128],
        index = [row, head, 0],
    )]
    output: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let split_lengths = lengths.tiles([1, 1]).pad(0);
    let pages = table.tiles([1, 1, 1]).pad(0);
    let key_pages = keys.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let value_pages = values.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let mut merged_maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut merged_normalizer = zeros::<f32>([4, 1]);
    let mut merged_weighted = zeros::<f32>([4, 128]);

    for part in 0..table.shape()[1] {
        let split = part as u32;
        let length = split_lengths.load([row, split]).reshape([]);
        let mut maximum = full::<f32>([4, 1], -3.4028235e38);
        let mut normalizer = zeros::<f32>([4, 1]);
        let mut weighted = zeros::<f32>([4, 128]);
        let score_scale = 128.0f32.rsqrt();
        let page_size = scalar::<u32>(keys.shape()[2]);
        #[specialize]
        if table.shape()[2] > 0 {
            let mut slot = 0u32;
            #[bound(table.shape()[2])]
            while slot * page_size < length {
                let start = slot * page_size;
                let page = pages.load([row, split, slot]).reshape([]);
                let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let live = iota::<u32>(keys.shape()[2]) + start < length;
                (maximum, normalizer, weighted) =
                    attend_page(query, key, value, live, score_scale, maximum, normalizer, weighted);
                slot += 1u32;
            }
        }

        (merged_maximum, merged_normalizer, merged_weighted) =
            merge_split(merged_maximum, merged_normalizer, merged_weighted, maximum, normalizer, weighted);
    }
    output.store(((merged_weighted / merged_normalizer.max(1.0)) as bf16).reshape([1, 4, 128]));
}

/// Projects the four query heads of one group after the same bounded attention as [`fused_paged_decode`].
/// Each worker owns a tile of output channels. This repeats the attention work across output tiles but
/// keeps the normalized context local. [`merge_projection`] combines the independent group contributions.
///
/// # Parameters
///
///   - `queries`, `keys`, `values`, `table`, `lengths`: The same inputs as [`fused_paged_decode`].
///   - `weights`: `BF16` output projection shaped `[hidden, 4 * groups * 128]`. Within each output channel the input
///     channels are ordered by group, query head and then head channel.
///   - `partials`: `F32` contributions shaped `[batch, groups, hidden]`.
#[cfg(test)]
#[kernel(
    grid(row = queries.shape()[0], head = keys.shape()[0], tile = weights.shape()[0].div_ceil(PROJECTION_TILE)),
    requires = queries.shape()[1] == 4 * keys.shape()[0] && queries.shape()[2] == 128
        && keys.shape()[0] > 0 && keys.shape()[3] == 128
        && (keys.shape()[2] == 16 || keys.shape()[2] == 32 || keys.shape()[2] == 64)
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1] && table.shape()[2] <= MAX_INDEX / keys.shape()[2] + 1
        && table.shape()[1] > 0 && table.shape()[1] <= MAX_INDEX
        && keys.shape()[0] <= MAX_INDEX / 4 + 1
        && weights.shape()[0] > 0 && weights.shape()[1] == queries.shape()[1] * 128,
)]
pub(crate) fn projected_paged_decode(
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4)] keys: &Array,
    #[input(data_type = BF16, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2)] lengths: &Array,
    #[input(data_type = BF16, rank = 2)] weights: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], keys.shape()[0], weights.shape()[0]],
        block = [1, 1, PROJECTION_TILE],
        index = [row, head, tile],
        boundary = masked,
    )]
    partials: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let split_lengths = lengths.tiles([1, 1]).pad(0);
    let pages = table.tiles([1, 1, 1]).pad(0);
    let key_pages = keys.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let value_pages = values.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let mut merged_maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut merged_normalizer = zeros::<f32>([4, 1]);
    let mut merged_weighted = zeros::<f32>([4, 128]);

    for part in 0..table.shape()[1] {
        let split = part as u32;
        let length = split_lengths.load([row, split]).reshape([]);
        let mut maximum = full::<f32>([4, 1], -3.4028235e38);
        let mut normalizer = zeros::<f32>([4, 1]);
        let mut weighted = zeros::<f32>([4, 128]);
        let score_scale = 128.0f32.rsqrt();
        let page_size = scalar::<u32>(keys.shape()[2]);
        #[specialize]
        if table.shape()[2] > 0 {
            let mut slot = 0u32;
            #[bound(table.shape()[2])]
            while slot * page_size < length {
                let start = slot * page_size;
                let page = pages.load([row, split, slot]).reshape([]);
                let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let live = iota::<u32>(keys.shape()[2]) + start < length;
                (maximum, normalizer, weighted) =
                    attend_page(query, key, value, live, score_scale, maximum, normalizer, weighted);
                slot += 1u32;
            }
        }

        (merged_maximum, merged_normalizer, merged_weighted) =
            merge_split(merged_maximum, merged_normalizer, merged_weighted, maximum, normalizer, weighted);
    }

    // A full 512-channel weight tile and its transpose would exceed the shared memory budget on Mosaic. Select one
    // query head at a time. Only that head contributes to the sum, so rounding its context to `BF16` before the dot
    // matches the standalone attention result.
    let context = merged_weighted / merged_normalizer.max(1.0);
    let weight_tiles = weights.tiles([PROJECTION_TILE, 128]).pad(0.0);
    let mut projected = zeros::<f32>([1, PROJECTION_TILE]);
    for part in 0..4 {
        let index = part as u32;
        let weight = weight_tiles.load([tile, (head as u32) * 4u32 + index]);
        let matching = (iota::<u32>(4) == index).broadcast([4, 128], [0]);
        let channels = select(matching, context, 0.0).sum([0]) as bf16;
        projected += channels.reshape([1, 128]).dot::<f32>(weight.transpose([1, 0]));
    }
    partials.store(projected.reshape([1, 1, PROJECTION_TILE]));
}

/// Combines all group contributions in `F32` before rounding the final [`projected_paged_decode`] result to `BF16`.
#[cfg(test)]
#[kernel(
    grid(row = partials.shape()[0], tile = partials.shape()[2].div_ceil(PROJECTION_TILE)),
    requires = partials.shape()[1] > 0 && partials.shape()[2] > 0,
)]
pub(crate) fn merge_projection(
    #[input(
        data_type = F32,
        rank = 3,
        block = [1, partials.shape()[1], PROJECTION_TILE],
        index = [row, 0, tile],
        boundary = masked,
    )]
    partials: &Array,
    #[output(
        data_type = BF16,
        shape = [partials.shape()[0], partials.shape()[2]],
        block = [1, PROJECTION_TILE],
        index = [row, tile],
        boundary = masked,
    )]
    output: &mut Array,
) {
    output.store(partials.load_or(0.0).sum([1]) as bf16);
}

/// Applies the mask before either reduction. All kernels stage these operations directly in their page loops.
#[kernel(inline)]
pub(crate) fn attend_page(
    query: &Array,
    key: &Array,
    value: &Array,
    live: &Array,
    score_scale: &Array,
    maximum: &Array,
    normalizer: &Array,
    weighted: &Array,
) -> (Array, Array, Array) {
    // Zeroing a padded key would still give it a softmax weight. Exclude it before taking the maximum
    // and mask padded values too, since multiplying a NaN by a zero weight still gives a NaN.
    let logits = query.dot::<f32>(key.transpose([1, 0])) * score_scale;
    let scores = select(live.broadcast([4, key.shape()[0]], [1]), logits, -3.4028235e38);
    let valid_values = select(live.broadcast([key.shape()[0], 128], [0]), value, 0.0);

    let (next, sum, partial) = online_softmax_update(maximum, normalizer, weighted, scores, valid_values);
    (next, sum, partial)
}

/// Brings two contributions onto a common `F32` scale only after their page dots. Using a previous split's maximum when
/// rounding a page's weights to `BF16` would change the result.
#[kernel(inline)]
fn merge_split(
    merged_maximum: &Array,
    merged_normalizer: &Array,
    merged_weighted: &Array,
    maximum: &Array,
    normalizer: &Array,
    weighted: &Array,
) -> (Array, Array, Array) {
    let next = merged_maximum.max(maximum);
    let previous_scale = (merged_maximum - next).exp();
    let split_scale = (maximum - next).exp();
    let numerator = merged_weighted * previous_scale + weighted * split_scale;
    let denominator = merged_normalizer * previous_scale + normalizer * split_scale;
    (next, denominator, numerator)
}

/// Incorporates one masked page into the softmax of four queries. The kernel borrows the old accumulator values
/// and replaces all three together. This function also works on ordinary arrays outside a kernel.
pub(crate) fn online_softmax_update<V>(
    maximum: &V,
    normalizer: &V,
    weighted: &V,
    scores: &V,
    valid_values: &V,
) -> Result<(V, V, V), ProgramError>
where
    V: Max + Reduce + Reshape + Sub + Exp + Mul + ConvertElementType + Dot + Add,
{
    // When the maximum rises, both old sums must use the new scale. This is what makes the update
    // equivalent to a single softmax over every page seen so far.
    let next = maximum.max(&scores.reduce(&[1], ReductionKind::Max)?.reshape([4, 1])?)?;
    let scale = maximum.sub(&next)?.exp()?;
    let weights = scores.sub(&next)?.exp()?;

    // `BF16` inputs let both matrix products use tensor cores. Keep their accumulators and the sums in `F32`.
    let rescaled = weighted.mul(&scale)?;
    let contribution = weights.convert_element_type(DataType::BF16)?.dot_with_accumulation_type(
        valid_values,
        &DotDimensionNumbers::matmul(),
        DataType::F32,
    )?;
    let weighted = rescaled.add(&contribution)?;
    let normalizer = normalizer.mul(&scale)?.add(&weights.reduce(&[1], ReductionKind::Sum)?.reshape([4, 1])?)?;

    Ok((next, normalizer, weighted))
}

/// Combines independent page ranges for one query. Changing the reference maximum rescales each split's
/// unnormalized weights in exactly the same way as adding another page.
#[kernel(
    grid(row = maxima.shape()[0], head = maxima.shape()[1]),
    requires = maxima.shape()[2] > 0
        && sums.shape()[0] == maxima.shape()[0] && sums.shape()[1] == maxima.shape()[1]
        && sums.shape()[2] == maxima.shape()[2]
        && partials.shape()[0] == maxima.shape()[0] && partials.shape()[1] == maxima.shape()[1]
        && partials.shape()[2] == maxima.shape()[2] && partials.shape()[3] == 128,
)]
pub(crate) fn merge(
    #[input(data_type = F32, rank = 3, block = [1, 1, maxima.shape()[2]], index = [row, head, 0])] maxima: &Array,
    #[input(data_type = F32, rank = 3, block = [1, 1, maxima.shape()[2]], index = [row, head, 0])] sums: &Array,
    #[input(data_type = F32, rank = 4, block = [1, 1, maxima.shape()[2], 128], index = [row, head, 0, 0])]
    partials: &Array,
    #[output(
        data_type = BF16,
        shape = [maxima.shape()[0], maxima.shape()[1], 128],
        block = [1, 1, 128],
        index = [row, head, 0],
    )]
    output: &mut Array,
) {
    let maximum = maxima.load().reshape([maxima.shape()[2]]);

    // Each split subtracted its own maximum before exponentiating. Multiplying both sums by `exp(local - global)`
    // puts every split on the same scale before we normalize once across the whole sequence.
    let scale = (maximum - maximum.reduce_max([0])).exp();
    let denominator = (sums.load().reshape([maxima.shape()[2]]) * scale).sum([0]);
    let weighted = partials.load().reshape([maxima.shape()[2], 128]);
    let numerator = (weighted * scale.reshape([maxima.shape()[2], 1])).sum([0]);

    // A non-empty row has at least one weight of one. For an empty row the numerator is zero, so clamping the
    // denominator to one returns zero without dividing by zero.
    output.store(((numerator / denominator.max(1.0)) as bf16).reshape([1, 1, 128]));
}
