//! Shared attention kernels for the host example and the GPU qualification tests.

use ryft::{
    Add, ConvertElementType, DataType, Dot, DotDimensionNumbers, Exp, Max, Mul, ProgramError, Reduce, ReductionKind,
    Reshape, Sub, kernel,
};

/// Token offsets within each split must fit the element type of the length and offset arrays.
const MAX_TOKEN_INDEX: usize = u32::MAX as usize;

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
        && lengths.shape()[1] == table.shape()[1] && table.shape()[2] <= MAX_TOKEN_INDEX / keys.shape()[2] + 1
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

    // The lowest finite f32 keeps the rescaling of an entirely empty split well-defined. Its two sums stay zero.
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
            // The page number selects a physical tile, not a token offset. All four queries reuse this tile.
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

/// Processes all splits for four query heads in one program. Each worker owns its output until normalization.
/// This avoids the three intermediate arrays and the second launch at the cost of less parallel work.
/// The host validates live page numbers and lengths before submission, as for [`paged_decode`]. Empty splits
/// contribute nothing. For more than two splits, the order of F32 additions can differ from [`merge`].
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
        && lengths.shape()[1] == table.shape()[1] && table.shape()[2] <= MAX_TOKEN_INDEX / keys.shape()[2] + 1
        && table.shape()[1] > 0 && table.shape()[1] <= MAX_TOKEN_INDEX,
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

        // Reset the page state at every split. Rounding weights to BF16 against a previous split's maximum
        // would change the result. Bring the two F32 contributions onto a common scale only after both dots.
        let next = merged_maximum.max(maximum);
        let previous_scale = (merged_maximum - next).exp();
        let split_scale = (maximum - next).exp();
        merged_weighted = merged_weighted * previous_scale + weighted * split_scale;
        merged_normalizer = merged_normalizer * previous_scale + normalizer * split_scale;
        merged_maximum = next;
    }
    output.store(((merged_weighted / merged_normalizer.max(1.0)) as bf16).reshape([1, 4, 128]));
}

/// Applies the mask before either reduction. Both kernels stage these operations directly in their page loops.
#[kernel(inline)]
fn attend_page(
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

    // BF16 inputs let both matrix products use tensor cores. Keep their accumulators and the sums in FP32.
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
    let scale = (maximum - maximum.reduce_max([0])).exp();
    let denominator = (sums.load().reshape([maxima.shape()[2]]) * scale).sum([0]);
    let weighted = partials.load().reshape([maxima.shape()[2], 128]);
    let numerator = (weighted * scale.reshape([maxima.shape()[2], 1])).sum([0]);
    // A nonempty row has at least one weight of one. An empty row has a zero numerator and denominator.
    output.store(((numerator / denominator.max(1.0)) as bf16).reshape([1, 1, 128]));
}
