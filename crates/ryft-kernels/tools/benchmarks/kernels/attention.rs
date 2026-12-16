//! The two-row page workloads compare whole-pool attention with a fused update of one private tail. Both paths use the
//! same masked page update and `F32` softmax accumulators.

use ryft::{
    Add, ConvertElementType, DataType, Dot, DotDimensionNumbers, Exp, Max, Mul, ProgramError, Reduce, ReductionKind,
    Reshape, Sub, kernel,
};

/// A worker owns the four queries of one key/value head. Each split holds two page indices. The host checks
/// every live index and length before submission. Empty splits contribute nothing. The unrolled schedule also
/// needs valid indices for inactive slots because it visits both pages and masks their contents.
#[kernel(
    grid(row = queries.shape()[0], head = keys.shape()[0]),
    requires = (UNROLL == 0 || UNROLL == table.shape()[2])
        && queries.shape()[1] == 4 * keys.shape()[0] && queries.shape()[2] == 128
        && keys.shape()[0] > 0 && keys.shape()[3] == 128
        && keys.shape()[2] == 16
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1] && table.shape()[1] > 0 && table.shape()[2] == 2,
)]
pub(super) fn fused_paged_decode<const UNROLL: usize>(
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
        if UNROLL == 0 {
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
        } else {
            #[unroll]
            for index in 0..UNROLL {
                let slot = scalar::<u32>(index);
                let start = slot * page_size;
                let page = pages.load([row, split, slot]).reshape([]);
                let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
                let live = iota::<u32>(keys.shape()[2]) + start < length;
                (maximum, normalizer, weighted) =
                    attend_page(query, key, value, live, score_scale, maximum, normalizer, weighted);
            }
        }

        (merged_maximum, merged_normalizer, merged_weighted) =
            merge_split(merged_maximum, merged_normalizer, merged_weighted, maximum, normalizer, weighted);
    }

    output.store(((merged_weighted / merged_normalizer.max(1.0)) as bf16).reshape([1, 4, 128]));
}

/// Applies the mask before either reduction. All kernels stage these operations directly in their page loops.
#[kernel(inline)]
pub(super) fn attend_page(
    query: &Array,
    key: &Array,
    value: &Array,
    live: &Array,
    score_scale: &Array,
    maximum: &Array,
    normalizer: &Array,
    weighted: &Array,
) -> (Array, Array, Array) {
    // Zeroing a padded key would still give it a softmax weight. Exclude it before taking the maximum and mask padded
    // values too, since multiplying a NaN by a zero weight still gives a NaN.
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

/// Incorporates one masked page into the softmax of four queries. The kernel borrows the old accumulator values and
/// replaces all three together.
fn online_softmax_update<V>(
    maximum: &V,
    normalizer: &V,
    weighted: &V,
    scores: &V,
    valid_values: &V,
) -> Result<(V, V, V), ProgramError>
where
    V: Max + Reduce + Reshape + Sub + Exp + Mul + ConvertElementType + Dot + Add,
{
    // When the maximum rises, both old sums must use the new scale. This is what makes the update equivalent to a
    // single softmax over every page seen so far.
    let next = maximum.max(&scores.reduce(&[1], ReductionKind::Max)?.reshape([4, 1])?)?;
    let scale = maximum.sub(&next)?.exp()?;
    let weights = scores.sub(&next)?.exp()?;

    // `BF16` inputs let both matrix products use tensor cores. Keep their accumulators and the sums in `FP32`.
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
