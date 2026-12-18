//! The whole-pool and private-tail workloads share a masked page update with `F32` accumulators. The unrolled
//! whole-pool definition also specifies the exact computation of the native attention benchmark.

use ryft_core::ArrayElement;
use ryft_macros::kernel;

/// A worker owns the four queries of one key/value head. Each split holds two page indices. Empty splits contribute
/// nothing. The unrolled schedule visits both pages, padding out-of-range indices with zeros and masking tokens by
/// length. Queries, keys and outputs share `Query`. Weights round to `Value` before multiplying the value pages.
#[kernel(
    crate = "ryft_kernels",
    inline_helpers(attend_page),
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
pub(crate) fn fused_paged_decode<const UNROLL: usize, Query: ArrayElement, Value: ArrayElement>(
    #[input(data_type = Query, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = Query, rank = 4)] keys: &Array,
    #[input(data_type = Value, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2)] lengths: &Array,
    #[output(
        data_type = Query,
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
                    attend_page::<Value>(query, key, value, live, score_scale, maximum, normalizer, weighted);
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
                    attend_page::<Value>(query, key, value, live, score_scale, maximum, normalizer, weighted);
            }
        }

        (merged_maximum, merged_normalizer, merged_weighted) =
            merge_split(merged_maximum, merged_normalizer, merged_weighted, maximum, normalizer, weighted);
    }

    output.store(((merged_weighted / merged_normalizer.maximum(1.0)) as Query).reshape([1, 4, 128]));
}

/// Applies the mask before either reduction. All kernels stage these operations directly in their page loops.
#[kernel(crate = "ryft_kernels", inline)]
pub(super) fn attend_page<Value: ArrayElement>(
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

    // When the maximum rises, both old sums must use the new scale. Only the value product takes rounded weights.
    let next = maximum.maximum(scores.reduce_max([1]).reshape([4, 1]));
    let scale = (maximum - next).exp();
    let weights = (scores - next).exp();
    let partial = weighted * scale + (weights as Value).dot::<f32>(valid_values);
    let sum = normalizer * scale + weights.sum([1]).reshape([4, 1]);
    (next, sum, partial)
}

/// Brings two contributions onto a common `F32` scale only after their page dots. Using a previous split's maximum when
/// rounding a page's weights would change the result.
#[kernel(crate = "ryft_kernels", inline)]
fn merge_split(
    merged_maximum: &Array,
    merged_normalizer: &Array,
    merged_weighted: &Array,
    maximum: &Array,
    normalizer: &Array,
    weighted: &Array,
) -> (Array, Array, Array) {
    let next = merged_maximum.maximum(maximum);
    let previous_scale = (merged_maximum - next).exp();
    let split_scale = (maximum - next).exp();
    let numerator = merged_weighted * previous_scale + weighted * split_scale;
    let denominator = merged_normalizer * previous_scale + normalizer * split_scale;
    (next, denominator, numerator)
}
