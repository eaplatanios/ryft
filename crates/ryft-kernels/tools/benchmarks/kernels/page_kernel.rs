//! Append one token and attend to an immutable prefix and a private tail. The host selects both pages and submits only
//! active rows, each with a post-append length in `17..=32`. No page table crosses the device boundary. Rejection can
//! discard the explicit outputs while readers retain both original pages.

use ryft::kernels::KernelDefinition;
use ryft::{Array, ArrayType, DataType, Reshape, Slice, bf16, kernel};

use super::attention::attend_page;

/// One worker owns a complete key/value head and its four query heads. The selected row is static so both row
/// specializations can read the same token, weighted query and length arrays.
#[kernel(batch(key, value, queries, lengths), grid(head = 8), requires = ROW < 2, inline_helpers(attend_page))]
pub(super) fn append_and_attend<const ROW: usize>(
    #[input(data_type = BF16, rank = 3, block = [1, 16, 128], index = [head, 0, 0])] prefix_keys: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 16, 128], index = [head, 0, 0])] prefix_values: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 16, 128], index = [head, 0, 0])] tail_keys: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 16, 128], index = [head, 0, 0])] tail_values: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 1, 128], index = [ROW, head, 0])] key: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 1, 128], index = [ROW, head, 0])] value: &Array,
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [ROW, head, 0])] queries: &Array,
    #[input(data_type = U32, rank = 2, block = [1, 1], index = [ROW, 0])] lengths: &Array,
    #[output(data_type = BF16, shape = [8, 16, 128], block = [1, 16, 128], index = [head, 0, 0])] keys: &mut Array,
    #[output(data_type = BF16, shape = [8, 16, 128], block = [1, 16, 128], index = [head, 0, 0])] values: &mut Array,
    #[output(data_type = BF16, shape = [1, 32, 128], block = [1, 4, 128], index = [0, head, 0])] output: &mut Array,
) {
    let query = queries.index(0, 0).load();
    let length = lengths.load().reshape([]);
    let positions = iota::<u32>(16);
    let scale = 128.0f32.rsqrt();

    // Read-only regions let Mosaic consume each tile at its use instead of retaining all intermediate page views in
    // shared memory. Keep all output stores outside the regions.
    let mut maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([4, 1]);
    let mut weighted = zeros::<f32>([4, 128]);

    if length > 0u32 {
        let key_page = prefix_keys.tiles([1, 16, 128]).pad(0.0);
        let value_page = prefix_values.tiles([1, 16, 128]).pad(0.0);
        let prefix_key = key_page.load([0u32, 0u32, 0u32]).reshape([16, 128]);
        let prefix_value = value_page.load([0u32, 0u32, 0u32]).reshape([16, 128]);
        let live = positions < length;
        (maximum, normalizer, weighted) =
            attend_page::<bf16>(query, prefix_key, prefix_value, live, scale, maximum, normalizer, weighted);
    }

    let mut next_keys = (0.0f32 as bf16).broadcast([16, 128], []);
    let mut next_values = next_keys;
    if length > 16u32 {
        // The first new token gives length 17. Select its replacement lane without changing any stale or poisoned
        // values after the live range. Attention masks those lanes before the reductions.
        let tail_lengths = positions + 17u32;

        let append = (tail_lengths == length).broadcast([16, 128], [0]);
        let key_token = key.tiles([1, 1, 128]).pad(0.0);
        let value_token = value.tiles([1, 1, 128]).pad(0.0);
        let new_key = key_token.load([0u32, 0u32, 0u32]).reshape([128]).broadcast([16, 128], [1]);
        let new_value = value_token.load([0u32, 0u32, 0u32]).reshape([128]).broadcast([16, 128], [1]);
        let key_page = tail_keys.tiles([1, 16, 128]).pad(0.0);
        let value_page = tail_values.tiles([1, 16, 128]).pad(0.0);

        next_keys = select(append, new_key, key_page.load([0u32, 0u32, 0u32]).reshape([16, 128]));
        next_values = select(append, new_value, value_page.load([0u32, 0u32, 0u32]).reshape([16, 128]));

        let live = tail_lengths <= length;
        let (_, sum, result) =
            attend_page::<bf16>(query, next_keys, next_values, live, scale, maximum, normalizer, weighted);

        normalizer = sum;
        weighted = result;
    }

    keys.index(0, 0).store(next_keys);
    values.index(0, 0).store(next_values);
    output.index(0, 0).store((weighted / normalizer.maximum(1.0)) as bf16);
}

/// Verifies the row specialization and retains its argument and result checks for subsequent calls.
pub(super) fn define<const ROW: usize>() -> (KernelDefinition, append_and_attend::Binder) {
    let page = ArrayType::new_static(DataType::BF16, [8, 16, 128]);
    let token = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
    let queries = ArrayType::new_static(DataType::BF16, [2, 32, 128]);
    let lengths = ArrayType::new_static(DataType::U32, [2, 2]);
    let (definition, binder) =
        append_and_attend::specialize::<ROW>(&page, &page, &page, &page, &token, &token, &queries, &lengths).unwrap();
    definition.verify().unwrap();
    (definition, binder)
}

/// Extracts one physical page from the independent whole-pool reference.
pub(super) fn page(pool: &Array, number: usize) -> Array {
    pool.slice_axis(1, number, number + 1, 1).unwrap().reshape([8, 16, 128]).unwrap()
}
