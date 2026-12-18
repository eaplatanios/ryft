//! Append one token and attend to an immutable prefix and a private tail. The host selects both pages
//! and submits only active rows, each with a post-append length in `17..=32`. No page table crosses the
//! device boundary. Rejection can discard the explicit outputs while readers retain both original pages.

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, Reshape, Slice};
use ryft_kernels::KernelDefinition;

use super::attention::attend_page;
use super::cache::{Step, TABLE, check_bytes, initial_state};
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::qualification::compare_attention;

/// One worker owns a complete key/value head and its four query heads. The selected row is static so
/// both row specializations can read the same token, weighted query and length arrays.
#[kernel(batch(key, value, queries, lengths), grid(head = 8), requires = ROW < 2)]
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
    // Read-only regions let Mosaic consume each tile at its use instead of retaining all intermediate
    // page views in shared memory. Keep all output stores outside the regions.
    let mut maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([4, 1]);
    let mut weighted = zeros::<f32>([4, 128]);
    if length > 0u32 {
        let key_page = prefix_keys.tiles([1, 16, 128]).pad(0.0);
        let value_page = prefix_values.tiles([1, 16, 128]).pad(0.0);
        let prefix_key = key_page.load([0u32, 0u32, 0u32]).reshape([16, 128]);
        let prefix_value = value_page.load([0u32, 0u32, 0u32]).reshape([16, 128]);
        (maximum, normalizer, weighted) =
            attend_page(query, prefix_key, prefix_value, positions < length, scale, maximum, normalizer, weighted);
    }

    let mut next_keys = (0.0f32 as bf16).broadcast([16, 128], []);
    let mut next_values = next_keys;
    if length > 16u32 {
        // The first new token gives length 17. Select its replacement lane without changing any stale or
        // poisoned values after the live range. Attention masks those lanes before the reductions.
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
        let (_, sum, result) =
            attend_page(query, next_keys, next_values, tail_lengths <= length, scale, maximum, normalizer, weighted);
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

#[test]
fn test_append_and_attend() {
    let rows = [define::<0>(), define::<1>()];
    assert_eq!(rows[0].1.batch(), rows[1].1.batch());
    let mut state = initial_state();
    // Fill the last and first lanes, pause the first row, then reuse its full tail for a new request.
    let steps = [([31, 16], [true, true]), ([32, 17], [false, true]), ([16, 18], [true, false])];
    for (iteration, (lengths, active)) in steps.into_iter().enumerate() {
        let sample = Step::new(TABLE, lengths, active).unwrap().sample(&state, iteration);
        let inputs = &sample.inputs;
        let packed = rows[0].1.pack(&inputs[2], &inputs[3], &inputs[6], &inputs[8]).unwrap();
        for (row, (definition, binder)) in rows.iter().enumerate() {
            if !active[row] {
                continue;
            }
            let prefix = TABLE[row][0] as usize;
            let tail = TABLE[row][1] as usize;
            let (key, value, queries, lengths) = binder.unpack(&packed).unwrap();
            let inputs = vec![
                page(&state[0], prefix),
                page(&state[1], prefix),
                page(&state[0], tail),
                page(&state[1], tail),
                key,
                value,
                queries,
                lengths,
            ];
            let (_, finish) = binder
                .bind(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5], &inputs[6], &inputs[7])
                .unwrap();
            let (keys, values, output) = finish(definition.interpret(inputs, 8).unwrap()).unwrap();
            check_bytes(&keys.logical_bytes(), &page(&sample.expected[0], tail));
            check_bytes(&values.logical_bytes(), &page(&sample.expected[1], tail));
            let expected = sample.expected[2].slice_axis(0, row, row + 1, 1).unwrap();
            compare_attention("private tail", &output.logical_bytes(), &expected);
        }
        state = [sample.expected[0].clone(), sample.expected[1].clone()];
    }
}

#[test]
fn test_compiler_admission() {
    for (definition, _) in [define::<0>(), define::<1>()] {
        let kernel = definition.verify().unwrap();
        check_mosaic("append_and_attend", &kernel);
        check_cutile("append_and_attend", &kernel);
        assert!(!matches!(check_triton("append_and_attend", &kernel), TritonResult::MissingBarrier));
    }
}
