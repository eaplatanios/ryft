//! Host reference and whole-pool kernels for the page and transfer comparisons.
//!
//! Each row reads a shared prefix on page zero or three and appends to its private tail. The host derives the append
//! map and attention lengths together. The scalar oracle follows logical token positions independently of the physical
//! append offsets used by the kernel.

use pretty_assertions::assert_eq;

use ryft::kernels::KernelDefinition;
use ryft::xla::Array as DeviceArray;
use ryft::{Array, ArrayType, DataType, bf16, kernel};

use super::attention::fused_paged_decode;
use super::qualification::Sample;

/// A checked assignment of the two logical rows to physical pages.
pub(super) struct Step {
    /// Page numbers for the two pairs of slots consumed by each query.
    table: [[u32; 4]; 2],

    /// Lengths after appending, with zero for inactive queries.
    lengths: [usize; 2],

    /// Source row for each destination page.
    rows: [u32; 4],

    /// Token offset within each page, or 16 to suppress the write entirely.
    offsets: [u32; 4],
}

impl Step {
    /// Protects shared prefixes against writes and requires exclusive access to each destination.
    pub(super) fn new(
        mut table: [[u32; 4]; 2],
        mut lengths: [usize; 2],
        active: [bool; 2],
    ) -> Result<Self, &'static str> {
        let mut rows = [0; 4];
        let mut offsets = [16; 4];
        let mut uses = [0; 4];

        for row in 0..2 {
            let length = lengths[row];
            if length > 32 || (active[row] && !(16..32).contains(&length)) {
                return Err("expected one full prefix page and at most one private tail");
            }

            let live = length + usize::from(active[row]);
            for &page in &table[row][..live.div_ceil(16)] {
                let count = uses.get_mut(page as usize).ok_or("physical page out of bounds")?;
                *count += 1;
            }

            if active[row] {
                let page = table[row][length / 16] as usize;
                if matches!(page, 0 | 3) {
                    return Err("cannot append to the shared prefix");
                }
                rows[page] = row as u32;
                offsets[page] = (length % 16) as u32;
            }
            lengths[row] = if active[row] { live } else { 0 };

            // Keep even inactive indices in bounds when the program loads a tile before masking it.
            table[row][lengths[row].div_ceil(16)..].fill(0);
        }

        if offsets.iter().zip(uses).any(|(&offset, count)| offset < 16 && count != 1) {
            return Err("append requires exclusive use of the destination page");
        }

        Ok(Self { table, lengths, rows, offsets })
    }

    /// Produce device inputs and the expected cache and attention after this append.
    pub(super) fn sample(&self, state: &[Array; 2], iteration: usize, weights: &[bf16; 32]) -> Sample {
        let mut queries = vec![bf16::ZERO; 2 * 32 * 128];
        for (head, query) in queries.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            query[0] = bf16::from_f32((head % 4 + 1) as f32);
        }

        let mut expected = state.each_ref().map(|array| array.elements::<bf16>().unwrap());
        let mut keys = vec![bf16::NAN; 2 * 8 * 128];
        let mut values = keys.clone();

        for (row, &length) in self.lengths.iter().enumerate() {
            if length == 0 {
                continue;
            }

            let position = length - 1;
            let page = self.table[row][position / 16] as usize;
            for head in 0..8 {
                let destination = ((head * 4 + page) * 16 + position % 16) * 128;
                let source = (row * 8 + head) * 128;
                for channel in 0..128 {
                    let key = bf16::from_f32(-((1 + iteration + row) as f32));
                    let value = bf16::from_f32((20 + 50 * row + 10 * iteration + head + channel % 7) as f32);
                    keys[source + channel] = key;
                    values[source + channel] = value;
                    expected[0][destination + channel] = key;
                    expected[1][destination + channel] = value;
                }
            }
        }

        // The device multiplies each head by the current weights before attention. Keep the original query as the input
        // and compute that same rounded product independently for the reference.
        let input = Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 32, 128]), &queries).unwrap();
        for (head, query) in queries.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            query[0] = bf16::from_f32(query[0].to_f32() * weights[head % 32].to_f32());
        }

        let output = self.attention(&queries, &expected);
        let table =
            Array::from_elements(ArrayType::new_static(DataType::U32, [2, 2, 2]), self.table.as_flattened()).unwrap();

        // The two active slots always fit within the first split. The second split remains masked.
        let lengths = self.lengths.map(|length| [length as u32, 0]);
        let tokens = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
        Sample::new(
            vec![
                state[0].clone(),
                state[1].clone(),
                Array::from_elements(tokens.clone(), &keys).unwrap(),
                Array::from_elements(tokens, &values).unwrap(),
                Array::vector(self.rows.to_vec()).unwrap(),
                Array::vector(self.offsets.to_vec()).unwrap(),
                input,
                table,
                Array::matrix(2, 2, lengths.as_flattened().to_vec()).unwrap(),
                Array::vector(weights.to_vec()).unwrap(),
            ],
            vec![pool(&expected[0]), pool(&expected[1]), output],
        )
    }

    /// Only channel zero contributes to each score. The shared prefix has zero keys and the appends have strictly
    /// negative keys, so the maximum is zero. Round the weights to `BF16` before the value product and accumulate the
    /// normalization factor in `F32`.
    fn attention(&self, queries: &[bf16], state: &[Vec<bf16>; 2]) -> Array {
        let mut output = vec![bf16::ZERO; 2 * 32 * 128];
        for (row, &length) in self.lengths.iter().enumerate() {
            for head in 0..32 {
                let query = (row * 32 + head) * 128;
                let mut weighted = [0f32; 128];
                let mut sum = 0f32;

                for token in 0..length {
                    let page = self.table[row][token / 16] as usize;
                    let offset = ((head / 4 * 4 + page) * 16 + token % 16) * 128;
                    let score = f32::from(queries[query]) * f32::from(state[0][offset]) / 128.0f32.sqrt();
                    let weight = score.exp();
                    sum += weight;
                    let rounded = f32::from(bf16::from_f32(weight));
                    for (channel, result) in weighted.iter_mut().enumerate() {
                        *result += rounded * f32::from(state[1][offset + channel]);
                    }
                }

                for (channel, weight) in weighted.into_iter().enumerate() {
                    output[query + channel] = bf16::from_f32(weight / sum.max(1.0));
                }
            }
        }

        Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 32, 128]), &output).unwrap()
    }
}

/// Builds one dense key or value pool.
fn pool(elements: &[bf16]) -> Array {
    Array::from_elements(ArrayType::new_static(DataType::BF16, [8, 4, 16, 128]), elements).unwrap()
}

/// Distinguishable prefixes occupy pages zero and three. The first private tail starts with stale values. Uninitialized
/// lanes contain NaNs to expose reads beyond the live tokens.
pub(super) fn initial_state() -> [Array; 2] {
    let mut keys = vec![bf16::NAN; 8 * 4 * 16 * 128];
    let mut values = keys.clone();

    for head in 0..8 {
        let start = head * 4 * 16 * 128;
        keys[start..start + 31 * 128].fill(bf16::ZERO);
        values[start..start + 16 * 128].fill(bf16::ONE);
        values[start + 16 * 128..start + 31 * 128].fill(bf16::from_f32(3.0));
        keys[start + 48 * 128..start + 64 * 128].fill(bf16::ZERO);
        values[start + 48 * 128..start + 64 * 128].fill(bf16::from_f32(2.0));
    }
    [pool(&keys), pool(&values)]
}

/// Each program owns one page of one key/value head. An offset of 16 selects an entirely masked tile. Two active rows
/// can therefore append in parallel without a dynamic write set in the verifier.
#[kernel(
    grid(head = 8, page = 4),
    requires = keys.shape()[0] == 8 && keys.shape()[1] == 4 && keys.shape()[2] == 16 && keys.shape()[3] == 128
        && values.shape()[0] == 8 && values.shape()[1] == 4 && values.shape()[2] == 16 && values.shape()[3] == 128
        && key.shape()[0] == 2 && key.shape()[1] == 8 && key.shape()[2] == 128
        && value.shape()[0] == 2 && value.shape()[1] == 8 && value.shape()[2] == 128
        && rows.shape()[0] == 4 && offsets.shape()[0] == 4,
)]
fn append(
    #[inout(data_type = BF16, rank = 4, block = [1, 1, 16, 128], index = [head, page, 0, 0])] keys: &mut Array,
    #[inout(data_type = BF16, rank = 4, block = [1, 1, 16, 128], index = [head, page, 0, 0])] values: &mut Array,
    #[input(data_type = BF16, rank = 3)] key: &Array,
    #[input(data_type = BF16, rank = 3)] value: &Array,
    #[input(data_type = U32, rank = 1, block = [1], index = [page])] rows: &Array,
    #[input(data_type = U32, rank = 1, block = [1], index = [page])] offsets: &Array,
) {
    let row = rows.load().reshape([]);
    let offset = offsets.load().reshape([]);
    let new_keys = key.tiles([1, 1, 128]).pad(0.0);
    let new_values = value.tiles([1, 1, 128]).pad(0.0);
    let key_tokens = keys.tiles([1, 1, 1, 128]);
    let value_tokens = values.tiles([1, 1, 1, 128]);
    key_tokens.store([0u32, 0u32, offset, 0u32], new_keys.load([row, head, 0u32]).reshape([1, 1, 1, 128]));
    value_tokens.store([0u32, 0u32, offset, 0u32], new_values.load([row, head, 0u32]).reshape([1, 1, 1, 128]));
}

/// Verifies both definitions for the precise physical contract before either is submitted.
pub(super) fn definitions() -> (KernelDefinition, KernelDefinition) {
    let cache = ArrayType::new_static(DataType::BF16, [8, 4, 16, 128]);
    let token = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
    let pages = ArrayType::new_static(DataType::U32, [4]);
    let append = append::definition(&cache, &cache, &token, &token, &pages, &pages).unwrap();
    let attention = fused_paged_decode::definition::<0, bf16, bf16>(
        &ArrayType::new_static(DataType::BF16, [2, 32, 128]),
        &cache,
        &cache,
        &ArrayType::new_static(DataType::U32, [2, 2, 2]),
        &ArrayType::new_static(DataType::U32, [2, 2]),
    )
    .unwrap();

    append.verify().unwrap();
    attention.verify().unwrap();
    (append, attention)
}

/// Reports the first differing byte, including padding and pages unrelated to the append.
pub(super) fn check_bytes(actual: &[u8], expected: &Array) {
    let expected = expected.logical_bytes();
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.iter().zip(expected.iter()).position(|(a, b)| a != b), None);
}

/// Return the device address for comparison before and after a rejected or cancelled update.
pub(super) fn address(array: &DeviceArray) -> usize {
    array.block_until_ready().unwrap();
    let [shard] = array.shards() else { panic!("expected a single cache shard") };
    let buffer = shard.buffer().unwrap();

    // SAFETY: The owning array is live and its producer has completed. We only compare integer addresses and never
    // access device memory through them.
    unsafe { buffer.unsafe_pointer() }.unwrap()
}
