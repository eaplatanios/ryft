//! Matched paged attention workloads and an independent scalar reference for the static worker sweep.
//!
//! A row owns a contiguous sequence of logical tokens. Its splits are consecutive ranges of whole pages,
//! except for a possible tail in the last live split. This lets a single worker visit exactly the same
//! tokens by flattening the table and adding the lengths. The two layouts need separate references because
//! resetting the maximum at a split boundary can change which weights round up to BF16.

use pretty_assertions::assert_eq;
use ryft::bf16;
use ryft_core::{Array, ArrayType, DataType};

use super::qualification::{Sample, compare_attention, decoder};

/// Number of query heads served by one key and value head.
const GROUP_SIZE: usize = 4;

/// Number of channels in each query, key or value.
const WIDTH: usize = 128;

/// Dynamic inputs to run on the same executable without changing the shape or allocation size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pattern {
    /// No live tokens. Even the first physical page contains only NaNs.
    Empty,

    /// All slots full, with a distinct physical page for every slot.
    Full,

    /// Long, short and idle rows with shared prefixes and partially filled last pages.
    Skewed,

    /// The same logical data as [`Self::Skewed`] in a different physical order.
    Permuted,

    /// Large positive and negative scores, rising page maxima and weights straddling a BF16 midpoint.
    Rescale,
}

impl Pattern {
    /// All data patterns for one shape.
    pub(super) const ALL: [Self; 5] = [Self::Empty, Self::Full, Self::Skewed, Self::Permuted, Self::Rescale];

    /// Stable label for the measurement records.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Full => "full",
            Self::Skewed => "skewed",
            Self::Permuted => "permuted",
            Self::Rescale => "rescale",
        }
    }
}

/// One static problem size, with one worker per row, group and split in the parallel schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Workload {
    /// Number of independent queries per head.
    rows: usize,

    /// Number of key and value heads.
    groups: usize,

    /// Number of consecutive ranges of pages per row.
    splits: usize,

    /// Maximum pages in one split.
    slots: usize,

    /// Tokens per page.
    page_size: usize,
}

impl Workload {
    /// Describes static extents. Physical page IDs and token offsets must fit U32 even for the single split.
    pub(super) const fn new(rows: usize, groups: usize, splits: usize, slots: usize, page_size: usize) -> Self {
        assert!(rows > 0 && groups > 0 && splits > 0 && slots > 0);
        assert!(matches!(page_size, 16 | 32 | 64));
        assert!(splits <= u32::MAX as usize / slots / page_size);
        assert!(rows <= u32::MAX as usize / slots / splits);
        Self { rows, groups, splits, slots, page_size }
    }

    /// Number of query rows.
    pub(super) const fn rows(self) -> usize {
        self.rows
    }

    /// Number of key and value heads.
    pub(super) const fn groups(self) -> usize {
        self.groups
    }

    /// Number of splits per row.
    pub(super) const fn splits(self) -> usize {
        self.splits
    }

    /// Number of page slots per split.
    pub(super) const fn slots(self) -> usize {
        self.slots
    }

    /// Tokens per page.
    pub(super) const fn page_size(self) -> usize {
        self.page_size
    }

    /// Same total capacity, with a single range per row.
    pub(super) const fn single(self) -> Self {
        Self { splits: 1, slots: self.splits * self.slots, ..self }
    }

    /// Live token counts in row-major order, one per row and split. Skewed rows include a long context,
    /// a one-token context, a split crossing, an idle row and lengths on both sides of a page boundary.
    pub(super) fn lengths(self, pattern: Pattern) -> Vec<usize> {
        let capacity = self.slots * self.page_size;
        let total = self.splits * capacity;
        let mut lengths = Vec::with_capacity(self.rows * self.splits);
        for row in 0..self.rows {
            let tokens = match pattern {
                Pattern::Empty => 0,
                Pattern::Full | Pattern::Rescale => total,
                Pattern::Skewed | Pattern::Permuted => {
                    let counts =
                        [total - 3, 1, total / 2 + 1, 0, self.page_size - 1, self.page_size + 1, total, total / 4];
                    counts[row % counts.len()].min(total)
                }
            };
            lengths.extend((0..self.splits).map(|split| tokens.saturating_sub(split * capacity).min(capacity)));
        }
        lengths
    }

    /// Returns the five inputs, three split intermediates and final normalized output.
    pub(super) fn sample(self, pattern: Pattern) -> Sample {
        let lengths = self.lengths(pattern);
        let heads = GROUP_SIZE * self.groups;
        let pages = self.rows * self.splits * self.slots;
        let mut queries = vec![bf16::ZERO; self.rows * heads * WIDTH];
        for (index, query) in queries.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            if pattern == Pattern::Rescale {
                match index % GROUP_SIZE {
                    0 => query[0] = bf16::from_f32(8.0),
                    1 => query[0] = bf16::from_f32(-8.0),
                    2 => query[1] = bf16::ONE,
                    _ => query[2] = bf16::from_f32(8.0),
                }
            } else {
                for (channel, value) in query.iter_mut().enumerate() {
                    *value = bf16::from_f32(((index * 11 + channel * 7) % 17) as f32 / 8.0 - 1.0);
                }
                query[WIDTH - 1] = bf16::from_f32(1.125);
            }
        }

        let mut table = (0..pages as u32).collect::<Vec<_>>();
        if pattern == Pattern::Permuted {
            // A reproducible shuffle changes only the physical allocation, including the shared prefix page.
            let mut state = 7u32;
            for index in (1..pages).rev() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                table.swap(index, state as usize % (index + 1));
            }
        }
        let mut keys = vec![bf16::NAN; self.groups * pages * self.page_size * WIDTH];
        let mut values = keys.clone();
        for (logical, &length) in lengths.iter().enumerate() {
            let row = logical / self.splits;
            for slot in 0..length.div_ceil(self.page_size) {
                let index = logical * self.slots + slot;
                let position = index % (self.splits * self.slots);
                if matches!(pattern, Pattern::Skewed | Pattern::Permuted)
                    && row > 0
                    && position == 0
                    && length >= self.page_size
                    && lengths[0] >= self.page_size
                {
                    table[index] = table[0];
                    continue;
                }
                for group in 0..self.groups {
                    let page = group * pages + table[index] as usize;
                    for token in 0..self.page_size.min(length - slot * self.page_size) {
                        let offset = (page * self.page_size + token) * WIDTH;
                        let seed = (group * pages + index) * self.page_size + token;
                        let key = &mut keys[offset..offset + WIDTH];
                        for channel in 0..WIDTH {
                            let sign = if channel % 2 == 0 { 1.0 } else { -1.0 };
                            let value = ((seed * 13 + channel * 7) % 31 + 1) as f32 / 16.0;
                            values[offset + channel] = bf16::from_f32(sign * value);
                        }
                        if pattern == Pattern::Rescale {
                            key.fill(bf16::ZERO);
                            // Opposite queries see increasing and decreasing maxima above 100 in magnitude.
                            key[0] = bf16::from_f32((160 + 2 * (position % 32) - token % 7) as f32);
                            // After scaling and exponentiation the non-zero entries fall just above and below
                            // 1 - 2^-9, halfway between 1 and the next smaller representable BF16 value.
                            key[1] = bf16::from_f32(-[0.0, 181.0, 182.0][token % 3] / 8192.0);
                            key[2] = bf16::from_f32(if token % 2 == 0 { 224.0 } else { -224.0 });
                        } else {
                            for (channel, value) in key.iter_mut().enumerate() {
                                *value = bf16::from_f32(((seed * 5 + channel * 3) % 19) as f32 / 8.0 - 1.0);
                            }
                            // The last product is exact in F32 but cannot be represented by BF16.
                            key[WIDTH - 1] = bf16::from_f32(137.0 / 128.0);
                        }
                    }
                }
            }
        }

        let query_type = ArrayType::new_static(DataType::BF16, [self.rows, heads, WIDTH]);
        let pool_type = ArrayType::new_static(DataType::BF16, [self.groups, pages, self.page_size, WIDTH]);
        let table_type = ArrayType::new_static(DataType::U32, [self.rows, self.splits, self.slots]);
        let expected = self.reference(&queries, &keys, &values, &table, &lengths);
        Sample {
            inputs: vec![
                Array::from_elements(query_type, &queries).unwrap(),
                Array::from_elements(pool_type.clone(), &keys).unwrap(),
                Array::from_elements(pool_type, &values).unwrap(),
                Array::from_elements(table_type, &table).unwrap(),
                Array::matrix(self.rows, self.splits, lengths.into_iter().map(|length| length as u32).collect())
                    .unwrap(),
            ],
            expected,
        }
    }

    /// Generates the same queries, page pool and logical sequence for a single split.
    pub(super) fn single_sample(self, pattern: Pattern) -> Sample {
        self.single().sample(pattern)
    }

    /// Computes logits in logical order using only live tokens. Unlike the streaming workers, this two-pass
    /// reference knows each split's final maximum before it accumulates any sums. It uses F64 accumulation
    /// around the F32 scores and BF16-rounded value weights, then stores the declared intermediate types.
    fn reference(
        self,
        queries: &[bf16],
        keys: &[bf16],
        values: &[bf16],
        table: &[u32],
        lengths: &[usize],
    ) -> Vec<Array> {
        let heads = GROUP_SIZE * self.groups;
        let count = self.rows * heads * self.splits;
        let mut maxima = vec![f32::MIN; count];
        let mut sums = vec![0.0f32; count];
        let mut partials = vec![0.0f32; count * WIDTH];
        let mut output = vec![bf16::ZERO; self.rows * heads * WIDTH];
        for (query_index, query) in queries.as_chunks::<WIDTH>().0.iter().enumerate() {
            let row = query_index / heads;
            let group = query_index % heads / GROUP_SIZE;
            for split in 0..self.splits {
                let range = row * self.splits + split;
                let index = query_index * self.splits + split;
                let mut logits = Vec::with_capacity(lengths[range]);
                for token in 0..lengths[range] {
                    let page = table[range * self.slots + token / self.page_size] as usize;
                    let offset = ((group * table.len() + page) * self.page_size + token % self.page_size) * WIDTH;
                    let key = &keys[offset..offset + WIDTH];
                    let dot = query.iter().zip(key).map(|(&q, &k)| f32::from(q) * f32::from(k)).sum::<f32>();
                    let score = dot * (1.0 / (WIDTH as f32).sqrt());
                    assert!(score.is_finite());
                    maxima[index] = maxima[index].max(score);
                    logits.push((score, offset));
                }
                let mut sum = 0.0;
                let mut weighted = [0.0f64; WIDTH];
                let mut prefix_maximum = f32::MIN;
                for page in logits.chunks(self.page_size) {
                    prefix_maximum = page.iter().map(|&(score, _)| score).fold(prefix_maximum, f32::max);
                    let scale = f64::from(prefix_maximum - maxima[index]).exp();
                    for &(score, offset) in page {
                        // Only the numerator rounds weights. Its scale is fixed at the moment of the
                        // page's contribution, which can differ from the final maximum.
                        sum += f64::from(score - maxima[index]).exp();
                        let weight = bf16::from_f32((score - prefix_maximum).exp());
                        let weight = f64::from(f32::from(weight)) * scale;
                        for (channel, total) in weighted.iter_mut().enumerate() {
                            *total += weight * f64::from(f32::from(values[offset + channel]));
                        }
                    }
                }
                sums[index] = sum as f32;
                for (channel, value) in weighted.into_iter().enumerate() {
                    partials[index * WIDTH + channel] = value as f32;
                }
            }
            let splits = query_index * self.splits..(query_index + 1) * self.splits;
            let maximum = maxima[splits.clone()].iter().copied().fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            let mut weighted = [0.0f64; WIDTH];
            for index in splits {
                let scale = f64::from(maxima[index] - maximum).exp();
                sum += f64::from(sums[index]) * scale;
                for (channel, total) in weighted.iter_mut().enumerate() {
                    *total += f64::from(partials[index * WIDTH + channel]) * scale;
                }
            }
            for (channel, value) in weighted.into_iter().enumerate() {
                output[query_index * WIDTH + channel] = bf16::from_f64(value / sum.max(1.0));
            }
        }
        let columns = ArrayType::new_static(DataType::F32, [self.rows, heads, self.splits]);
        let weighted = ArrayType::new_static(DataType::F32, [self.rows, heads, self.splits, WIDTH]);
        let result = ArrayType::new_static(DataType::BF16, [self.rows, heads, WIDTH]);
        vec![
            Array::from_elements(columns.clone(), &maxima).unwrap(),
            Array::from_elements(columns, &sums).unwrap(),
            Array::from_elements(weighted, &partials).unwrap(),
            Array::from_elements(result, &output).unwrap(),
        ]
    }
}

#[test]
fn test_pattern_name() {
    assert_eq!(Pattern::ALL.map(Pattern::name), ["empty", "full", "skewed", "permuted", "rescale"]);
}

#[test]
fn test_workload_new() {
    let workload = Workload::new(4, 8, 3, 2, 64);
    assert_eq!(workload.rows(), 4);
    assert_eq!(workload.groups(), 8);
    assert_eq!(workload.splits(), 3);
    assert_eq!(workload.slots(), 2);
    assert_eq!(workload.page_size(), 64);
}

#[test]
fn test_workload_single() {
    let workload = Workload::new(4, 8, 3, 2, 64);
    assert_eq!(workload.single(), Workload::new(4, 8, 1, 6, 64));
    assert_eq!(workload.single().single(), workload.single());
}

#[test]
fn test_workload_lengths() {
    let workload = Workload::new(4, 8, 4, 4, 32);
    assert_eq!(workload.lengths(Pattern::Empty), vec![0; 16]);
    assert_eq!(workload.lengths(Pattern::Full), vec![128; 16]);
    assert_eq!(workload.lengths(Pattern::Rescale), vec![128; 16]);
    assert_eq!(workload.lengths(Pattern::Skewed), [128, 128, 128, 125, 1, 0, 0, 0, 128, 128, 1, 0, 0, 0, 0, 0]);
    assert_eq!(workload.lengths(Pattern::Permuted), workload.lengths(Pattern::Skewed));
    assert_eq!(workload.single().lengths(Pattern::Skewed), [509, 1, 257, 0]);
}

#[test]
fn test_workload_sample() {
    // Check all three F32 intermediates as well as the merged result on the same staged definitions.
    let workload = Workload::new(2, 1, 3, 3, 16);
    let samples = Pattern::ALL.map(|pattern| workload.sample(pattern));
    decoder::<1>("workload", samples.into()).check();
}

#[test]
fn test_workload_sample_permuted() {
    let workload = Workload::new(4, 2, 2, 2, 16);
    let skewed = workload.sample(Pattern::Skewed);
    let permuted = workload.sample(Pattern::Permuted);
    assert_eq!(permuted.expected, skewed.expected);
    assert_ne!(permuted.inputs[3], skewed.inputs[3]);

    // Rows zero and two share their first live page. The second row has one live token and the fourth
    // row has none, so neither can obtain a finite value from padding.
    let pages = permuted.inputs[3].elements::<u32>().unwrap();
    assert_eq!(pages[0], pages[8]);
    for pool in &permuted.inputs[1..3] {
        let values = pool.elements::<bf16>().unwrap();
        let row = |index: usize| {
            let offset = pages[index * 4] as usize * 16 * WIDTH;
            &values[offset..offset + 16 * WIDTH]
        };
        assert!(row(0).iter().all(|value| value.is_finite()));
        assert!(row(1)[..WIDTH].iter().all(|value| value.is_finite()));
        assert!(row(1)[WIDTH..].iter().all(|value| value.is_nan()));
        assert!(row(3).iter().all(|value| value.is_nan()));
    }
    let maxima = permuted.expected[0].elements::<f32>().unwrap();
    assert_eq!(&maxima[3 * 8 * 2..], &[f32::MIN; 8 * 2]);
    let output = permuted.expected[3].elements::<bf16>().unwrap();
    assert_eq!(&output[3 * 8 * WIDTH..], &[bf16::ZERO; 8 * WIDTH]);
}

#[test]
fn test_workload_sample_rescale() {
    let workload = Workload::new(1, 1, 3, 3, 16);
    let sample = workload.sample(Pattern::Rescale);
    let maxima = sample.expected[0].elements::<f32>().unwrap();
    assert!(100.0 < maxima[0] && maxima[0] < maxima[1] && maxima[1] < maxima[2]);
    assert!(-100.0 > maxima[3] && maxima[3] > maxima[4] && maxima[4] > maxima[5]);

    // The third query sees unscaled scores 0, -181/8192 and -182/8192 in each triplet. The first two
    // weights round to one, the last to 255/256. The denominator must retain all three unrounded weights.
    let values = sample.inputs[2].elements::<bf16>().unwrap();
    let partials = sample.expected[2].elements::<f32>().unwrap();
    let numerator = (0..48)
        .map(|token| {
            let weight = if token % 16 % 3 == 2 { 255.0 / 256.0 } else { 1.0 };
            weight * f32::from(values[token * WIDTH])
        })
        .sum::<f32>();
    assert_eq!(partials[6 * WIDTH], numerator);
    let scale = -1.0 / (8192.0 * (WIDTH as f64).sqrt());
    let denominator = 3.0 * (6.0 + 5.0 * ((181.0 * scale).exp() + (182.0 * scale).exp()));
    assert_eq!(sample.expected[1].elements::<f32>().unwrap()[6], denominator as f32);
    assert_ne!(denominator as f32, 48.0 - 15.0 / 256.0);
}

#[test]
fn test_workload_single_sample() {
    for pattern in Pattern::ALL {
        let workload = Workload::new(4, 2, 3, 2, 16);
        let split = workload.sample(pattern);
        let single = workload.single_sample(pattern);
        // Compare the actual page bytes, including the NaN encodings of unused lanes.
        for (left, right) in single.inputs[..4].iter().zip(&split.inputs[..4]) {
            assert_eq!(left.logical_bytes(), right.logical_bytes());
        }
        let lengths = split.inputs[4].elements::<u32>().unwrap();
        let totals = lengths.as_chunks::<3>().0.iter().map(|row| row.iter().sum::<u32>()).collect::<Vec<_>>();
        assert_eq!(single.inputs[4].elements::<u32>().unwrap(), totals);
        compare_attention(pattern.name(), &single.expected[3].logical_bytes(), &split.expected[3]);
    }
}
