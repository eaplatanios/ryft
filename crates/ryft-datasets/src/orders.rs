//! Choose the order in which each epoch visits the examples of a dataset.
//!
//! An [`Order`] describes the order for a whole run and [`Order::epoch`] returns the order of one epoch. The resulting
//! [`EpochOrder`] maps positions within the epoch to example indices. It computes each index when it is requested, so
//! shuffling a large dataset stores no list of indices and resuming in the middle of an epoch replays no positions.
//!
//! The order depends only on the settings, the epoch, and the length of the dataset. Every process therefore computes
//! the same order without communicating, on every platform.
//!
//! # Choosing an Order
//!
//! Use [`Order::Shuffled`] to train on data that supports fast random access, such as examples in memory or on a local
//! disk. Use [`Order::Sequential`] to evaluate a model. [`Order::BlockShuffled`] suits files that are stored remotely
//! or compressed in blocks, where reading one example means loading the whole block that contains it. To train on
//! several datasets with fixed proportions, use [`Order::Mixed`] as [described below](self#mixtures).
//!
//! For example, suppose that a dataset has four blocks with the examples `0 1 2`, `3 4 5`, `6 7 8` and `9`. The last
//! block is shorter than the others. [`Order::BlockShuffled`] first shuffles the blocks. It then shuffles the examples
//! within each window of consecutive blocks. With the seed `42` and two blocks per window, the first epoch looks as
//! follows. Single lines separate blocks and double lines separate windows.
//!
//! ```text
//! Blocks              0 1 2 │ 3 4 5 │ 6 7 8 │ 9
//! Shuffled Blocks     6 7 8 │ 0 1 2 ║ 3 4 5 │ 9
//! Shuffled Windows    2 6 7 8 0 1   ║ 9 3 5 4
//! ```
//!
//! A reader that keeps two blocks in memory loads each block once. A larger window mixes the examples better and needs
//! more memory.
//!
//! # Mixtures
//!
//! [`Order::Mixed`] draws examples from several datasets in proportion to their weights. Join the datasets with
//! [`IndexedDataset::concatenate`] and create one [`MixtureComponent`] for each of them, in the same order.
//!
//! ```rust
//! # use std::sync::Arc;
//! # use ryft_datasets::{IndexedDataset, MixtureComponent, Order};
//! # fn main() -> Result<(), ryft_datasets::DatasetError> {
//! let letters = vec!["a", "b", "c", "d"];
//! let numbers = vec!["1", "2"];
//! let components = Arc::new([
//!     MixtureComponent::new(&letters, 1, Order::Sequential),
//!     MixtureComponent::new(&numbers, 2, Order::Shuffled { seed: 42 }),
//! ]);
//! let order = Order::Mixed { components, epoch_length: 6 };
//!
//! // Two of three examples are numbers, although there are more letters.
//! let examples = letters.concatenate(numbers)?;
//! let first = order.epoch(0, examples.len())?;
//! assert_eq!(first.iter().map(|index| examples.get(index)).collect::<Result<String, _>>()?, "21a12b");
//! let second = order.epoch(1, examples.len())?;
//! assert_eq!(second.iter().map(|index| examples.get(index)).collect::<Result<String, _>>()?, "12c12d");
//! # Ok(())
//! # }
//! ```
//!
//! Every block of consecutive positions that is as long as the sum of the weights contains exactly as many examples of
//! each dataset as its weight. The proportions therefore hold throughout an epoch. They count examples, so a dataset
//! with longer examples contributes a larger share of the tokens.
//!
//! The datasets run out at different times. Each of them then starts its next pass, for which its own order provides
//! a new permutation. An epoch of a mixture thus has no natural end and needs an explicit length. The passes continue
//! across epochs, so the examples that one epoch does not reach come first in the next one.
//!
//! Sequential and shuffled components need constant memory regardless of how many times they repeat. Block shuffling
//! stores the offsets of all blocks for every pass that the epoch visits.

use std::array;
use std::ops::Range;
use std::sync::Arc;

use crate::{DatasetError, IndexedDataset};

/// Number of rounds of a [`Permutation`]. Six rounds were enough to pass the statistical checks behind
/// [`PERMUTATION_MINIMUM_BIT_COUNT`], and the other two are a margin.
const PERMUTATION_ROUND_COUNT: usize = 8;

/// Smallest number of bits that a [`Permutation`] works on. With fewer bits, some permutations of a handful of examples
/// are far more likely than others, even after ten rounds. With this minimum, all permutations of up to seven examples
/// were equally likely over many keys.
const PERMUTATION_MINIMUM_BIT_COUNT: u32 = 6;

/// Order in which each epoch visits the examples of a dataset.
///
/// The variants with a seed shuffle the examples again in every epoch. Refer to the
/// [module documentation](self#choosing-an-order) for help with choosing between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// Visits the examples by increasing index in every epoch.
    Sequential,

    /// Shuffles all examples in each epoch.
    Shuffled {
        /// Seed that determines the order together with the epoch.
        seed: u64,
    },

    /// Shuffles the blocks of a dataset in each epoch and then the examples within each window of consecutive blocks.
    BlockShuffled {
        /// Seed that determines the order together with the epoch.
        seed: u64,

        /// Number of examples in each block. The blocks are contiguous and cover the whole dataset in order.
        block_lengths: Arc<[usize]>,

        /// Number of blocks in each window. The last window of an epoch can have fewer.
        window_block_count: usize,
    },

    /// Mixes concatenated datasets in proportion to their weights. Refer to the [module documentation](self#mixtures)
    /// for more information.
    Mixed {
        /// Datasets of the mixture in the order in which they were concatenated.
        components: Arc<[MixtureComponent]>,

        /// Number of positions in each epoch, which does not depend on the lengths of the datasets.
        epoch_length: usize,
    },
}

impl Order {
    /// Returns the order of the given `epoch` for a dataset with `len` examples.
    ///
    /// ```rust
    /// # use ryft_datasets::{DatasetError, Order};
    /// # fn main() -> Result<(), DatasetError> {
    /// let order = Order::Shuffled { seed: 42 };
    /// assert_eq!(order.epoch(0, 10)?.iter().collect::<Vec<_>>(), [8, 6, 1, 4, 2, 3, 0, 9, 5, 7]);
    /// assert_eq!(order.epoch(1, 10)?.iter().collect::<Vec<_>>(), [8, 6, 5, 9, 7, 0, 4, 3, 2, 1]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the block lengths of a [`Self::BlockShuffled`] order do not add
    /// up to `len` or if its windows have no blocks. The same applies to a [`Self::Mixed`] order if the lengths of its
    /// components do not add up to `len`, if all weights are zero, or if a component with a positive weight is empty.
    pub fn epoch(&self, epoch: u64, len: usize) -> Result<EpochOrder, DatasetError> {
        let state = match self {
            Self::Sequential => EpochOrderState::Sequential,
            Self::Shuffled { seed } => EpochOrderState::Shuffled(Permutation::new(len, derive_key(*seed, epoch))),
            Self::BlockShuffled { seed, block_lengths, window_block_count } => {
                BlockPermutation::validate(len, block_lengths, *window_block_count)?;
                let blocks = BlockPermutation::new(derive_key(*seed, epoch), block_lengths, *window_block_count);
                EpochOrderState::BlockShuffled(blocks)
            }
            Self::Mixed { components, epoch_length } => {
                let start = epoch as u128 * *epoch_length as u128;
                let positions = start..start + *epoch_length as u128;
                EpochOrderState::Mixed(Mixture::new(len, positions, components)?)
            }
        };

        Ok(EpochOrder { len: self.epoch_length(len), state })
    }

    /// Returns a number that identifies this order, including its seed. It is the same on every platform.
    /// Use it in the [`BatchPlanner::fingerprint`](crate::BatchPlanner::fingerprint) of your own planner.
    pub fn fingerprint(&self) -> u64 {
        match self {
            Self::Sequential => fingerprint([0]),
            Self::Shuffled { seed } => fingerprint([1, *seed]),
            Self::BlockShuffled { seed, block_lengths, window_block_count } => {
                let settings = [2, *seed, *window_block_count as u64];
                fingerprint(settings.into_iter().chain(block_lengths.iter().map(|length| *length as u64)))
            }
            Self::Mixed { components, epoch_length } => {
                let settings = [3, *epoch_length as u64, components.len() as u64];
                let components = components.iter().flat_map(|component| {
                    [component.len as u64, component.weight as u64, component.order.fingerprint()]
                });
                fingerprint(settings.into_iter().chain(components))
            }
        }
    }

    /// Returns the number of positions in each epoch for a dataset with `len` examples.
    fn epoch_length(&self, len: usize) -> usize {
        match self {
            Self::Sequential | Self::Shuffled { .. } | Self::BlockShuffled { .. } => len,
            Self::Mixed { epoch_length, .. } => *epoch_length,
        }
    }
}

/// Dataset in an [`Order::Mixed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixtureComponent {
    /// Number of examples in the dataset.
    len: usize,

    /// Number of examples that the dataset contributes to each block of positions.
    weight: u32,

    /// Order of the examples in each pass over the dataset.
    order: Order,
}

impl MixtureComponent {
    /// Creates a component that contributes the examples of `dataset` in proportion to `weight`. A weight of zero
    /// leaves the dataset out of the mixture.
    ///
    /// Each pass over the dataset visits its examples in the given `order`, where the number of the pass takes the
    /// place of the epoch. Use another seed for each component, so that their orders are unrelated.
    pub fn new<D: ?Sized + IndexedDataset>(dataset: &D, weight: u32, order: Order) -> Self {
        Self { len: dataset.len(), weight, order }
    }
}

/// Order of the examples in one epoch. Call [`Order::epoch`] to create it.
///
/// Each example index appears at exactly one position unless [`Order::Mixed`] repeats or leaves out examples.
#[derive(Clone, Debug)]
pub struct EpochOrder {
    /// Number of positions.
    len: usize,

    /// Mapping from positions to example indices.
    state: EpochOrderState,
}

impl EpochOrder {
    /// Returns the number of positions in this epoch.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this epoch has no positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the index of the example at `position`, or [`None`] if `position` is out of bounds.
    pub fn get(&self, position: usize) -> Option<usize> {
        if position >= self.len {
            return None;
        }

        Some(match &self.state {
            EpochOrderState::Sequential => position,
            EpochOrderState::Shuffled(permutation) => permutation.get(position),
            EpochOrderState::BlockShuffled(permutation) => permutation.get(position),
            EpochOrderState::Mixed(mixture) => mixture.get(mixture.start + position as u128),
        })
    }

    /// Returns an iterator over the example indices in the order of their positions.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = usize> {
        (0..self.len).map(|position| self.get(position).unwrap())
    }
}

/// Mapping from the positions of an [`EpochOrder`] to example indices, with one variant for each kind of [`Order`].
#[derive(Clone, Debug)]
enum EpochOrderState {
    /// Maps each position to itself.
    Sequential,

    /// Maps the positions through one permutation of the whole dataset.
    Shuffled(Permutation),

    /// Maps the positions through a permutation of the blocks and one permutation per window.
    BlockShuffled(BlockPermutation),

    /// Maps each position to a dataset and the position within one of its passes.
    Mixed(Mixture),
}

/// Permutation that shuffles blocks of examples and then the examples within each window of consecutive blocks.
#[derive(Clone, Debug)]
struct BlockPermutation {
    /// Key that the permutation of each window is derived from.
    key: u64,

    /// First position of each block in its shuffled order, followed by the total number of positions.
    offsets: Vec<usize>,

    /// Index of the first example of each block, in the shuffled order of the blocks.
    starts: Vec<usize>,

    /// Number of blocks in each window. The last window can have fewer.
    window_block_count: usize,
}

impl BlockPermutation {
    /// Shuffles the blocks with the validated lengths and window size using `key`.
    fn new(key: u64, block_lengths: &[usize], window_block_count: usize) -> Self {
        let mut start = 0;
        let mut block_starts = Vec::with_capacity(block_lengths.len());
        for length in block_lengths {
            block_starts.push(start);
            start += length;
        }

        // Zero derives the permutation of the blocks. The windows count from one.
        let blocks = Permutation::new(block_lengths.len(), derive_key(key, 0));
        let mut offset = 0;
        let mut offsets = Vec::with_capacity(block_lengths.len() + 1);
        let mut starts = Vec::with_capacity(block_lengths.len());
        offsets.push(offset);
        for block in (0..block_lengths.len()).map(|slot| blocks.get(slot)) {
            offset += block_lengths[block];
            offsets.push(offset);
            starts.push(block_starts[block]);
        }

        Self { key, offsets, starts, window_block_count }
    }

    /// Returns an error if the lengths do not add up to `len` or if `window_block_count` is zero.
    fn validate(len: usize, block_lengths: &[usize], window_block_count: usize) -> Result<(), DatasetError> {
        // The sum of the lengths can exceed a `usize` only if they are invalid.
        let total = block_lengths.iter().map(|length| *length as u128).sum::<u128>();
        if total != len as u128 {
            return Err(DatasetError::InvalidArgument {
                message: format!("the block lengths add up to {total} for a dataset of length {len}"),
            });
        }

        if window_block_count == 0 {
            return Err(DatasetError::InvalidArgument {
                message: "a shuffling window must have at least one block".to_string(),
            });
        }

        Ok(())
    }

    /// Returns the index of the example at `position`, which must be less than the length of the dataset.
    fn get(&self, position: usize) -> usize {
        let window = self.slot(position) / self.window_block_count;
        let first_slot = window * self.window_block_count;
        let last_slot = first_slot.saturating_add(self.window_block_count).min(self.starts.len());

        // Shuffle the positions of the window and then find the block that holds the resulting position.
        let window_start = self.offsets[first_slot];
        let window_len = self.offsets[last_slot] - window_start;
        let permutation = Permutation::new(window_len, derive_key(self.key, window as u64 + 1));
        let position = window_start + permutation.get(position - window_start);
        let slot = self.slot(position);
        self.starts[slot] + (position - self.offsets[slot])
    }

    /// Returns the place of the block that contains `position` in the shuffled order of the blocks.
    fn slot(&self, position: usize) -> usize {
        // An empty block shares its offset with the block after it, so the last match is the block with the position.
        self.offsets.partition_point(|offset| *offset <= position) - 1
    }
}

/// Order of the examples in one epoch of a mixture.
///
/// The positions of all epochs form one sequence. The first dataset takes an evenly spaced share of it. The next one
/// takes its share of the positions that remain, and so on. Counting the examples that a dataset contributed before a
/// position therefore only needs a division for each dataset.
#[derive(Clone, Debug)]
struct Mixture {
    /// First position in the sequence of all epochs.
    start: u128,

    /// Sum of the weights of all datasets.
    total_weight: u64,

    /// Passes over each dataset.
    components: Vec<MixturePasses>,
}

impl Mixture {
    /// Prepares `positions` in the sequence of all epochs. Returns an error if the `components` do not describe a
    /// dataset with `len` examples or if they cannot provide any.
    fn new(len: usize, mut positions: Range<u128>, components: &[MixtureComponent]) -> Result<Self, DatasetError> {
        let total = components.iter().map(|component| component.len as u128).sum::<u128>();
        if total != len as u128 {
            return Err(DatasetError::InvalidArgument {
                message: format!("the lengths in the mixture add up to {total} for a dataset of length {len}"),
            });
        }

        let total_weight = components.iter().map(|component| component.weight as u64).sum();
        if total_weight == 0 {
            return Err(DatasetError::InvalidArgument {
                message: "a mixture must have at least one positive weight".to_string(),
            });
        }

        let start = positions.start;
        let mut remaining_weight = total_weight;
        let mut offset = 0;
        let mut passes = Vec::with_capacity(components.len());
        for (index, MixtureComponent { len, weight, order }) in components.iter().enumerate() {
            if *weight == 0 {
                offset += len;
                continue;
            }

            if order.epoch_length(*len) == 0 {
                return Err(DatasetError::InvalidArgument {
                    message: format!("the dataset {index} in the mixture has a positive weight but no examples"),
                });
            }

            let first = component_count(positions.start, *weight, remaining_weight);
            let end = component_count(positions.end, *weight, remaining_weight);

            // A short component may repeat millions of times. Only block shuffling needs a table per pass. A nested
            // mixture continues across its own epoch boundaries, so prepare its entire range in one call.
            let order = match order {
                Order::Sequential => PassOrder::Sequential,
                Order::Shuffled { seed } => PassOrder::Shuffled { seed: *seed },
                Order::BlockShuffled { seed, block_lengths, window_block_count } => {
                    BlockPermutation::validate(*len, block_lengths, *window_block_count)?;
                    let first_pass = first / *len as u128;
                    let passes = first_pass..end.div_ceil(*len as u128);
                    let permutations = passes
                        .map(|pass| {
                            BlockPermutation::new(derive_key(*seed, pass as u64), block_lengths, *window_block_count)
                        })
                        .collect();
                    PassOrder::BlockShuffled { first_pass, permutations }
                }
                Order::Mixed { components, .. } => PassOrder::Mixed(Self::new(*len, first..end, components)?),
            };

            passes.push(MixturePasses { offset, weight: *weight, len: *len, order });
            positions = positions.start - first..positions.end - end;
            remaining_weight -= *weight as u64;
            offset += len;
        }

        Ok(Self { start, total_weight, components: passes })
    }

    /// Returns the index of the example at `position` in the sequence of all epochs, within the prepared range.
    fn get(&self, mut position: u128) -> usize {
        let mut remaining_weight = self.total_weight;
        for component in &self.components {
            let count = component_count(position, component.weight, remaining_weight);
            if component_count(position + 1, component.weight, remaining_weight) > count {
                return component.offset + component.get(count);
            }

            position -= count;
            remaining_weight -= component.weight as u64;
        }

        // The last component receives all remaining positions.
        unreachable!()
    }
}

/// Passes over one dataset of a [`Mixture`] in one epoch.
#[derive(Clone, Debug)]
struct MixturePasses {
    /// Index of the first example of the dataset in the concatenated one.
    offset: usize,

    /// Weight of the dataset.
    weight: u32,

    /// Number of examples in the dataset.
    len: usize,

    /// Order of the examples in all passes that this epoch reaches.
    order: PassOrder,
}

impl MixturePasses {
    /// Returns the index within this dataset at `position` in its sequence of passes.
    fn get(&self, position: u128) -> usize {
        let len = self.len as u128;
        match &self.order {
            PassOrder::Sequential => (position % len) as usize,
            PassOrder::Shuffled { seed } => {
                let key = derive_key(*seed, (position / len) as u64);
                Permutation::new(self.len, key).get((position % len) as usize)
            }
            PassOrder::BlockShuffled { first_pass, permutations } => {
                let pass = &permutations[(position / len - first_pass) as usize];
                pass.get((position % len) as usize)
            }
            PassOrder::Mixed(mixture) => mixture.get(position),
        }
    }
}

/// Mapping from positions across passes of one mixture component to indices within its dataset.
#[derive(Clone, Debug)]
enum PassOrder {
    /// Restarts at index zero in each pass.
    Sequential,

    /// Derives the permutation of each pass from its number and this seed.
    Shuffled { seed: u64 },

    /// Stores the block offsets for each pass, starting with the first one in the prepared range.
    BlockShuffled { first_pass: u128, permutations: Vec<BlockPermutation> },

    /// Continues through a nested mixture without restarting its components between passes.
    Mixed(Mixture),
}

/// Pseudorandom permutation of the integers below `len` that a key determines.
///
/// This is a Feistel network over the smallest sufficient number of bits, or [`PERMUTATION_MINIMUM_BIT_COUNT`] if that
/// is larger. The network can return integers that are not below `len`. [`Self::get`] then applies it again until the
/// result is in range. This takes fewer than two attempts on average unless the minimum applies. Saved training states
/// rely on the results, so changing them breaks resuming.
#[derive(Clone, Debug)]
pub(crate) struct Permutation {
    /// Number of integers to permute.
    len: u64,

    /// Number of low bits that form the right half of an integer.
    right_bit_count: u32,

    /// Bits of the left half after shifting it to the right.
    left_mask: u64,

    /// Bits of the right half.
    right_mask: u64,

    /// Independent key for each round.
    round_keys: [u64; PERMUTATION_ROUND_COUNT],
}

impl Permutation {
    /// Creates the permutation of the integers below `len` for `key`.
    pub(crate) fn new(len: usize, key: u64) -> Self {
        let len = len as u64;
        let bit_count = (u64::BITS - len.saturating_sub(1).leading_zeros()).max(PERMUTATION_MINIMUM_BIT_COUNT);

        // The halves differ by one bit if the number of bits is odd. Rounding up to an even number instead would double
        // the range and with it the expected number of attempts.
        let left_bit_count = bit_count / 2;
        let right_bit_count = bit_count - left_bit_count;
        Self {
            len,
            right_bit_count,
            left_mask: (1 << left_bit_count) - 1,
            right_mask: (1 << right_bit_count) - 1,
            round_keys: array::from_fn(|round| derive_key(key, round as u64)),
        }
    }

    /// Returns the integer that `position` maps to. `position` must be less than the length.
    pub(crate) fn get(&self, position: usize) -> usize {
        debug_assert!((position as u64) < self.len);

        // The network permutes its whole range, so following it from a position in range leads back into the range.
        let mut value = position as u64;
        loop {
            let mut left = value >> self.right_bit_count;
            let mut right = value & self.right_mask;
            for [left_key, right_key] in self.round_keys.as_chunks().0 {
                left ^= mix(right ^ left_key) & self.left_mask;
                right ^= mix(left ^ right_key) & self.right_mask;
            }

            value = left << self.right_bit_count | right;
            if value < self.len {
                return value as usize;
            }
        }
    }
}

/// Returns how many of the first `position_count` positions belong to a dataset with the given `weight`.
/// The datasets that share these positions have the given `total_weight`.
fn component_count(position_count: u128, weight: u32, total_weight: u64) -> u128 {
    // Count the complete blocks of positions separately, because the product could overflow otherwise.
    let (weight, total_weight) = (weight as u128, total_weight as u128);
    position_count / total_weight * weight + position_count % total_weight * weight / total_weight
}

/// Combines `values` into one number that depends on all of them and on their order. Saved training states rely on the
/// results, so changing them breaks resuming.
pub(crate) fn fingerprint<V: IntoIterator<Item = u64>>(values: V) -> u64 {
    values.into_iter().fold(0, derive_key)
}

/// Derives a key from `key` for the purpose or step that `index` identifies. The results for different indices are
/// unrelated to each other.
pub(crate) fn derive_key(key: u64, index: u64) -> u64 {
    mix(mix(key) ^ index)
}

/// Mixes the bits of `value` with one step of the [SplitMix64](https://prng.di.unimi.it/splitmix64.c) generator.
fn mix(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e3779b97f4a7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use std::mem;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_order_epoch() {
        let order = Order::Shuffled { seed: 42 };
        let indices = order.epoch(3, 100).unwrap().iter().collect::<Vec<_>>();
        assert_eq!(order.epoch(3, 100).unwrap().iter().collect::<Vec<_>>(), indices);

        // Another epoch or seed gives another order, and swapping the two does as well.
        assert_ne!(order.epoch(4, 100).unwrap().iter().collect::<Vec<_>>(), indices);
        assert_ne!(Order::Shuffled { seed: 43 }.epoch(3, 100).unwrap().iter().collect::<Vec<_>>(), indices);
        assert_ne!(Order::Shuffled { seed: 3 }.epoch(42, 100).unwrap().iter().collect::<Vec<_>>(), indices);
    }

    #[test]
    fn test_order_epoch_invalid_blocks() {
        let order = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([3, 3]), window_block_count: 1 };
        assert!(matches!(
            order.epoch(0, 7),
            Err(DatasetError::InvalidArgument { message })
                if message == "the block lengths add up to 6 for a dataset of length 7",
        ));

        let order = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([usize::MAX, 1]), window_block_count: 1 };
        assert!(matches!(
            order.epoch(0, 0),
            Err(DatasetError::InvalidArgument { message })
                if message == format!("the block lengths add up to {} for a dataset of length 0", 1u128 << usize::BITS),
        ));

        let order = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([3, 3]), window_block_count: 0 };
        assert!(matches!(
            order.epoch(0, 6),
            Err(DatasetError::InvalidArgument { message })
                if message == "a shuffling window must have at least one block",
        ));
    }

    #[test]
    fn test_order_epoch_invalid_mixture() {
        let examples = [(); 3];
        let epoch = |components: &[(usize, u32)], epoch_length| {
            let components = components
                .iter()
                .map(|&(len, weight)| MixtureComponent::new(&examples[..len], weight, Order::Sequential))
                .collect();
            Order::Mixed { components, epoch_length }.epoch(0, 3).map(|order| order.len())
        };

        assert_eq!(epoch(&[(1, 1), (2, 1)], 0), Ok(0));
        assert!(matches!(
            epoch(&[(1, 1), (3, 1)], 4),
            Err(DatasetError::InvalidArgument { message })
                if message == "the lengths in the mixture add up to 4 for a dataset of length 3",
        ));
        assert!(matches!(
            epoch(&[(1, 0), (2, 0)], 4),
            Err(DatasetError::InvalidArgument { message })
                if message == "a mixture must have at least one positive weight",
        ));
        assert!(matches!(
            epoch(&[(3, 1), (0, 1)], 4),
            Err(DatasetError::InvalidArgument { message })
                if message == "the dataset 1 in the mixture has a positive weight but no examples",
        ));

        // A component must have valid blocks even when the first epoch ends before its first example.
        let blocks = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([2]), window_block_count: 1 };
        let components = Arc::new([
            MixtureComponent::new(&examples[..1], 1, blocks),
            MixtureComponent::new(&examples[1..], 1, Order::Sequential),
        ]);
        let order = Order::Mixed { components, epoch_length: 1 };
        assert!(matches!(
            order.epoch(0, 3),
            Err(DatasetError::InvalidArgument { message })
                if message == "the block lengths add up to 2 for a dataset of length 1",
        ));
    }

    #[test]
    fn test_order_fingerprint() {
        let block_shuffled = |seed, block_lengths: &[usize], window_block_count| {
            Order::BlockShuffled { seed, block_lengths: block_lengths.into(), window_block_count }.fingerprint()
        };
        let mixed = |components: &[(usize, u32, u64)], epoch_length| {
            let components = components
                .iter()
                .map(|&(len, weight, seed)| MixtureComponent::new(&vec![(); len], weight, Order::Shuffled { seed }))
                .collect();
            Order::Mixed { components, epoch_length }.fingerprint()
        };

        // Compare the exact results, because a changed fingerprint breaks saved states.
        assert_eq!(Order::Sequential.fingerprint(), 0xa706dd2f4d197e6f);
        assert_eq!(Order::Shuffled { seed: 42 }.fingerprint(), 0x2718a7aabc33db07);
        assert_eq!(block_shuffled(42, &[3, 1], 2), 0x090352ddaac117ff);
        assert_eq!(mixed(&[(1, 2, 42), (3, 1, 43)], 5), 0xf6d121ee84b79228);

        // Every setting changes the fingerprint.
        assert_ne!(Order::Shuffled { seed: 43 }.fingerprint(), Order::Shuffled { seed: 42 }.fingerprint());
        assert_ne!(block_shuffled(43, &[3, 1], 2), block_shuffled(42, &[3, 1], 2));
        assert_ne!(block_shuffled(42, &[1, 3], 2), block_shuffled(42, &[3, 1], 2));
        assert_ne!(block_shuffled(42, &[3, 1], 1), block_shuffled(42, &[3, 1], 2));
        for (components, epoch_length) in [
            ([(2, 2, 42), (3, 1, 43)], 5),
            ([(1, 1, 42), (3, 1, 43)], 5),
            ([(1, 2, 42), (3, 1, 42)], 5),
            ([(1, 2, 42), (3, 1, 43)], 6),
        ] {
            assert_ne!(mixed(&components, epoch_length), mixed(&[(1, 2, 42), (3, 1, 43)], 5));
        }
    }

    #[test]
    fn test_epoch_order_is_empty() {
        for order in [
            Order::Sequential,
            Order::Shuffled { seed: 42 },
            Order::BlockShuffled { seed: 42, block_lengths: Arc::new([]), window_block_count: 1 },
        ] {
            let epoch = order.epoch(0, 0).unwrap();
            assert!(epoch.is_empty());
            assert_eq!(epoch.get(0), None);
            assert_eq!(epoch.iter().next(), None);
        }
    }

    #[test]
    fn test_epoch_order_get() {
        for epoch in 0..2 {
            let order = Order::Sequential.epoch(epoch, 3).unwrap();
            assert_eq!(order.len(), 3);
            assert!(!order.is_empty());
            assert_eq!(
                (0..5).map(|position| order.get(position)).collect::<Vec<_>>(),
                [Some(0), Some(1), Some(2), None, None],
            );
        }
    }

    #[test]
    fn test_epoch_order_get_shuffled() {
        // Compare the exact results, because a changed permutation breaks saved states.
        let order = Order::Shuffled { seed: 42 }.epoch(0, 10).unwrap();
        assert_eq!(order.iter().collect::<Vec<_>>(), [8, 6, 1, 4, 2, 3, 0, 9, 5, 7]);
        assert_eq!(order.get(9), Some(7));
        assert_eq!(order.get(10), None);

        // Positions are uncorrelated with the indices and with the order of the next epoch. For independent orders, the
        // correlation has a standard deviation of 0.01 at this length.
        let len = 10_000;
        let first = Order::Shuffled { seed: 42 }.epoch(0, len).unwrap().iter().collect::<Vec<_>>();
        let second = Order::Shuffled { seed: 42 }.epoch(1, len).unwrap().iter().collect::<Vec<_>>();
        let positions = (0..len).collect::<Vec<_>>();
        for (left, right) in [(&positions, &first), (&positions, &second), (&first, &second)] {
            let mean = (len - 1) as f64 / 2.0;
            let covariance = left.iter().zip(right).map(|(x, y)| (*x as f64 - mean) * (*y as f64 - mean)).sum::<f64>();
            let variance = left.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>();
            assert!((covariance / variance).abs() < 0.04);
        }
    }

    #[test]
    fn test_epoch_order_get_block_shuffled() {
        // Include an empty block and a short last block.
        let block_lengths = Arc::<[usize]>::from([40, 0, 70, 50, 60, 9]);
        let len = block_lengths.iter().sum::<usize>();
        let block = |index: usize| {
            let mut end = 0;
            block_lengths.iter().position(|length| {
                end += length;
                index < end
            })
        };

        let mut last_blocks = Vec::new();
        for epoch in 0..20 {
            let order = Order::BlockShuffled { seed: 7, block_lengths: block_lengths.clone(), window_block_count: 2 };
            let indices = order.epoch(epoch, len).unwrap().iter().collect::<Vec<_>>();
            let mut sorted = indices.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..len).collect::<Vec<_>>());

            // At every position, at most two blocks have started without being complete.
            for position in 0..=len {
                let (before, after) = indices.split_at(position);
                let open_block_count = (0..block_lengths.len())
                    .filter(|number| before.iter().any(|index| block(*index) == Some(*number)))
                    .filter(|number| after.iter().any(|index| block(*index) == Some(*number)))
                    .count();
                assert!(open_block_count <= 2);
            }

            last_blocks.push(block(indices[len - 1]));
        }

        // The last block of the dataset does not stay at the end of the epoch.
        last_blocks.sort_unstable();
        last_blocks.dedup();
        assert!(last_blocks.len() > 1);

        // Compare the exact results, because a changed permutation breaks saved states. The module documentation shows
        // this example.
        let order = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([3, 3, 3, 1]), window_block_count: 2 };
        assert_eq!(order.epoch(0, 10).unwrap().iter().collect::<Vec<_>>(), [2, 6, 7, 8, 0, 1, 9, 3, 5, 4]);

        // A window can cover more blocks than there are.
        let order = Order::BlockShuffled { seed: 42, block_lengths: Arc::new([2, 2]), window_block_count: usize::MAX };
        let mut indices = order.epoch(0, 4).unwrap().iter().collect::<Vec<_>>();
        indices.sort_unstable();
        assert_eq!(indices, [0, 1, 2, 3]);
    }

    #[test]
    fn test_epoch_order_get_mixed() {
        let (small, large, unused) = (vec![(); 3], vec![(); 10], vec![(); 5]);
        let small_order = Order::Shuffled { seed: 1 };
        let large_order = Order::BlockShuffled { seed: 2, block_lengths: Arc::new([4, 4, 2]), window_block_count: 2 };
        let components = Arc::new([
            MixtureComponent::new(&small, 3, small_order.clone()),
            MixtureComponent::new(&unused, 0, Order::Sequential),
            MixtureComponent::new(&large, 4, large_order.clone()),
            MixtureComponent::new(&unused[..0], 0, Order::Sequential),
        ]);
        let order = Order::Mixed { components: components.clone(), epoch_length: 16 };
        let epochs = (0..20).map(|epoch| order.epoch(epoch, 18).unwrap()).collect::<Vec<_>>();
        assert!(epochs.iter().all(|epoch| epoch.len() == 16 && epoch.get(16).is_none()));

        // The proportions are exact in each block of seven positions, even if two epochs share the block.
        let indices = epochs.iter().flat_map(EpochOrder::iter).collect::<Vec<_>>();
        for block in indices.as_chunks::<7>().0 {
            assert_eq!(block.iter().filter(|index| **index < 3).count(), 3);
            assert_eq!(block.iter().filter(|index| **index >= 8).count(), 4);
        }

        // Each dataset goes through its own passes without regard to the epochs.
        let passes =
            |order: Order, len| (0..).flat_map(move |pass| order.epoch(pass, len).unwrap().iter().collect::<Vec<_>>());
        let small_indices = indices.iter().copied().filter(|index| *index < 3).collect::<Vec<_>>();
        assert_eq!(small_indices, passes(small_order, 3).take(small_indices.len()).collect::<Vec<_>>());
        let large_indices = indices.iter().filter(|index| **index >= 8).map(|index| index - 8).collect::<Vec<_>>();
        assert_eq!(large_indices, passes(large_order, 10).take(large_indices.len()).collect::<Vec<_>>());

        // The epoch length only determines where the sequence is split.
        let whole = Order::Mixed { components: components.clone(), epoch_length: indices.len() };
        assert_eq!(whole.epoch(0, 18).unwrap().iter().collect::<Vec<_>>(), indices);

        // A late epoch neither overflows nor needs the earlier ones.
        let order = Order::Mixed { components, epoch_length: 7 };
        let mut indices = order.epoch(u64::MAX, 18).unwrap().iter().collect::<Vec<_>>();
        indices.sort_unstable();
        assert_eq!(indices[..3], [0, 1, 2]);
        assert!(indices[3..].iter().all(|index| (8..18).contains(index)));
    }

    #[test]
    fn test_epoch_order_get_mixed_nested() {
        let datasets = [vec![(); 2], vec![(); 3], vec![(); 1]];
        let component = |index: usize, weight| MixtureComponent::new(&datasets[index], weight, Order::Sequential);
        let inner = Order::Mixed { components: Arc::new([component(0, 1), component(1, 1)]), epoch_length: 4 };
        let inner = MixtureComponent::new(&vec![(); 5], 2, inner);
        let order = Order::Mixed { components: Arc::new([inner, component(2, 1)]), epoch_length: 12 };
        let indices = order.epoch(0, 6).unwrap().iter().filter(|index| *index < 5).collect::<Vec<_>>();

        // The second epoch of the inner mixture continues with the example `4`.
        assert_eq!(indices, [2, 0, 3, 1, 4, 0, 2, 1]);

        // Positions in the inner mixture can exceed a `u64`. The first position here is a multiple of three.
        let inner = Order::Mixed { components: Arc::new([component(1, 1)]), epoch_length: 1 };
        let components = Arc::new([MixtureComponent::new(&datasets[1], 1, inner)]);
        let order = Order::Mixed { components, epoch_length: 2 };
        assert_eq!(order.epoch(u64::MAX, 3).unwrap().iter().collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn test_epoch_order_iter() {
        // A short dataset can repeat more often than there is space to store each pass.
        let components = Arc::new([MixtureComponent::new(&vec![(); 2], 1, Order::Shuffled { seed: 42 })]);
        let order = Order::Mixed { components, epoch_length: usize::MAX };
        let epoch = order.epoch(0, 2).unwrap();
        let mut indices = epoch.iter();
        assert_eq!(indices.len(), usize::MAX);
        assert_eq!(indices.next(), Some(1));
        assert_eq!(indices.len(), usize::MAX - 1);
        assert_eq!(indices.next(), Some(0));
    }

    #[test]
    fn test_permutation_get() {
        // Every integer in range must appear exactly once, in particular for lengths around powers of two.
        let lengths = (1..=3_000).chain((12..=16).flat_map(|bit_count| (1 << bit_count) - 1..=(1 << bit_count) + 1));
        for len in lengths {
            let permutation = Permutation::new(len, 42);
            let mut seen = vec![false; len];
            for position in 0..len {
                assert!(!mem::replace(&mut seen[permutation.get(position)], true));
            }
        }

        // Compare exact results for a length that needs more than 32 bits.
        let permutation = Permutation::new(1_000_000_000_000, 42);
        assert_eq!(
            [0, 1, 999_999_999_999].map(|position| permutation.get(position)),
            [748_537_546_952, 328_539_724_163, 530_483_434_287],
        );
    }

    #[test]
    fn test_permutation_get_uniform() {
        // Over many keys, each pair of positions maps to each of the 30 pairs of different indices about equally often.
        let mut counts = [[0u32; 6]; 6];
        for key in 0..30_000 {
            let permutation = Permutation::new(6, key);
            counts[permutation.get(0)][permutation.get(1)] += 1;
        }

        // The expected count is 1,000 with a standard deviation of about 31.
        for (first, counts) in counts.iter().enumerate() {
            for (second, count) in counts.iter().enumerate() {
                assert!(if first == second { *count == 0 } else { (850..=1_150).contains(count) });
            }
        }
    }
}
