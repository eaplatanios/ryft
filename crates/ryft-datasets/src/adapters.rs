//! Datasets that transform, shuffle, select, split up, or combine the examples of other datasets.
//!
//! Create them with [`Dataset::map`], [`Dataset::shuffle`], [`IndexedDataset::select`], [`IndexedDataset::expand`],
//! and [`IndexedDataset::concatenate`]. They compute each example when it is read, so creating one loads no examples.

use serde::{Deserialize, Serialize};

use crate::datasets::{Dataset, DatasetIterator, IndexedDataset, IndexedIterator, validate_index};
use crate::errors::DatasetError;
use crate::orders::{Permutation, derive_key};

/// Applies a function to each example of another dataset. Refer to [`Dataset::map`] for more information.
#[derive(Clone)]
pub struct MappedDataset<D, F> {
    /// Dataset that provides the inputs of the function.
    dataset: D,

    /// Function to apply to each example.
    function: F,
}

impl<D, F> MappedDataset<D, F> {
    /// Creates a dataset that applies `function` to the examples of `dataset`.
    pub(crate) fn new(dataset: D, function: F) -> Self {
        Self { dataset, function }
    }
}

impl<T: Send, D: Dataset, F: Fn(D::Example) -> Result<T, DatasetError> + Send + Sync> Dataset for MappedDataset<D, F> {
    type Example = T;
    type Position = D::Position;
    type Iterator<'o>
        = MappedIterator<'o, D::Iterator<'o>, F>
    where
        Self: 'o;

    fn shard_count(&self) -> usize {
        self.dataset.shard_count()
    }

    fn iterate(&self, shard: usize, position: Option<Self::Position>) -> Result<Self::Iterator<'_>, DatasetError> {
        Ok(MappedIterator { iterator: self.dataset.iterate(shard, position)?, function: &self.function })
    }
}

impl<T: Send, D: IndexedDataset, F: Fn(D::Example) -> Result<T, DatasetError> + Send + Sync> IndexedDataset
    for MappedDataset<D, F>
{
    fn len(&self) -> usize {
        self.dataset.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        self.dataset.get(index).and_then(&self.function)
    }
}

/// Iterator over one shard of a [`MappedDataset`]. Its positions are those of the iterator that provides the inputs.
pub struct MappedIterator<'o, I, F> {
    /// Iterator that provides the inputs of the function.
    iterator: I,

    /// Function to apply to each example.
    function: &'o F,
}

impl<T, I: DatasetIterator, F: Fn(<I as DatasetIterator>::Example) -> Result<T, DatasetError>> Iterator
    for MappedIterator<'_, I, F>
{
    type Item = Result<T, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.iterator.next()?.and_then(self.function))
    }
}

impl<T, I: DatasetIterator, F: Fn(<I as DatasetIterator>::Example) -> Result<T, DatasetError>> DatasetIterator
    for MappedIterator<'_, I, F>
{
    type Example = T;
    type Position = I::Position;

    fn position(&self) -> Self::Position {
        self.iterator.position()
    }
}

/// Shuffles the examples of another dataset within windows. Refer to [`Dataset::shuffle`] for more information.
#[derive(Clone, Debug)]
pub struct ShuffledDataset<D> {
    /// Dataset that the examples come from.
    dataset: D,

    /// Number of examples in each window, except for the last one of a shard.
    window_size: usize,

    /// Seed for the order of the examples.
    seed: u64,
}

impl<D: Dataset> ShuffledDataset<D> {
    /// Creates a dataset that shuffles windows of `dataset`. Returns an error if `window_size` is zero.
    pub(crate) fn new(dataset: D, window_size: usize, seed: u64) -> Result<Self, DatasetError> {
        validate_window_size(window_size)?;
        Ok(Self { dataset, window_size, seed })
    }

    /// Implements [`Dataset::iterate`] for a borrowed `dataset`. The iterator can outlive the settings, so a caller can
    /// change the seed each time that it reads the shard.
    pub(crate) fn iterate_shard(
        dataset: &D,
        shard: usize,
        position: Option<ShuffledPosition<D::Position>>,
        window_size: usize,
        seed: u64,
    ) -> Result<ShuffledIterator<D::Iterator<'_>>, DatasetError> {
        let (start, window, offset) =
            position.map_or((None, 0, 0), |position| (Some(position.start), position.window, position.offset));
        let iterator = dataset.iterate(shard, start)?;
        let mut iterator = ShuffledIterator {
            start: iterator.position(),
            iterator,
            window_size,
            key: derive_key(seed, shard as u64),
            window,
            offset: 0,
            examples: Vec::new(),
        };

        if offset > 0 {
            iterator.load_window();
            let len = iterator.examples.len();
            if offset >= len {
                return Err(DatasetError::InvalidArgument {
                    message: format!("offset {offset} is out of bounds for a window with {len} examples"),
                });
            }
            iterator.offset = offset;
            iterator.examples.truncate(len - offset);
        }

        Ok(iterator)
    }
}

impl<D: Dataset> Dataset for ShuffledDataset<D> {
    type Example = D::Example;
    type Position = ShuffledPosition<D::Position>;
    type Iterator<'o>
        = ShuffledIterator<D::Iterator<'o>>
    where
        Self: 'o;

    fn shard_count(&self) -> usize {
        self.dataset.shard_count()
    }

    fn iterate(&self, shard: usize, position: Option<Self::Position>) -> Result<Self::Iterator<'_>, DatasetError> {
        Self::iterate_shard(&self.dataset, shard, position, self.window_size, self.seed)
    }
}

/// Iterator over one shard of a [`ShuffledDataset`]. It holds the examples of one window in memory.
///
/// An example that fails to load counts as part of its window, and the error takes its place in the shuffled order.
pub struct ShuffledIterator<I: DatasetIterator> {
    /// Iterator that provides the examples.
    iterator: I,

    /// Number of examples in each window, except for the last one.
    window_size: usize,

    /// Key that determines the order of the examples in all windows of the shard.
    key: u64,

    /// Position of `iterator` before the first example of the current window.
    start: I::Position,

    /// Number of windows before the current one.
    window: u64,

    /// Number of examples of the current window that have been returned.
    offset: usize,

    /// Remaining examples of the current window in reverse order. Empty if the window has not been loaded yet.
    examples: Vec<Result<<I as DatasetIterator>::Example, DatasetError>>,
}

impl<I: DatasetIterator> ShuffledIterator<I> {
    /// Loads all examples of the current window. There are none at the end of the shard.
    fn load_window(&mut self) {
        let mut examples = self.iterator.by_ref().take(self.window_size).map(Some).collect::<Vec<_>>();

        // A `StreamLoader` uses the key for the index zero to shuffle the shards.
        let permutation = Permutation::new(examples.len(), derive_key(self.key, self.window + 1));
        let indices = (0..examples.len()).rev().map(|offset| permutation.get(offset));
        self.examples = indices.map(|index| examples[index].take().unwrap()).collect();
    }
}

impl<I: DatasetIterator> Iterator for ShuffledIterator<I> {
    type Item = Result<<I as DatasetIterator>::Example, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.examples.is_empty() {
            self.load_window();
        }

        let example = self.examples.pop()?;
        self.offset += 1;

        if self.examples.is_empty() {
            // Continuing from the start of the next window does not read this one again.
            self.start = self.iterator.position();
            self.window += 1;
            self.offset = 0;
        }

        Some(example)
    }
}

impl<I: DatasetIterator> DatasetIterator for ShuffledIterator<I> {
    type Example = <I as DatasetIterator>::Example;
    type Position = ShuffledPosition<I::Position>;

    fn position(&self) -> Self::Position {
        ShuffledPosition { start: self.start.clone(), window: self.window, offset: self.offset }
    }
}

/// Position of a [`ShuffledIterator`], where `P` is the type of the positions in the original dataset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShuffledPosition<P> {
    /// Position of the first example of the window in the original dataset.
    start: P,

    /// Number of windows before this one.
    window: u64,

    /// Number of examples of the window that have been returned.
    offset: usize,
}

/// Examples of another dataset at chosen indices. Refer to [`IndexedDataset::select`] for more information.
#[derive(Clone, Debug)]
pub struct SelectedDataset<D> {
    /// Dataset that the examples come from.
    dataset: D,

    /// Index into `dataset` for each example. All of them are in bounds.
    indices: Vec<usize>,
}

impl<D: IndexedDataset> SelectedDataset<D> {
    /// Creates a dataset with the examples of `dataset` at `indices`. Returns an error if an index is out of bounds.
    pub(crate) fn new<I: IntoIterator<Item = usize>>(dataset: D, indices: I) -> Result<Self, DatasetError> {
        let len = dataset.len();
        let indices = indices.into_iter().map(|index| validate_index(index, len)).collect::<Result<_, _>>()?;
        Ok(Self { dataset, indices })
    }
}

impl<D: IndexedDataset> Dataset for SelectedDataset<D> {
    type Example = D::Example;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, Self>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        IndexedIterator::new(self, shard, position)
    }
}

impl<D: IndexedDataset> IndexedDataset for SelectedDataset<D> {
    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<Self::Example, DatasetError> {
        self.dataset.get(self.indices[validate_index(index, self.len())?])
    }
}

/// Several examples for each example of another dataset. Refer to [`IndexedDataset::expand`] for more information.
#[derive(Clone)]
pub struct ExpandedDataset<D, F> {
    /// Dataset that provides the inputs of the function.
    dataset: D,

    /// Index of the first output of each input, followed by the total number of outputs.
    offsets: Vec<usize>,

    /// Function that computes one output from an input and the index of the output among those of the same input.
    function: F,
}

impl<D: IndexedDataset, F> ExpandedDataset<D, F> {
    /// Creates a dataset that computes `counts[i]` outputs from the example of `dataset` at each index `i`.
    /// Returns an error if the number of counts differs from the number of examples or if their sum overflows.
    pub(crate) fn new<I: IntoIterator<Item = usize>>(dataset: D, counts: I, function: F) -> Result<Self, DatasetError> {
        let len = dataset.len();
        let mut offsets = Vec::with_capacity(len + 1);
        let mut output_count = 0usize;
        offsets.push(output_count);
        for count in counts {
            output_count = output_count.checked_add(count).ok_or_else(|| DatasetError::InvalidArgument {
                message: "the total number of outputs is too large".to_string(),
            })?;
            offsets.push(output_count);
        }

        let count = offsets.len() - 1;
        if count != len {
            return Err(DatasetError::InvalidArgument {
                message: format!("got {count} output counts for a dataset of length {len}"),
            });
        }

        Ok(Self { dataset, offsets, function })
    }
}

impl<T: Send, D: IndexedDataset, F: Fn(D::Example, usize) -> Result<T, DatasetError> + Send + Sync> Dataset
    for ExpandedDataset<D, F>
{
    type Example = T;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, Self>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        IndexedIterator::new(self, shard, position)
    }
}

impl<T: Send, D: IndexedDataset, F: Fn(D::Example, usize) -> Result<T, DatasetError> + Send + Sync> IndexedDataset
    for ExpandedDataset<D, F>
{
    fn len(&self) -> usize {
        // The offsets always start with zero.
        *self.offsets.last().unwrap()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        validate_index(index, self.len())?;

        // Inputs without outputs share their offset with the next input. The last input whose offset does not exceed
        // `index` is the one with outputs.
        let input = self.offsets.partition_point(|offset| *offset <= index) - 1;
        (self.function)(self.dataset.get(input)?, index - self.offsets[input])
    }
}

/// Examples of one dataset followed by those of another. Refer to [`IndexedDataset::concatenate`] for more information.
#[derive(Clone, Debug)]
pub struct ConcatenatedDataset<First, Second> {
    /// Dataset that the first examples come from.
    first: First,

    /// Dataset that the remaining examples come from.
    second: Second,
}

impl<First, Second> ConcatenatedDataset<First, Second> {
    /// Creates a dataset with the examples of `first` followed by those of `second`.
    pub(crate) fn new(first: First, second: Second) -> Self {
        Self { first, second }
    }
}

impl<First: IndexedDataset, Second: IndexedDataset<Example = First::Example>> Dataset
    for ConcatenatedDataset<First, Second>
{
    type Example = First::Example;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, Self>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        IndexedIterator::new(self, shard, position)
    }
}

impl<First: IndexedDataset, Second: IndexedDataset<Example = First::Example>> IndexedDataset
    for ConcatenatedDataset<First, Second>
{
    fn len(&self) -> usize {
        self.first.len() + self.second.len()
    }

    fn get(&self, index: usize) -> Result<Self::Example, DatasetError> {
        validate_index(index, self.len())?;
        let first_len = self.first.len();
        if index < first_len { self.first.get(index) } else { self.second.get(index - first_len) }
    }
}

/// Returns an error if windows with `window_size` examples would be empty.
pub(crate) fn validate_window_size(window_size: usize) -> Result<(), DatasetError> {
    if window_size == 0 {
        return Err(DatasetError::InvalidArgument {
            message: "a shuffling window must have at least one example".to_string(),
        });
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::RangeFrom;

    use pretty_assertions::assert_eq;

    use super::*;

    /// One infinite shard per residue modulo the number of shards.
    pub(crate) struct Integers(pub(crate) usize);

    impl Dataset for Integers {
        type Example = usize;
        type Position = usize;
        type Iterator<'o> = IntegersIterator;

        fn shard_count(&self) -> usize {
            self.0
        }

        fn iterate(&self, shard: usize, position: Option<usize>) -> Result<IntegersIterator, DatasetError> {
            Ok(IntegersIterator { integers: position.unwrap_or(shard).., step: self.0 })
        }
    }

    /// Iterator whose positions are the integers themselves.
    pub(crate) struct IntegersIterator {
        /// Remaining integers, including those of other shards.
        integers: RangeFrom<usize>,

        /// Distance between two integers of the shard.
        step: usize,
    }

    impl Iterator for IntegersIterator {
        type Item = Result<usize, DatasetError>;

        fn next(&mut self) -> Option<Self::Item> {
            let integer = self.integers.start;
            self.integers.start += self.step;
            Some(Ok(integer))
        }
    }

    impl DatasetIterator for IntegersIterator {
        type Example = usize;
        type Position = usize;

        fn position(&self) -> usize {
            self.integers.start
        }
    }

    #[test]
    fn test_mapped_dataset() {
        let error = DatasetError::InvalidArgument { message: "negative example".to_string() };
        let dataset = vec![1, -2, 3].map(|example| if example < 0 { Err(error.clone()) } else { Ok(example * 10) });
        assert_eq!(dataset.len(), 3);
        assert_eq!(dataset.get(0), Ok(10));
        assert_eq!(dataset.get(1), Err(error.clone()));
        assert!(matches!(
            dataset.get(3),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 3 is out of bounds for a dataset of length 3",
        ));

        let mut iterator = dataset.iterate(0, None).unwrap();
        assert_eq!(iterator.next(), Some(Ok(10)));
        assert_eq!(iterator.next(), Some(Err(error.clone())));
        assert_eq!(iterator.position(), 2);
        assert_eq!(iterator.next(), Some(Ok(30)));
        assert_eq!(iterator.next(), None);
    }

    #[test]
    fn test_mapped_dataset_infinite() {
        let dataset = Integers(2).map(|integer| Ok(integer * integer));
        assert_eq!(dataset.shard_count(), 2);

        let mut iterator = dataset.iterate(1, None).unwrap();
        assert_eq!(iterator.by_ref().take(3).collect::<Vec<_>>(), [Ok(1), Ok(9), Ok(25)]);

        let position = iterator.position();
        assert_eq!(iterator.next(), Some(Ok(49)));
        assert_eq!(dataset.iterate(1, Some(position)).unwrap().next(), Some(Ok(49)));
    }

    #[test]
    fn test_shuffled_dataset() {
        let examples = (0..10).collect::<Vec<_>>();
        let shuffle = |window_size, seed| {
            let dataset = (&examples).shuffle(window_size, seed).unwrap();
            dataset.iterate(0, None).unwrap().collect::<Result<Vec<_>, _>>().unwrap()
        };

        // Compare the exact order, because another one would change the examples of a resumed run.
        assert_eq!(shuffle(4, 42), [3, 0, 1, 2, 7, 4, 6, 5, 9, 8]);

        // Another seed results in another order. The last window is shorter than the others.
        let mut order = shuffle(4, 43);
        assert_ne!(order, shuffle(4, 42));
        order.chunks_mut(4).for_each(|window| window.sort());
        assert_eq!(order, examples);

        // A window can be longer than the dataset, and windows with one example keep the order of the dataset.
        let mut order = shuffle(usize::MAX, 42);
        assert_ne!(order, examples);
        order.sort();
        assert_eq!(order, examples);
        assert_eq!(shuffle(1, 42), examples);
        assert_eq!(Vec::<usize>::new().shuffle(4, 42).unwrap().iterate(0, None).unwrap().next(), None);

        assert_eq!(
            examples.shuffle(0, 42).err(),
            Some(DatasetError::InvalidArgument {
                message: "a shuffling window must have at least one example".to_string(),
            }),
        );
    }

    #[test]
    fn test_shuffled_dataset_infinite() {
        let dataset = Integers(2).shuffle(8, 42).unwrap();
        assert_eq!(dataset.shard_count(), 2);
        let window = |shard, skip| {
            let iterator = dataset.iterate(shard, None).unwrap();
            iterator.skip(skip).take(8).map(|integer| integer.unwrap() / 2 % 8).collect::<Vec<_>>()
        };

        // Each shard and each window has its own order.
        assert_ne!(window(0, 0), window(1, 0));
        assert_ne!(window(0, 0), window(0, 8));
    }

    #[test]
    fn test_shuffled_iterator_position() {
        // The example at index five fails to load. It keeps its place in the order of its window.
        let error = DatasetError::InvalidArgument { message: "unexpected example".to_string() };
        let examples = (0..10).collect::<Vec<_>>();
        let examples = examples.map(|example| if example == 5 { Err(error.clone()) } else { Ok(example) });
        let dataset = examples.shuffle(4, 42).unwrap();
        let expected = dataset.iterate(0, None).unwrap().collect::<Vec<_>>();
        assert_eq!(expected.len(), 10);
        assert_eq!(expected[4..8].iter().filter(|example| **example == Err(error.clone())).count(), 1);

        let mut iterator = dataset.iterate(0, None).unwrap();
        for count in 0..=10 {
            let position = serde_json::to_string(&iterator.position()).unwrap();
            let start = count / 4 * 4;
            let (window, offset) = (count / 4, count % 4);
            let expected_position = match count {
                10 => r#"{"start":10,"window":3,"offset":0}"#.to_string(),
                _ => format!(r#"{{"start":{start},"window":{window},"offset":{offset}}}"#),
            };
            assert_eq!(position, expected_position);

            let resumed = dataset.iterate(0, Some(serde_json::from_str(&position).unwrap())).unwrap();
            assert_eq!(resumed.collect::<Vec<_>>(), expected[count..]);
            assert_eq!(iterator.next().as_ref(), expected[count..].first());
        }

        assert_eq!(
            dataset.iterate(0, Some(ShuffledPosition { start: 8, window: 2, offset: 2 })).err(),
            Some(DatasetError::InvalidArgument {
                message: "offset 2 is out of bounds for a window with 2 examples".to_string(),
            }),
        );
    }

    #[test]
    fn test_selected_dataset() {
        let examples = vec!["a", "b", "c"];
        let dataset = (&examples).select([2, 0, 2]).unwrap();
        assert_eq!(dataset.len(), 3);
        assert_eq!(dataset.iterate(0, None).unwrap().collect::<Vec<_>>(), [Ok("c"), Ok("a"), Ok("c")]);
        assert!(matches!(
            dataset.get(3),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 3 is out of bounds for a dataset of length 3",
        ));

        assert!((&examples).select([]).unwrap().is_empty());
        assert!(matches!(
            examples.select([1, 3]),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 3 is out of bounds for a dataset of length 3",
        ));
    }

    #[test]
    fn test_expanded_dataset() {
        // Place examples without outputs at the start, in the middle and at the end.
        let examples = vec!["a", "b", "c", "d", "e", "f"];
        let dataset =
            (&examples).expand([0, 2, 0, 0, 1, 0], |example, output| Ok(format!("{example}{output}"))).unwrap();
        assert_eq!(dataset.len(), 3);
        assert_eq!(
            dataset.iterate(0, None).unwrap().collect::<Result<Vec<_>, _>>(),
            Ok(vec!["b0".to_string(), "b1".to_string(), "e0".to_string()]),
        );
        assert!(matches!(
            dataset.get(3),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 3 is out of bounds for a dataset of length 3",
        ));

        assert!(Vec::<&str>::new().expand([], |example, _| Ok(example)).unwrap().is_empty());
        assert!(matches!(
            (&examples).expand([1, 1], |example, _| Ok(example)),
            Err(DatasetError::InvalidArgument { message })
                if message == "got 2 output counts for a dataset of length 6",
        ));
        assert!(matches!(
            examples.expand([usize::MAX, 1, 0, 0, 0, 0], |example, _| Ok(example)),
            Err(DatasetError::InvalidArgument { message }) if message == "the total number of outputs is too large",
        ));
    }

    #[test]
    fn test_concatenated_dataset() {
        let dataset = vec![1, 2].concatenate(Vec::new()).concatenate([3].as_slice());
        assert_eq!(dataset.len(), 3);
        assert_eq!(dataset.iterate(0, None).unwrap().collect::<Vec<_>>(), [Ok(1), Ok(2), Ok(3)]);
        assert!(matches!(
            dataset.get(3),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 3 is out of bounds for a dataset of length 3",
        ));
    }

    #[test]
    fn test_nested_adapters() {
        // Split each pair of the first dataset, append mapped numbers and select from the result in reverse order.
        let pairs = vec![(1, 2), (3, 4)];
        let numbers = pairs.expand([2, 2], |(first, second), output| Ok(if output == 0 { first } else { second }));
        let dataset = numbers.unwrap().concatenate([5, 6].as_slice().map(|number| Ok(number * 10)));
        let dataset = dataset.select((0..6).rev()).unwrap().map(|number| Ok(number + 1));

        let expected = [61, 51, 5, 4, 3, 2];
        for position in 0..=expected.len() {
            let iterator = dataset.iterate(0, Some(position)).unwrap();
            assert_eq!(iterator.collect::<Result<Vec<_>, _>>(), Ok(expected[position..].to_vec()));
        }
    }
}
