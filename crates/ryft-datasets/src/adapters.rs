//! Datasets that transform, select, split up or combine the examples of other datasets.
//!
//! Create them with [`Dataset::map`], [`IndexedDataset::select`], [`IndexedDataset::expand`] and
//! [`IndexedDataset::concatenate`]. They compute each example when it is read, so creating one loads no examples.

use crate::datasets::{Dataset, DatasetIterator, IndexedDataset, IndexedIterator, validate_index};
use crate::errors::DatasetError;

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

#[cfg(test)]
mod tests {
    use std::ops::RangeFrom;

    use pretty_assertions::assert_eq;

    use super::*;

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
        /// One infinite shard per residue modulo the number of shards.
        struct Integers(usize);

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
        struct IntegersIterator {
            integers: RangeFrom<usize>,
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

        let dataset = Integers(2).map(|integer| Ok(integer * integer));
        assert_eq!(dataset.shard_count(), 2);

        let mut iterator = dataset.iterate(1, None).unwrap();
        assert_eq!(iterator.by_ref().take(3).collect::<Vec<_>>(), [Ok(1), Ok(9), Ok(25)]);

        let position = iterator.position();
        assert_eq!(iterator.next(), Some(Ok(49)));
        assert_eq!(dataset.iterate(1, Some(position)).unwrap().next(), Some(Ok(49)));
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
