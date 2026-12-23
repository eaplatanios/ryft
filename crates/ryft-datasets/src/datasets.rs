//! Read examples in sequence or by index.
//!
//! [`Dataset`] returns an iterator over the examples of a shard and can continue from a saved position. The number of
//! examples may be unknown or infinite. [`IndexedDataset`] adds a length and random access, which batch planning and
//! [`ExampleStatistics`](crate::ExampleStatistics) need.
//!
//! Vectors and slices of cloneable examples implement both traits. So do references and [`Arc`]s of other datasets,
//! which let several consumers share one dataset.
//!
//! # Implementing a Dataset
//!
//! A dataset with random access can return an [`IndexedIterator`] from [`Dataset::iterate`]. This one computes its
//! examples.
//!
//! ```rust
//! use ryft_datasets::{Dataset, DatasetError, DatasetIterator, IndexedDataset, IndexedIterator};
//!
//! /// Squares of the integers below a limit.
//! struct Squares(usize);
//!
//! impl Dataset for Squares {
//!     type Example = usize;
//!     type Position = usize;
//!     type Iterator<'o> = IndexedIterator<'o, Self>;
//!
//!     fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
//!         IndexedIterator::new(self, shard, position)
//!     }
//! }
//!
//! impl IndexedDataset for Squares {
//!     fn len(&self) -> usize {
//!         self.0
//!     }
//!
//!     fn get(&self, index: usize) -> Result<usize, DatasetError> {
//!         if index < self.0 {
//!             Ok(index * index)
//!         } else {
//!             Err(DatasetError::InvalidArgument { message: format!("there is no square at index {index}") })
//!         }
//!     }
//! }
//!
//! # fn main() -> Result<(), DatasetError> {
//! let squares = Squares(4);
//! let mut iterator = squares.iterate(0, None)?;
//! assert_eq!(iterator.next(), Some(Ok(0)));
//! assert_eq!(iterator.next(), Some(Ok(1)));
//!
//! // Save the position and continue from it with a new iterator.
//! let position = iterator.position();
//! assert_eq!(squares.iterate(0, Some(position))?.collect::<Result<Vec<_>, _>>()?, [4, 9]);
//! # Ok(())
//! # }
//! ```

use std::ops::Range;
use std::sync::Arc;

use crate::{ConcatenatedDataset, DatasetError, ExpandedDataset, MappedDataset, SelectedDataset, ShuffledDataset};

/// Examples that can be read in sequence. The sequence may be infinite.
///
/// A dataset consists of one or more shards that can be read independently of each other. For example, a dataset stored
/// in several compressed files can have one shard per file.
pub trait Dataset: Send + Sync {
    /// Type of the examples in this dataset.
    type Example: Send;

    /// Type of the positions from which reading can continue.
    type Position: Clone + Send;

    /// Type of the iterators over one shard of this dataset.
    type Iterator<'o>: DatasetIterator<Example = Self::Example, Position = Self::Position>
    where
        Self: 'o;

    /// Returns the number of shards that can be read independently of each other. The default is one.
    fn shard_count(&self) -> usize {
        1
    }

    /// Returns an iterator over the examples of `shard`. It starts at `position`, or at the first example if `position`
    /// is [`None`]. Repeated calls with the same arguments must return iterators over the same examples.
    ///
    /// # Errors
    ///
    /// Returns a [`DatasetError`] if `shard` is out of bounds or the shard cannot be opened at `position`.
    fn iterate(&self, shard: usize, position: Option<Self::Position>) -> Result<Self::Iterator<'_>, DatasetError>;

    /// Applies `function` to each example when it is read. The mapped dataset keeps the shards and positions of this
    /// one. It is an [`IndexedDataset`] if this dataset is one.
    ///
    /// Reading an example again calls `function` again, possibly on another thread. The function must therefore return
    /// the same result for the same example. An error does not end the iteration.
    fn map<T: Send, F: Fn(Self::Example) -> Result<T, DatasetError> + Send + Sync>(
        self,
        function: F,
    ) -> MappedDataset<Self, F>
    where
        Self: Sized,
    {
        MappedDataset::new(self, function)
    }

    /// Shuffles the examples of each shard within windows of `window_size` consecutive examples. The last window of
    /// a shard can be shorter. The order depends only on `seed`, the shard, and the number and length of the window.
    ///
    /// ```rust
    /// # use ryft_datasets::{Dataset, DatasetError};
    /// # fn main() -> Result<(), DatasetError> {
    /// let shuffled = vec![0, 1, 2, 3, 4, 5, 6].shuffle(3, 42)?;
    /// assert_eq!(shuffled.iterate(0, None)?.collect::<Result<Vec<_>, _>>()?, [2, 0, 1, 4, 3, 5, 6]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// An iterator holds the examples of one window in memory. Larger windows mix the examples better, but
    /// continuing from inside a window reads it again. This works for every dataset, including an infinite one. For
    /// an [`IndexedDataset`], prefer an [`Order`](crate::Order), which can shuffle all examples without loading them.
    ///
    /// Every iterator over the same shard returns the same order. A [`StreamLoader`](crate::StreamLoader) can shuffle
    /// a dataset in another order each time that it starts over.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `window_size` is zero.
    fn shuffle(self, window_size: usize, seed: u64) -> Result<ShuffledDataset<Self>, DatasetError>
    where
        Self: Sized,
    {
        ShuffledDataset::new(self, window_size, seed)
    }
}

/// Iterator over one shard of a [`Dataset`].
pub trait DatasetIterator: Iterator<Item = Result<<Self as DatasetIterator>::Example, DatasetError>> {
    /// Type of the examples that this iterator returns.
    type Example;

    /// Type of the positions that this iterator reports.
    type Position: Clone;

    /// Returns the position of the next example. Pass it to [`Dataset::iterate`] to continue from there.
    fn position(&self) -> Self::Position;
}

/// Finite [`Dataset`] with random access to its examples.
///
/// The adapters in this trait consume the dataset. Call them on a reference or an [`Arc`] to keep using the original.
///
/// Computing [`ExampleStatistics`](crate::ExampleStatistics) and planning batches need the number of examples up front.
/// The compiler therefore rejects a dataset that can only be read in sequence.
///
/// ```compile_fail,E0277
/// # use ryft_datasets::{Dataset, ExampleStatistics};
/// fn compute<D: Dataset>(dataset: &D) {
///     let statistics = ExampleStatistics::load_or_compute("statistics.jsonl", "key", dataset, None, |_| Ok(0));
/// }
/// ```
///
/// ```compile_fail,E0277
/// # use ryft_datasets::{Dataset, FixedPlanner, Remainder};
/// fn plan<D: Dataset>(dataset: &D) {
///     let planner = FixedPlanner::new(dataset, 1, 8, Remainder::Pad);
/// }
/// ```
pub trait IndexedDataset: Dataset {
    /// Returns the number of examples in this dataset. The length must stay the same for the lifetime of the dataset.
    fn len(&self) -> usize;

    /// Returns `true` if this dataset has no examples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Loads the example at `index`. Repeated calls with the same index must return the same example.
    ///
    /// While this trait is in scope, calling `get` on a [`Vec`] or an [`Arc`] selects this function instead of
    /// [the one for slices](slice::get), which returns an [`Option`].
    ///
    /// # Errors
    ///
    /// Returns a [`DatasetError`] if `index` is out of bounds or the example cannot be read or decoded.
    fn get(&self, index: usize) -> Result<Self::Example, DatasetError>;

    /// Selects the examples at `indices` in the given order. An index can appear more than once.
    ///
    /// To filter a dataset, select the indices whose [`ExampleStatistics`](crate::ExampleStatistics) satisfy a
    /// condition. The selection has a known length even though the condition depends on the examples.
    ///
    /// ```rust
    /// # use ryft_datasets::{Dataset, DatasetError, IndexedDataset};
    /// # fn main() -> Result<(), DatasetError> {
    /// let selected = vec!["a", "b", "c"].select([2, 0])?;
    /// assert_eq!(selected.iterate(0, None)?.collect::<Result<Vec<_>, _>>()?, ["c", "a"]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if an index is out of bounds.
    fn select<I: IntoIterator<Item = usize>>(self, indices: I) -> Result<SelectedDataset<Self>, DatasetError>
    where
        Self: Sized,
    {
        SelectedDataset::new(self, indices)
    }

    /// Turns each example into several. The example at index `i` contributes as many outputs as the `i`-th element of
    /// `counts`, which can be zero. `function` receives an example and the index of one of its outputs, counted from
    /// zero for each example.
    ///
    /// ```rust
    /// # use ryft_datasets::{Dataset, DatasetError, IndexedDataset};
    /// # fn main() -> Result<(), DatasetError> {
    /// let documents = vec!["abcde", "", "fg"];
    /// let counts = documents.iter().map(|document| document.len().div_ceil(2)).collect::<Vec<_>>();
    /// let chunks = documents.expand(counts, |document, output| {
    ///     let start = 2 * output;
    ///     Ok(&document[start..document.len().min(start + 2)])
    /// })?;
    /// assert_eq!(chunks.iterate(0, None)?.collect::<Result<Vec<_>, _>>()?, ["ab", "cd", "e", "fg"]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Each output loads its example again and calls `function` again. The function must therefore return the same
    /// result for the same arguments.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `counts` does not have one element per example or the total number
    /// of outputs overflows a [`usize`].
    fn expand<T: Send, I: IntoIterator<Item = usize>, F>(
        self,
        counts: I,
        function: F,
    ) -> Result<ExpandedDataset<Self, F>, DatasetError>
    where
        Self: Sized,
        F: Fn(Self::Example, usize) -> Result<T, DatasetError> + Send + Sync,
    {
        ExpandedDataset::new(self, counts, function)
    }

    /// Appends the examples of `other` to this dataset. Both must have the same type of examples.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the combined length overflows a [`usize`].
    fn concatenate<D: IndexedDataset<Example = Self::Example>>(
        self,
        other: D,
    ) -> Result<ConcatenatedDataset<Self, D>, DatasetError>
    where
        Self: Sized,
    {
        ConcatenatedDataset::new(self, other)
    }
}

/// Iterator over the examples of an [`IndexedDataset`] with one shard. Its positions are indices.
///
/// The iterator moves past an example that fails to load, so the next call loads the example after it.
pub struct IndexedIterator<'o, D: ?Sized> {
    /// Dataset that the examples belong to.
    dataset: &'o D,

    /// Indices of the remaining examples.
    indices: Range<usize>,
}

impl<'o, D: ?Sized + IndexedDataset> IndexedIterator<'o, D> {
    /// Creates an iterator over `dataset` from the arguments of [`Dataset::iterate`]. The only valid `shard` is zero.
    /// The length of the dataset is a valid `position` and yields no examples.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `shard` or `position` is out of bounds.
    pub fn new(dataset: &'o D, shard: usize, position: Option<usize>) -> Result<Self, DatasetError> {
        if shard != 0 {
            return Err(DatasetError::InvalidArgument {
                message: format!("shard {shard} is out of bounds for a dataset with one shard"),
            });
        }

        let index = position.unwrap_or(0);
        let length = dataset.len();
        if index > length {
            return Err(DatasetError::InvalidArgument {
                message: format!("position {index} is out of bounds for a dataset of length {length}"),
            });
        }

        Ok(Self { dataset, indices: index..length })
    }
}

impl<D: ?Sized + IndexedDataset> Iterator for IndexedIterator<'_, D> {
    type Item = Result<D::Example, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.dataset.get(self.indices.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl<D: ?Sized + IndexedDataset> ExactSizeIterator for IndexedIterator<'_, D> {}

impl<D: ?Sized + IndexedDataset> DatasetIterator for IndexedIterator<'_, D> {
    type Example = D::Example;
    type Position = usize;

    fn position(&self) -> usize {
        self.indices.start
    }
}

impl<T: Clone + Send + Sync> Dataset for [T] {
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

impl<T: Clone + Send + Sync> IndexedDataset for [T] {
    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        Ok(self[validate_index(index, self.len())?].clone())
    }
}

impl<T: Clone + Send + Sync> Dataset for Vec<T> {
    type Example = T;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, [T]>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        self.as_slice().iterate(shard, position)
    }
}

impl<T: Clone + Send + Sync> IndexedDataset for Vec<T> {
    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        IndexedDataset::get(self.as_slice(), index)
    }
}

impl<D: ?Sized + Dataset> Dataset for &D {
    type Example = D::Example;
    type Position = D::Position;
    type Iterator<'o>
        = D::Iterator<'o>
    where
        Self: 'o;

    fn shard_count(&self) -> usize {
        (**self).shard_count()
    }

    fn iterate(&self, shard: usize, position: Option<Self::Position>) -> Result<Self::Iterator<'_>, DatasetError> {
        (**self).iterate(shard, position)
    }
}

impl<D: ?Sized + IndexedDataset> IndexedDataset for &D {
    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, index: usize) -> Result<Self::Example, DatasetError> {
        (**self).get(index)
    }
}

impl<D: ?Sized + Dataset> Dataset for Arc<D> {
    type Example = D::Example;
    type Position = D::Position;
    type Iterator<'o>
        = D::Iterator<'o>
    where
        Self: 'o;

    fn shard_count(&self) -> usize {
        (**self).shard_count()
    }

    fn iterate(&self, shard: usize, position: Option<Self::Position>) -> Result<Self::Iterator<'_>, DatasetError> {
        (**self).iterate(shard, position)
    }
}

impl<D: ?Sized + IndexedDataset> IndexedDataset for Arc<D> {
    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, index: usize) -> Result<Self::Example, DatasetError> {
        (**self).get(index)
    }
}

/// Returns `index` if it is in bounds for a dataset of the given `length`. Otherwise returns
/// [`DatasetError::InvalidArgument`].
pub(crate) fn validate_index(index: usize, length: usize) -> Result<usize, DatasetError> {
    if index >= length {
        return Err(DatasetError::InvalidArgument {
            message: format!("example index {index} is out of bounds for a dataset of length {length}"),
        });
    }

    Ok(index)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_indexed_iterator_new() {
        let examples = [10, 20, 30].as_slice();
        assert!(matches!(
            IndexedIterator::new(examples, 1, None),
            Err(DatasetError::InvalidArgument { message })
                if message == "shard 1 is out of bounds for a dataset with one shard",
        ));
        assert!(matches!(
            IndexedIterator::new(examples, 0, Some(4)),
            Err(DatasetError::InvalidArgument { message })
                if message == "position 4 is out of bounds for a dataset of length 3",
        ));
    }

    #[test]
    fn test_indexed_iterator_next() {
        // Continue from every position, including the one after the last example.
        let examples = [10, 20, 30].as_slice();
        for position in 0..=3 {
            let iterator = IndexedIterator::new(examples, 0, Some(position)).unwrap();
            assert_eq!(iterator.collect::<Result<Vec<_>, _>>(), Ok(examples[position..].to_vec()));
        }

        // The iterator keeps returning `None` at the end.
        let mut iterator = IndexedIterator::new([10].as_slice(), 0, None).unwrap();
        assert_eq!(iterator.next(), Some(Ok(10)));
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.position(), 1);

        let mut iterator = IndexedIterator::new([0; 0].as_slice(), 0, None).unwrap();
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.position(), 0);
    }

    #[test]
    fn test_indexed_iterator_size_hint() {
        let mut iterator = IndexedIterator::new([10, 20, 30].as_slice(), 0, Some(1)).unwrap();
        assert_eq!(iterator.size_hint(), (2, Some(2)));
        assert_eq!(iterator.next(), Some(Ok(20)));
        assert_eq!(iterator.len(), 1);
        assert_eq!(iterator.next(), Some(Ok(30)));
        assert_eq!(iterator.size_hint(), (0, Some(0)));
    }

    #[test]
    fn test_indexed_iterator_position() {
        let examples = [10, 20, 30].as_slice();
        let mut iterator = IndexedIterator::new(examples, 0, Some(1)).unwrap();
        assert_eq!(iterator.position(), 1);
        assert_eq!(iterator.next(), Some(Ok(20)));
        assert_eq!(iterator.position(), 2);

        // A failed example does not stop the iterator or repeat.
        let error = DatasetError::InvalidArgument { message: "unexpected example".to_string() };
        let examples = examples.map(|example| if example == 20 { Err(error.clone()) } else { Ok(example) });
        let mut iterator = IndexedIterator::new(&examples, 0, Some(1)).unwrap();
        assert_eq!(iterator.next(), Some(Err(error.clone())));
        assert_eq!(iterator.position(), 2);
        assert_eq!(iterator.next(), Some(Ok(30)));
    }

    #[test]
    fn test_indexed_dataset_for_collections() {
        let examples = vec!["a", "b"];
        let shared = Arc::<[&str]>::from(examples.clone());
        assert_eq!(IndexedDataset::len(&examples), 2);
        assert_eq!(IndexedDataset::len(&shared), 2);
        assert_eq!(IndexedDataset::len(&examples.as_slice()), 2);
        assert!(!IndexedDataset::is_empty(&examples));
        assert!(IndexedDataset::is_empty(&Vec::<&str>::new()));

        assert_eq!(IndexedDataset::get(&examples, 1), Ok("b"));
        assert_eq!(IndexedDataset::get(&shared, 1), Ok("b"));
        assert_eq!(IndexedDataset::get(&examples.as_slice(), 1), Ok("b"));
        assert!(matches!(
            IndexedDataset::get(&shared, 2),
            Err(DatasetError::InvalidArgument { message })
                if message == "example index 2 is out of bounds for a dataset of length 2",
        ));

        assert_eq!(shared.shard_count(), 1);
        assert_eq!(examples.iterate(0, Some(1)).unwrap().collect::<Vec<_>>(), [Ok("b")]);
        assert_eq!(shared.iterate(0, Some(1)).unwrap().collect::<Vec<_>>(), [Ok("b")]);
        assert_eq!(examples.as_slice().iterate(0, Some(1)).unwrap().collect::<Vec<_>>(), [Ok("b")]);
    }
}
