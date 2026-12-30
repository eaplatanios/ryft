#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-datasets.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-datasets.svg"
)]

//! Read, transform, shuffle, and batch examples from a dataset. Compute a statistic for each example and keep the
//! results for later runs.
//!
//! A [`Dataset`] is a source of examples of any type. [`Dataset::iterate`] reads the examples of one shard in sequence,
//! starting at the beginning or at a saved position. An [`IndexedDataset`] also has a known length and can load the
//! example at any index. Vectors and slices of examples are datasets, and so are JSON Lines, Parquet, and Arrow
//! [files](#reading-and-writing-files). To read examples from elsewhere,
//! [implement the traits](datasets#implementing-a-dataset) for your own type.
//!
//! # Example
//!
//! Split four documents into words and keep those with at most three words.
//!
//! ```rust
//! use ryft_datasets::{Dataset, DatasetIterator, ExampleStatistics, IndexedDataset};
//!
//! # fn main() -> Result<(), ryft_datasets::DatasetError> {
//! # let directory = tempfile::tempdir().unwrap();
//! # let path = directory.path().join("lengths.jsonl");
//! let documents = vec!["a short one", "a document with many words", "short", "two words"];
//! let examples = documents.map(|document| Ok(document.split(' ').collect::<Vec<_>>()));
//!
//! // Count the words of every document, or load the counts from an earlier run.
//! let lengths = ExampleStatistics::load_or_compute(&path, "words", &examples, None, |words| Ok(words.len()))?;
//! assert_eq!(*lengths, [3, 5, 1, 2]);
//!
//! let indices = (0..examples.len()).filter(|index| lengths[*index] <= 3);
//! let examples = examples.select(indices)?;
//!
//! let mut iterator = examples.iterate(0, None)?;
//! assert_eq!(iterator.next().transpose()?, Some(vec!["a", "short", "one"]));
//!
//! // Another iterator can continue from the same position.
//! let mut resumed = examples.iterate(0, Some(iterator.position()))?;
//! assert_eq!(resumed.next().transpose()?, Some(vec!["short"]));
//! assert_eq!(iterator.next().transpose()?, Some(vec!["short"]));
//! # Ok(())
//! # }
//! ```
//!
//! [`Dataset::map`] splits a document each time it is read. The selection needs the word count of every document before
//! it can tell how many remain. [`ExampleStatistics::load_or_compute`] counts the words and stores the counts in a
//! file, so the next run can skip that work.
//!
//! # Adapters
//!
//! Each adapter wraps a dataset and computes its examples when they are read. The examples and lengths below show the
//! result for a dataset with the examples `a`, `b` and `c`.
//!
//! | Function                          | Purpose                                  | Example                | Length |
//! | --------------------------------- | ---------------------------------------- | ---------------------- | -----: |
//! | [`Dataset::map`]                  | Transform each example                   | `f(a) f(b) f(c)`       |      3 |
//! | [`Dataset::shuffle`]              | Shuffle the examples within windows      | `b a c`                |      3 |
//! | [`IndexedDataset::select`]        | Filter, reorder or repeat examples       | `c a`                  |      2 |
//! | [`IndexedDataset::expand`]        | Turn each example into zero or more      | `a₀ a₁ c₀`             |      3 |
//! | [`IndexedDataset::concatenate`]   | Append another dataset                   | `a b c d`              |      4 |
//!
//! `map` and `shuffle` work for every dataset, including an infinite one. The other functions need the length of their
//! input. A shuffled dataset can only be read in sequence, even if its input has random access. Use an [`Order`] to
//! shuffle such an input.
//!
//! # Reading and Writing Files
//!
//! A [`JsonLinesDataset`] provides random access to the lines of JSON Lines files. The `parquet` feature adds
//! `ParquetDataset` for Parquet files and `ArrowDataset` for directories that the `datasets` library of Hugging Face
//! saved. All of them decode each example into a type that implements `serde::Deserialize`. The files can be on a local
//! disk or, with the `object-store` feature, on S3 and similar services. The `hugging-face` feature adds
//! `HuggingFaceDataset`, which opens one split of a dataset on the Hugging Face Hub by its name. The `compression`
//! feature adds `CompressedJsonLinesDataset` for compressed files, which can only be read in sequence. With `parquet`,
//! a `ParquetWriter` writes the splits of a dataset to a directory or to the Hub. Refer to the documentation of the
//! [`files`] module for more information.
//!
//! # Shuffling
//!
//! An [`Order`] decides the sequence in which each epoch visits the examples of an [`IndexedDataset`]. It computes the
//! example index for any position from a seed and the epoch, without storing a permutation. It can also mix several
//! datasets with fixed proportions. Refer to the documentation of the [`orders`] module for more information.
//!
//! # Planning Batches
//!
//! A [`BatchPlanner`] assigns the examples to the rows of every training step before any of them is loaded.
//! [`FixedPlanner`] places the same number of examples in each row. [`PackedPlanner`] packs examples of different sizes
//! into rows with fixed capacities and balances the cost of the rows in a step. [`BatchPlanner::bucket`] gives batches
//! of short rows a smaller shape. Refer to the documentation of the [`planners`] module for more information.
//!
//! # Loading Batches
//!
//! A [`DataLoader`] loads the examples of the planned batches on worker threads and combines those of each row. It
//! yields the batches in order and loads the next ones ahead of time. Its [state](DataLoader::state) is small and
//! continues a run after any step. Refer to the documentation of the [`loaders`] module for more information.
//!
//! # Streaming
//!
//! A [`StreamLoader`] builds batches from any [`Dataset`], including one without random access or without an end. Each
//! row reads its own shards and takes examples until the next one does not fit. The loader never ends. Refer to the
//! documentation of the [`streams`] module for more information.
//!
//! # Integration
//!
//! Two features connect both loaders to the rest of Ryft:
//!
//!   - `xla` adds `PlacedDataLoader`, which places the batches on the devices of a mesh. In a distributed run, each
//!     process loads only the rows of its own devices.
//!   - `checkpoints` saves and restores loader positions with `ryft-checkpoints`. Use `StreamLoaderHandler` to save the
//!     positions of the rows of a stream across processes.
//!
//! # Failures
//!
//! Reading an example returns a [`DatasetError`] if it cannot be loaded or a function passed to an adapter fails. Wrap
//! your own errors with [`DatasetError::custom`]. No adapter skips a failed example. An iterator returns the error in
//! place of the example, and the caller decides whether to continue with the next one.

pub mod adapters;
pub mod datasets;
pub mod errors;
pub mod files;
pub mod loaders;
pub mod orders;
pub mod planners;
pub mod statistics;
pub mod streams;

#[cfg(feature = "checkpoints")]
pub mod checkpoints;

#[cfg(feature = "xla")]
pub mod xla;

pub use adapters::{
    ConcatenatedDataset, ExpandedDataset, MappedDataset, MappedIterator, SelectedDataset, ShuffledDataset,
    ShuffledIterator, ShuffledPosition,
};
pub use datasets::{Dataset, DatasetIterator, IndexedDataset, IndexedIterator};
pub use errors::{CustomDatasetError, DatasetError};
pub use files::{FileOptions, JsonLinesDataset};
pub use loaders::{Batch, DataLoader, DataLoaderState, RowContext};
pub use orders::{EpochOrder, MixtureComponent, Order};
pub use planners::{
    BatchPlan, BatchPlanner, BucketedEpochPlan, BucketedPlanner, EpochPlan, ExampleSize, FixedEpochPlan, FixedPlanner,
    PackedEpochPlan, PackedPlanner, RecordedEpochPlan, RecordedPlanner, Remainder,
};
pub use statistics::ExampleStatistics;
pub use streams::{StreamLoader, StreamLoaderState, StreamStep};

#[cfg(feature = "checkpoints")]
pub use checkpoints::StreamLoaderHandler;
#[cfg(feature = "parquet")]
pub use files::{ArrowDataset, ParquetDataset, ParquetWriter};
#[cfg(feature = "compression")]
pub use files::{CompressedJsonLinesDataset, CompressedJsonLinesIterator};
#[cfg(feature = "hugging-face")]
pub use files::{HuggingFaceDataset, HuggingFaceOptions};
#[cfg(feature = "xla")]
pub use xla::{BatchLoader, PlacedDataLoader};
