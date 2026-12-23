//! Build batches from datasets without random access.
//!
//! A [`StreamLoader`] reads any [`Dataset`], including one that never ends. It suits data that cannot seek to an
//! example, such as compressed files and generators. Each row of a batch reads its own shards of the dataset and takes
//! examples until one of its capacities is full or the next example does not fit. That example then starts the row of
//! the next step.
//!
//! ```text
//! Row 0: Shards 0, 2, 4, … ──▶ Shuffling Window ──▶ Row of Each Step ──┐
//! Row 1: Shards 1, 3, 5, … ──▶ Shuffling Window ──▶ Row of Each Step ──┴▶ Batches in Order ──▶ Training Loop
//! ```
//!
//! Use a [`DataLoader`](crate::DataLoader) for an [`IndexedDataset`](crate::IndexedDataset). It shuffles all examples,
//! packs the rows more tightly, and can visit each example exactly once.
//!
//! # Example
//!
//! Each batch has one row with space for four words:
//!
//! ```rust
//! use ryft_datasets::{DatasetError, StreamLoader};
//!
//! # fn main() -> Result<(), DatasetError> {
//! let documents = vec!["a short one", "two words", "short", "four words this time"];
//! let mut loader = StreamLoader::new(
//!     documents,
//!     |document| Ok([document.split(' ').count() as u64]),
//!     [4],
//!     1,
//!     |_, documents| Ok(documents.join(" ")),
//! )?;
//!
//! // The two words of the second document do not fit into the first row.
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), ["a short one"]);
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), ["two words short"]);
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), ["four words this time"]);
//!
//! // The row reads its only shard again.
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), ["a short one"]);
//! # Ok(())
//! # }
//! ```
//!
//! # Shards and Passes
//!
//! The row at index `i` reads every shard whose index has the remainder `i` when divided by the number of rows. A
//! dataset therefore needs at least one shard per row. The contents of a row do not depend on the other rows, on the
//! number of threads, or on the process that loads it. In a distributed run, each process can load a part of the rows
//! without exchanging any data with the others.
//!
//! When a row has read all of its shards, it starts another pass over them. It stays in a shard that never ends. The
//! loader hence never ends either, and the caller decides how many steps to run. The rows advance independently. If
//! their shards differ in size, some examples appear more often than others.
//!
//! [`StreamLoader::with_shuffle`] shuffles the shards of each row, and the examples of each shard within windows like
//! [`Dataset::shuffle`]. Every pass has a new order.
//!
//! # Failures
//!
//! An error takes the place of the batch that it belongs to, after all earlier batches. If several rows of a batch
//! fail, the loader reports the first of them. A panic in the dataset or in a function of the caller becomes an error
//! as well. The loader then stops and returns [`None`] until [`StreamLoader::restore`] moves it to another batch.
//!
//! A failure to load or collate a row is a [`DatasetError::StreamRow`], which names the step and the row. If an example
//! could not be read or measured, the source of that error is a [`DatasetError::Shard`]. A row also fails if a pass
//! over its shards finds no examples.
//!
//! # Resuming
//!
//! [`StreamLoader::state`] describes the position of each loaded row after the last batch that the caller received. A
//! new loader for the same data continues from there after [`StreamLoader::restore`]. It opens the shard of each row at
//! its position and reads the examples of the current window again. For a dataset that cannot seek, such as a
//! compressed file, this includes everything before that position in the shard.
//!
//! The states of different processes hold different rows. With the `checkpoints` feature, `StreamLoaderHandler` saves
//! every row in its own file, so that a run can continue with another number of processes.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{array, iter};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapters::{ShuffledDataset, ShuffledIterator, ShuffledPosition, validate_window_size};
use crate::datasets::{Dataset, DatasetIterator};
use crate::errors::DatasetError;
use crate::loaders::{Batch, DEFAULT_PREFETCH_COUNT, RowContext, catch_panic, spawn};
use crate::orders::{Permutation, derive_key, fingerprint};
use crate::planners::{validate_capacities, validate_row_count, validate_usage};

/// Version of the format of [`StreamLoaderState`].
const STATE_VERSION: u32 = 1;

/// Metadata of a [`Batch`] from a [`StreamLoader`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StreamStep {
    /// Number of batches before this one.
    step: u64,
}

impl StreamStep {
    /// Returns the number of batches before this one, including those before a restored state.
    pub fn step(&self) -> u64 {
        self.step
    }
}

impl<T> Batch<T, StreamStep> {
    /// Returns the number of batches before this one, including those before a restored state.
    pub fn step(&self) -> u64 {
        self.metadata().step
    }
}

impl RowContext<StreamStep> {
    /// Returns the number of batches before the one that the row belongs to, including those before a restored state.
    pub fn step(&self) -> u64 {
        self.metadata().step
    }

    /// Derives a seed for the example at the position `example` of this row. Pass it to any random number generator.
    ///
    /// Use another `seed` for each kind of augmentation, so that their random numbers are unrelated. The result is the
    /// same on every platform. Each repetition of an example gets another seed, because it belongs to another step.
    pub fn random_seed(&self, seed: u64, example: usize) -> u64 {
        fingerprint([seed, self.step(), self.row() as u64, example as u64])
    }

    /// Adds the position of this row to `source`.
    pub(crate) fn error(&self, source: DatasetError) -> DatasetError {
        DatasetError::StreamRow { step: self.step(), row: self.row(), source: Box::new(source) }
    }
}

/// Position from which a [`StreamLoader`] continues, along with what identifies its batches.
///
/// It contains only the rows that the loader loads. Get it from [`StreamLoader::state`] and pass it to
/// [`StreamLoader::restore`]. The positions within the dataset are JSON values. Save the state as JSON or in another
/// format that describes its own structure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLoaderState {
    /// Version of this format.
    version: u32,

    /// Step of the next batch.
    step: u64,

    /// Fingerprint of the settings that determine the batches.
    fingerprint: u64,

    /// Key that the caller chose for the contents of the dataset.
    key: Option<String>,

    /// Position of each row, with the index of the row as its key.
    rows: BTreeMap<usize, StreamRowState>,
}

impl StreamLoaderState {
    /// Returns the step of the next batch, which is the number of batches before it.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Returns this state with the given `rows` only. Returns an error if it does not contain one of them.
    pub(crate) fn select_rows(&self, rows: impl IntoIterator<Item = usize>) -> Result<Self, DatasetError> {
        let rows = rows.into_iter().map(|row| match self.rows.get(&row) {
            Some(state) => Ok((row, state.clone())),
            None => Err(DatasetError::InvalidArgument {
                message: format!("the state of the stream loader does not contain row {row}"),
            }),
        });
        Ok(Self { rows: rows.collect::<Result<_, _>>()?, key: self.key.clone(), ..*self })
    }
}

#[cfg(feature = "checkpoints")]
impl StreamLoaderState {
    /// Returns the indices of the rows in this state.
    pub(crate) fn rows(&self) -> impl Iterator<Item = usize> {
        self.rows.keys().copied()
    }

    /// Adds the rows of `other` to this state. Returns an error if it comes from another step or from a loader with
    /// other batches.
    pub(crate) fn merge(&mut self, other: Self) -> Result<(), DatasetError> {
        let shared = |state: &Self| (state.version, state.step, state.fingerprint, state.key.clone());
        if shared(self) != shared(&other) {
            return Err(DatasetError::InvalidArgument {
                message: format!(
                    "the rows of the stream loader were saved at the steps {} and {} or with different settings",
                    self.step, other.step,
                ),
            });
        }

        self.rows.extend(other.rows);
        Ok(())
    }
}

/// Position of one row in a [`StreamLoaderState`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct StreamRowState {
    /// Number of finished passes over the shards of the row.
    pass: u64,

    /// Number of shards that the current pass has finished.
    shard_index: usize,

    /// Position within the current shard, or [`None`] at its start.
    position: Option<Value>,
}

/// Iterator that builds batches from any [`Dataset`] on worker threads. It never ends.
///
/// The type `B` is what the `collate` function returns for one row. A [`Batch`] holds one value of this type for each
/// row that the loader loads. Refer to the [module documentation](self) for an example and for more information on
/// shards, failures, and resuming.
///
/// # Threads
///
/// The first call of [`next`](Iterator::next) starts the threads. Each thread works on its own rows, because an
/// iterator over a shard returns the examples one after another. Threads beyond the number of rows would have nothing
/// to do. Dropping the loader waits for calls of the dataset and of the caller's functions that are in progress.
///
/// If [`Self::wait_time`] grows by a noticeable part of each step, move expensive work from the dataset to the training
/// step, or divide the rows between more processes.
pub struct StreamLoader<B> {
    /// Source of the rows.
    source: Arc<dyn StreamSource<B>>,

    /// Number of rows in the whole batch.
    row_count: usize,

    /// Indices of the rows to load.
    rows: Vec<usize>,

    /// Settings for shuffling, if any.
    shuffle: Option<Shuffle>,

    /// Largest number of worker threads.
    worker_count: usize,

    /// Number of batches that are loaded ahead of time.
    prefetch_count: usize,

    /// Position after the last batch that the caller received.
    state: StreamLoaderState,

    /// Total time that callers spent waiting for batches.
    wait_time: Duration,

    /// Whether loading a batch failed since the last call of [`Self::restore`].
    has_failed: bool,

    /// Threads that load the rows, or [`None`] while nothing is being loaded.
    pipeline: Option<StreamPipeline<B>>,
}

impl<B: 'static + Send> StreamLoader<B> {
    /// Creates a loader for batches with `row_count` rows from the examples of `dataset`. It loads all rows by default.
    ///
    /// `measure` returns how much an example uses of each of the `capacities` of a row. The total usage of the examples
    /// in a row never exceeds any of them. To place a fixed number of examples in each row, use that number as the only
    /// capacity and return `[1]` for every example.
    ///
    /// `collate` receives the examples of one row and combines them into a value, which usually consists of arrays with
    /// a fixed shape. A row always has at least one example.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `row_count` is zero, if there are no capacities, if one of them is
    /// zero, or if `dataset` has fewer shards than there are rows.
    pub fn new<
        const N: usize,
        D: 'static + Dataset<Position: Serialize + DeserializeOwned>,
        M: 'static + Send + Sync + Fn(&D::Example) -> Result<[u64; N], DatasetError>,
        F: 'static + Send + Sync + Fn(&RowContext<StreamStep>, Vec<D::Example>) -> Result<B, DatasetError>,
    >(
        dataset: D,
        measure: M,
        capacities: [u64; N],
        row_count: usize,
        collate: F,
    ) -> Result<Self, DatasetError> {
        validate_row_count(row_count)?;
        validate_capacities(&capacities)?;

        let shard_count = dataset.shard_count();
        if shard_count < row_count {
            return Err(DatasetError::InvalidArgument {
                message: format!("{row_count} rows need at least as many shards but the dataset has {shard_count}"),
            });
        }

        let source = Arc::new(DatasetStreamSource { dataset, measure, capacities, row_count, shard_count, collate });
        let rows = (0..row_count).collect::<Vec<_>>();

        Ok(Self {
            state: StreamLoaderState {
                version: STATE_VERSION,
                step: 0,
                fingerprint: source.fingerprint(None),
                key: None,
                rows: initial_rows(&rows),
            },
            source,
            row_count,
            rows,
            shuffle: None,
            worker_count: thread::available_parallelism().map_or(1, NonZeroUsize::get),
            prefetch_count: DEFAULT_PREFETCH_COUNT,
            wait_time: Duration::ZERO,
            has_failed: false,
            pipeline: None,
        })
    }

    /// Shuffles the shards of each row, and the examples of each shard within windows of `window_size` examples. The
    /// order depends on `seed` and differs between the passes over the shards. Without this setting, the rows read
    /// their shards and examples in order.
    ///
    /// Each row holds the examples of one window in memory. Restoring a state reads the current window of each row
    /// again. Because this setting changes the batches, the loader starts over from the first step.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `window_size` is zero.
    pub fn with_shuffle(mut self, window_size: usize, seed: u64) -> Result<Self, DatasetError> {
        validate_window_size(window_size)?;
        self.shuffle = Some(Shuffle { window_size, seed });
        self.state.step = 0;
        self.state.fingerprint = self.source.fingerprint(self.shuffle);
        self.state.rows = initial_rows(&self.rows);
        self.has_failed = false;
        self.pipeline = None;
        Ok(self)
    }

    /// Loads only the rows with the given indices. The batches hold them in the same order.
    ///
    /// Use this to load a part of each batch on every process of a distributed run.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if an index is not smaller than the number of rows in a batch. After
    /// the first step, also returns it for a row that this loader has not loaded so far, because its position is
    /// unknown.
    pub fn with_rows<I: IntoIterator<Item = usize>>(mut self, rows: I) -> Result<Self, DatasetError> {
        let rows = rows.into_iter().collect::<Vec<_>>();
        if let Some(row) = rows.iter().find(|row| **row >= self.row_count) {
            return Err(DatasetError::InvalidArgument {
                message: format!("row {row} is out of bounds for batches with {} rows", self.row_count),
            });
        }

        if self.state.step == 0 {
            self.state.rows = initial_rows(&rows);
        } else {
            self.state = self.state.select_rows(rows.iter().copied())?;
        }

        self.rows = rows;
        self.pipeline = None;
        Ok(self)
    }

    /// Uses up to `worker_count` threads to read, measure, and collate the examples. The default is the number of
    /// available processors. The value zero has the same effect as one.
    pub fn with_worker_count(mut self, worker_count: usize) -> Self {
        self.worker_count = worker_count.max(1);
        self.pipeline = None;
        self
    }

    /// Loads `prefetch_count` batches ahead of the one that the caller waits for or works on. The default is two. With
    /// zero, loading starts when the caller asks for a batch.
    pub fn with_prefetch_count(mut self, prefetch_count: usize) -> Self {
        self.prefetch_count = prefetch_count;
        self.pipeline = None;
        self
    }

    /// Adds a `key` to the state that identifies the contents of the dataset, such as its version. Restoring a state
    /// with another key fails.
    pub fn with_key<K: Into<String>>(mut self, key: K) -> Self {
        self.state.key = Some(key.into());
        self
    }

    /// Returns the number of rows in the whole batch.
    pub fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the indices of the rows that this loader loads.
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Returns the state from which a loader continues with the batch after the last one that the caller received.
    pub fn state(&self) -> &StreamLoaderState {
        &self.state
    }

    /// Returns the total time that calls of [`next`](Iterator::next) took.
    pub fn wait_time(&self) -> Duration {
        self.wait_time
    }

    /// Continues from `state` and drops the batches that were loaded ahead of time. This also works after a failure.
    /// The state can contain more rows than this loader loads.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `state` does not contain a row of this loader or if it comes from a
    /// loader with another key, other capacities, another order, or another number of rows or shards. This loader then
    /// stays at its current position.
    pub fn restore(&mut self, state: StreamLoaderState) -> Result<(), DatasetError> {
        if state.version != STATE_VERSION {
            return Err(DatasetError::InvalidArgument {
                message: format!("version {} of the stream loader state is not supported", state.version),
            });
        }

        if state.key != self.state.key {
            return Err(DatasetError::InvalidArgument {
                message: format!(
                    "the saved stream loader has the key {:?} but this one has {:?}",
                    state.key, self.state.key,
                ),
            });
        }

        if state.fingerprint != self.state.fingerprint {
            return Err(DatasetError::InvalidArgument {
                message: "the saved stream loader has other settings or another number of shards".to_string(),
            });
        }

        self.state = state.select_rows(self.rows.iter().copied())?;
        self.pipeline = None;
        self.has_failed = false;

        Ok(())
    }

    /// Starts the threads unless they are running, and returns the pipeline that they belong to.
    pub(crate) fn start(&mut self) -> Result<&mut StreamPipeline<B>, DatasetError> {
        if self.pipeline.is_none() {
            self.pipeline = Some(StreamPipeline::new(self)?);
        }
        Ok(self.pipeline.as_mut().unwrap())
    }

    /// Returns the next batch and starts to load the ones after it.
    fn load(&mut self) -> Result<Batch<Vec<B>, StreamStep>, DatasetError> {
        let step = self.state.step;
        let limit = step.saturating_add(1).saturating_add(self.prefetch_count as u64);
        let (values, states) = self.start()?.receive(limit)?;
        self.state.step = step + 1;
        self.state.rows = self.rows.iter().copied().zip(states).collect();
        Ok(Batch::new(StreamStep { step }, values))
    }
}

impl<B: 'static + Send> Iterator for StreamLoader<B> {
    type Item = Result<Batch<Vec<B>, StreamStep>, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.has_failed {
            return None;
        }

        let start = Instant::now();
        let batch = self.load();
        self.wait_time += start.elapsed();

        self.has_failed = batch.is_err();
        if self.has_failed {
            self.pipeline = None;
        }

        Some(batch)
    }
}

/// Settings of [`StreamLoader::with_shuffle`].
#[derive(Copy, Clone)]
struct Shuffle {
    /// Number of examples in each window.
    window_size: usize,

    /// Seed for the order of the shards and examples.
    seed: u64,
}

/// Returns the states of `rows` before the first step.
fn initial_rows(rows: &[usize]) -> BTreeMap<usize, StreamRowState> {
    rows.iter().map(|row| (*row, StreamRowState::default())).collect()
}

/// Value of a row and the state after it, or the error that takes their place.
type StreamRow<B> = Result<(B, StreamRowState), DatasetError>;

/// Rows of a [`StreamLoader`]. This trait hides the types of the dataset, its examples, and its positions.
trait StreamSource<B>: Send + Sync {
    /// Returns a number that identifies the settings which determine the contents of the rows.
    fn fingerprint(&self, shuffle: Option<Shuffle>) -> u64;

    /// Loads the rows of `worker` until its steps are closed or one of the rows fails.
    fn run(&self, worker: StreamWorker<B>);
}

/// [`StreamSource`] that reads the shards of a [`Dataset`].
struct DatasetStreamSource<const N: usize, D, M, F> {
    /// Dataset that contains the examples.
    dataset: D,

    /// Function that returns how much an example uses of each capacity.
    measure: M,

    /// Capacities of a row.
    capacities: [u64; N],

    /// Number of rows in the whole batch.
    row_count: usize,

    /// Number of shards of the dataset.
    shard_count: usize,

    /// Function that combines the examples of a row.
    collate: F,
}

impl<
    const N: usize,
    B: 'static + Send,
    D: 'static + Dataset<Position: Serialize + DeserializeOwned>,
    M: 'static + Send + Sync + Fn(&D::Example) -> Result<[u64; N], DatasetError>,
    F: 'static + Send + Sync + Fn(&RowContext<StreamStep>, Vec<D::Example>) -> Result<B, DatasetError>,
> StreamSource<B> for DatasetStreamSource<N, D, M, F>
{
    fn fingerprint(&self, shuffle: Option<Shuffle>) -> u64 {
        let shuffle = shuffle.map_or([0, 0, 0], |shuffle| [1, shuffle.window_size as u64, shuffle.seed]);
        let counts = [self.row_count as u64, self.shard_count as u64];
        fingerprint(counts.into_iter().chain(shuffle).chain(self.capacities))
    }

    fn run(&self, worker: StreamWorker<B>) {
        let StreamWorker { rows, mut step, limit, shuffle } = worker;
        let mut rows = rows
            .into_iter()
            .map(|(row, state, sender)| {
                let reader = StreamRowReader {
                    source: self,
                    limit: &limit,
                    shuffle,
                    row,
                    pass: state.pass,
                    shard_index: state.shard_index,
                    start: state.position,
                    is_pass_unused: false,
                    iterator: None,
                    next_example: None,
                };
                (reader, sender)
            })
            .collect::<Vec<_>>();

        while limit.wait(step) {
            for (reader, sender) in &mut rows {
                let context = RowContext::new(StreamStep { step }, reader.row);
                let row = catch_panic(|| {
                    let (examples, state) = reader.read_row()?;
                    Ok(((self.collate)(&context, examples)?, state))
                })
                .map_err(|error| context.error(error));

                let has_failed = row.is_err();
                if sender.send(row).is_err() || has_failed {
                    return;
                }
            }

            step += 1;
        }
    }
}

/// Reads the examples of one row from its shards.
struct StreamRowReader<'o, const N: usize, D: Dataset, M, F> {
    /// Source of the examples.
    source: &'o DatasetStreamSource<N, D, M, F>,

    /// Limit that tells whether the loader still needs the row.
    limit: &'o StepLimit,

    /// Settings for shuffling, if any.
    shuffle: Option<Shuffle>,

    /// Index of the row.
    row: usize,

    /// Number of finished passes over the shards of the row.
    pass: u64,

    /// Number of shards that the current pass has finished.
    shard_index: usize,

    /// Position at which to open the current shard, or [`None`] for its start.
    start: Option<Value>,

    /// Whether no example of the current pass has used any capacity. It is `false` during the first pass of this
    /// reader, because an earlier one can have read a part of it.
    is_pass_unused: bool,

    /// Iterator over the current shard, or [`None`] if it is not open.
    iterator: Option<ShuffledIterator<D::Iterator<'o>>>,

    /// Example that did not fit into the previous row, along with its usage of each capacity.
    next_example: Option<(D::Example, [u64; N])>,
}

impl<
    const N: usize,
    D: Dataset<Position: Serialize + DeserializeOwned>,
    M: Fn(&D::Example) -> Result<[u64; N], DatasetError>,
    F,
> StreamRowReader<'_, N, D, M, F>
{
    /// Returns the examples of the next row and the state after them.
    fn read_row(&mut self) -> Result<(Vec<D::Example>, StreamRowState), DatasetError> {
        let mut examples = Vec::new();
        let mut remaining = self.source.capacities;
        let mut state = StreamRowState::default();
        let mut position = None;
        while !remaining.contains(&0) {
            let (example, usage) = match self.next_example.take() {
                Some(example) => example,
                None => self.read_example()?,
            };

            // An example always fits into an empty row, so this row has at least one.
            if iter::zip(&usage, &remaining).any(|(usage, remaining)| usage > remaining) {
                self.next_example = Some((example, usage));
                break;
            }

            examples.push(example);
            remaining = array::from_fn(|index| remaining[index] - usage[index]);

            // The state must not include an example that does not fit, because the next row starts with it.
            (state.pass, state.shard_index) = (self.pass, self.shard_index);
            position = self.iterator.as_ref().map(DatasetIterator::position);
        }

        state.position = position.map(serde_json::to_value).transpose().map_err(DatasetError::custom)?;

        Ok((examples, state))
    }

    /// Reads the next example of the row and returns it along with its usage of each capacity.
    fn read_example(&mut self) -> Result<(D::Example, [u64; N]), DatasetError> {
        let shard_count = (self.source.shard_count - self.row).div_ceil(self.source.row_count);
        loop {
            if self.limit.is_closed() {
                return Err(DatasetError::InvalidArgument { message: "the stream loader was stopped".to_string() });
            }

            if self.shard_index >= shard_count {
                if self.is_pass_unused {
                    return Err(DatasetError::InvalidArgument {
                        message: "the shards of the row have no examples that use any of its capacity".to_string(),
                    });
                }
                self.pass += 1;
                self.shard_index = 0;
                self.is_pass_unused = true;
            }

            // Each pass has its own seed for the examples. The rows use different shards, but the order of their shards
            // needs a key for each row.
            let (window_size, seed) =
                self.shuffle.map_or((1, 0), |shuffle| (shuffle.window_size, derive_key(shuffle.seed, self.pass)));
            let shard_index = match self.shuffle {
                Some(_) => {
                    let key = derive_key(derive_key(seed, self.row as u64), 0);
                    Permutation::new(shard_count, key).get(self.shard_index)
                }
                None => self.shard_index,
            };
            let shard = self.row + shard_index * self.source.row_count;

            let example = self.next_in_shard(shard, window_size, seed);
            match example.map_err(|error| DatasetError::Shard { shard, source: Box::new(error) })? {
                Some((example, usage)) => {
                    self.is_pass_unused &= usage == [0; N];
                    return Ok((example, usage));
                }
                None => {
                    self.iterator = None;
                    self.shard_index += 1;
                }
            }
        }
    }

    /// Returns the next example of `shard` and its usage of each capacity, or [`None`] at the end. Opens the shard if
    /// necessary and shuffles its examples with the given settings.
    fn next_in_shard(
        &mut self,
        shard: usize,
        window_size: usize,
        seed: u64,
    ) -> Result<Option<(D::Example, [u64; N])>, DatasetError> {
        let iterator = match &mut self.iterator {
            Some(iterator) => iterator,
            None => {
                let start = self.start.take().map(ShuffledPosition::<D::Position>::deserialize);
                let start = start.transpose().map_err(DatasetError::custom)?;
                let dataset = &self.source.dataset;
                self.iterator.insert(ShuffledDataset::iterate_shard(dataset, shard, start, window_size, seed)?)
            }
        };

        let Some(example) = iterator.next().transpose()? else { return Ok(None) };
        let usage = (self.source.measure)(&example)?;
        validate_usage(&usage, &self.source.capacities)?;
        Ok(Some((example, usage)))
    }
}

/// Rows that one thread loads.
struct StreamWorker<B> {
    /// Index of each row, the state from which it continues, and the channel for its values.
    rows: Vec<(usize, StreamRowState, Sender<StreamRow<B>>)>,

    /// First step to load.
    step: u64,

    /// Limit of the steps to load.
    limit: Arc<StepLimit>,

    /// Settings for shuffling, if any.
    shuffle: Option<Shuffle>,
}

/// Threads of a running [`StreamLoader`]. Dropping it stops the threads.
pub(crate) struct StreamPipeline<B> {
    /// Receivers of the values of each row in the order of their steps. A row that fails closes its channel and those
    /// of the later rows on the same thread.
    rows: Vec<Receiver<StreamRow<B>>>,

    /// Limit of the steps that the threads may load.
    limit: Arc<StepLimit>,

    /// Worker threads.
    workers: Vec<JoinHandle<()>>,
}

impl<B: 'static + Send> StreamPipeline<B> {
    /// Starts the worker threads of `loader`.
    fn new(loader: &StreamLoader<B>) -> Result<Self, DatasetError> {
        let worker_count = loader.worker_count.min(loader.rows.len());
        let (senders, receivers) = loader.rows.iter().map(|_| channel()).unzip::<_, _, Vec<_>, Vec<_>>();
        let mut pipeline =
            Self { rows: receivers, limit: Arc::new(StepLimit::default()), workers: Vec::with_capacity(worker_count) };

        let mut rows = (0..worker_count).map(|_| Vec::new()).collect::<Vec<_>>();
        for (position, (row, sender)) in iter::zip(&loader.rows, senders).enumerate() {
            rows[position % worker_count].push((*row, loader.state.rows[row].clone(), sender));
        }

        for rows in rows {
            let source = Arc::clone(&loader.source);
            let limit = Arc::clone(&pipeline.limit);
            let worker = StreamWorker { rows, step: loader.state.step, limit, shuffle: loader.shuffle };
            pipeline.workers.push(spawn("ryft-stream-loader", move || source.run(worker))?);
        }

        Ok(pipeline)
    }

    /// Returns the limit of the steps. Closing it makes a thread that waits for a batch return early.
    #[cfg(feature = "xla")]
    pub(crate) fn limit(&self) -> &Arc<StepLimit> {
        &self.limit
    }

    /// Waits for the values and states of all rows of the next step, and lets the threads load the steps below `limit`.
    /// Returns the error of the first row that failed, if any.
    fn receive(&mut self, limit: u64) -> Result<(Vec<B>, Vec<StreamRowState>), DatasetError> {
        self.limit.raise(limit);

        // A channel can only be closed after the failure of an earlier row or if nobody receives this error.
        let rows = self.rows.iter().map(|row| {
            row.recv().unwrap_or_else(|_| {
                Err(DatasetError::InvalidArgument { message: "the stream loader was stopped".to_string() })
            })
        });
        rows.collect()
    }
}

impl<B> Drop for StreamPipeline<B> {
    fn drop(&mut self) {
        self.limit.close();
        for worker in self.workers.drain(..) {
            worker.join().expect("a stream loader worker panicked");
        }
    }
}

/// Limit of the steps that the worker threads of a [`StreamPipeline`] may load.
#[derive(Default)]
pub(crate) struct StepLimit {
    /// Current limit.
    state: Mutex<StepLimitState>,

    /// Wakes the workers when the limit rises or is closed.
    changed: Condvar,
}

/// State that is shared between the users of a [`StepLimit`].
#[derive(Default)]
struct StepLimitState {
    /// Step after the last one that the workers may load.
    limit: u64,

    /// Whether the workers should stop.
    is_closed: bool,
}

impl StepLimit {
    /// Lets the workers load all steps below `limit`.
    fn raise(&self, limit: u64) {
        self.state.lock().expect("a stream loader worker panicked").limit = limit;
        self.changed.notify_all();
    }

    /// Waits until the workers may load `step`. Returns `false` if they should stop instead.
    fn wait(&self, step: u64) -> bool {
        let state = self.state.lock().expect("a stream loader worker panicked");
        let state = self.changed.wait_while(state, |state| step >= state.limit && !state.is_closed);
        !state.expect("a stream loader worker panicked").is_closed
    }

    /// Returns whether the workers should stop.
    fn is_closed(&self) -> bool {
        self.state.lock().expect("a stream loader worker panicked").is_closed
    }

    /// Makes the workers stop before they read another example.
    pub(crate) fn close(&self) {
        self.state.lock().expect("a stream loader worker panicked").is_closed = true;
        self.changed.notify_all();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::adapters::tests::Integers;
    use crate::datasets::IndexedIterator;

    use super::*;

    /// Dataset with the given examples in each shard.
    pub(crate) struct Shards(pub(crate) Vec<Vec<usize>>);

    impl Dataset for Shards {
        type Example = usize;
        type Position = usize;
        type Iterator<'o> = IndexedIterator<'o, [usize]>;

        fn shard_count(&self) -> usize {
            self.0.len()
        }

        fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
            IndexedIterator::new(&self.0[shard], 0, position)
        }
    }

    /// Returns a loader for batches with `row_count` rows of two examples each.
    fn pair_loader<D: 'static + Dataset<Example = usize, Position = usize>>(
        dataset: D,
        row_count: usize,
    ) -> StreamLoader<Vec<usize>> {
        StreamLoader::new(dataset, |_| Ok([1]), [2], row_count, |_, examples| Ok(examples)).unwrap()
    }

    /// Returns the contents of the next `count` batches.
    fn take_batches<B: 'static + Send>(loader: &mut StreamLoader<B>, count: usize) -> Vec<Vec<B>> {
        loader.take(count).map(|batch| batch.unwrap().into_value()).collect()
    }

    /// Returns an error with the given `message`.
    fn error(message: &str) -> DatasetError {
        DatasetError::InvalidArgument { message: message.to_string() }
    }

    #[test]
    fn test_row_context_random_seed() {
        // Compare the exact result, because another one would change the augmentation of a resumed run.
        let context = |step, row| RowContext::new(StreamStep { step }, row);
        let random_seed = context(3, 1).random_seed(42, 5);
        assert_eq!(random_seed, 4507698009057725972);
        assert_ne!(context(4, 1).random_seed(42, 5), random_seed);
        assert_ne!(context(3, 0).random_seed(42, 5), random_seed);
        assert_ne!(context(3, 1).random_seed(43, 5), random_seed);
        assert_ne!(context(3, 1).random_seed(42, 6), random_seed);
    }

    #[test]
    fn test_stream_loader_new() {
        // The first row reads the shards 0 and 2, and the second one reads the shard 1. Each example uses as much of
        // the first capacity as its value.
        let shards = Shards(vec![vec![3, 2, 2, 0], vec![1, 1, 1, 1], vec![4]]);
        let measure = |example: &usize| Ok([*example as u64, 1]);
        let mut loader = StreamLoader::new(shards, measure, [4, 3], 2, |context, examples| {
            Ok((context.step(), context.row(), examples))
        })
        .unwrap();
        assert_eq!((loader.row_count(), loader.rows()), (2, [0, 1].as_slice()));
        let batch = loader.next().unwrap().unwrap();
        assert_eq!(batch.step(), 0);
        assert_eq!(batch.into_value(), [(0, 0, vec![3]), (0, 1, vec![1, 1, 1])]);

        // A row ends as soon as one of its capacities is full. It continues in the next shard and in the next pass.
        assert_eq!(
            take_batches(&mut loader, 4),
            [
                [(1, 0, vec![2, 2]), (1, 1, vec![1, 1, 1])],
                [(2, 0, vec![0, 4]), (2, 1, vec![1, 1, 1])],
                [(3, 0, vec![3]), (3, 1, vec![1, 1, 1])],
                [(4, 0, vec![2, 2]), (4, 1, vec![1, 1, 1])],
            ],
        );

        let loader = |capacities, row_count| {
            let shards = Shards(vec![vec![1], vec![2]]);
            StreamLoader::new(shards, |_| Ok([1]), capacities, row_count, |_, examples| Ok(examples)).err()
        };
        assert_eq!(loader([1], 0), Some(error("a batch must have at least one row")));
        assert_eq!(loader([0], 1), Some(error("a row must have at least one capacity and none of them can be zero")));
        assert_eq!(loader([1], 3), Some(error("3 rows need at least as many shards but the dataset has 2")));
    }

    #[test]
    fn test_stream_loader_with_shuffle() {
        // Each row reads four shards with three examples per pass.
        let shards = || Shards((0..8).map(|shard| (3 * shard..3 * shard + 3).collect()).collect());
        let mut loader = pair_loader(shards(), 2).with_shuffle(2, 42).unwrap();
        let batches = take_batches(&mut loader, 18);

        for row in 0..2 {
            let examples = batches.iter().flat_map(|batch| batch[row].clone()).collect::<Vec<_>>();
            let passes = examples.chunks(12).collect::<Vec<_>>();
            assert_eq!(passes.len(), 3);

            // Each pass returns every example of the row once, in another order of the shards and of the examples.
            let expected = (0..24).filter(|example| example / 3 % 2 == row).collect::<Vec<_>>();
            let shard_orders = passes.iter().map(|pass| pass.iter().step_by(3).map(|example| example / 3));
            let mut shard_orders = shard_orders.map(Iterator::collect::<Vec<_>>).collect::<Vec<_>>();
            for pass in &passes {
                let mut pass = pass.to_vec();
                pass.sort();
                assert_eq!(pass, expected);
            }
            shard_orders.sort();
            shard_orders.dedup();
            assert_eq!(shard_orders.len(), 3);
        }

        // Compare the exact order, because another one would change the batches of a resumed run.
        assert_eq!(batches[..3], [[[6, 7], [9, 10]], [[8, 0], [11, 22]], [[1, 2], [21, 23]]]);
        assert_ne!(take_batches(&mut pair_loader(shards(), 2).with_shuffle(2, 43).unwrap(), 18), batches);

        // The setting starts the loader over. Shuffled examples also have another order in each pass over one shard.
        let mut loader = pair_loader(vec![0, 1, 2, 3, 4, 5], 1);
        assert_eq!(take_batches(&mut loader, 4), [[[0, 1]], [[2, 3]], [[4, 5]], [[0, 1]]]);
        let mut loader = loader.with_shuffle(6, 42).unwrap();
        assert_eq!(loader.state().step(), 0);
        let batches = take_batches(&mut loader, 6);
        assert_ne!(batches[..3], batches[3..]);

        assert_eq!(loader.with_shuffle(0, 42).err(), Some(error("a shuffling window must have at least one example")));
    }

    #[test]
    fn test_stream_loader_with_rows() {
        let loader =
            || pair_loader(Shards((0..7).map(|shard| vec![shard; 3]).collect()), 3).with_shuffle(2, 42).unwrap();
        let expected = take_batches(&mut loader(), 8);

        // The contents of a row do not depend on the other rows.
        let mut partial = loader().with_rows([2, 0]).unwrap();
        assert_eq!(partial.rows(), [2, 0]);
        let batches = take_batches(&mut partial, 4);
        assert_eq!(batches, expected[..4].iter().map(|rows| [rows[2].clone(), rows[0].clone()]).collect::<Vec<_>>());

        // A loader keeps the positions of its rows and does not know those of the others.
        let mut partial = partial.with_rows([0]).unwrap();
        assert_eq!(take_batches(&mut partial, 1), [[expected[4][0].clone()]]);
        assert_eq!(partial.with_rows([1]).err(), Some(error("the state of the stream loader does not contain row 1")));
        assert_eq!(loader().with_rows([1, 3]).err(), Some(error("row 3 is out of bounds for batches with 3 rows")));
    }

    #[test]
    fn test_stream_loader_with_worker_count() {
        let loader = |worker_count| {
            pair_loader(Shards((0..7).map(|shard| (10 * shard..10 * shard + shard + 1).collect()).collect()), 3)
                .with_shuffle(4, 42)
                .unwrap()
                .with_worker_count(worker_count)
        };
        let expected = take_batches(&mut loader(1), 20);
        assert_eq!(take_batches(&mut loader(2), 20), expected);
        assert_eq!(take_batches(&mut loader(8), 20), expected);

        // The rows wait for each other, so this only succeeds if each of them has its own thread.
        let barrier = Barrier::new(3);
        let dataset = Integers(3).map(move |integer| {
            barrier.wait();
            Ok(integer)
        });
        let mut loader = pair_loader(dataset, 3).with_worker_count(3).with_prefetch_count(0);
        assert_eq!(take_batches(&mut loader, 2), [[[0, 3], [1, 4], [2, 5]], [[6, 9], [7, 10], [8, 11]]]);
    }

    #[test]
    fn test_stream_loader_with_prefetch_count() {
        for prefetch_count in 0..3 {
            let (sender, receiver) = channel();
            let mut loader = StreamLoader::new(
                Integers(1),
                |_| Ok([1]),
                [1],
                1,
                move |context, _| {
                    sender.send(context.step()).unwrap();
                    Ok(())
                },
            )
            .unwrap()
            .with_prefetch_count(prefetch_count);

            // The caller works on step one while the next batches are loaded.
            take_batches(&mut loader, 2);
            let steps = receiver.iter().take(2 + prefetch_count).collect::<Vec<_>>();
            assert_eq!(steps, (0..2 + prefetch_count as u64).collect::<Vec<_>>());

            // The worker waits at the limit until it is told to stop.
            assert_eq!(loader.pipeline.as_ref().unwrap().limit.state.lock().unwrap().limit, 2 + prefetch_count as u64);
            drop(loader);
            assert_eq!(receiver.iter().next(), None);
        }
    }

    #[test]
    fn test_stream_loader_state() {
        // The rows have between one and four examples, and most of them end with an example that does not fit. The
        // shards end within windows and within rows. The first row also reads an empty shard.
        let loader = |worker_count| {
            let sizes = [7, 4, 0, 9, 5];
            let shards = sizes.iter().enumerate().map(|(shard, size)| (0..*size).map(move |index| 10 * shard + index));
            let measure = |example: &usize| Ok([*example as u64 % 4 + 1]);
            StreamLoader::new(Shards(shards.map(Iterator::collect).collect()), measure, [5], 2, |context, examples| {
                Ok((context.step(), examples))
            })
            .unwrap()
            .with_shuffle(3, 42)
            .unwrap()
            .with_key("version 1")
            .with_worker_count(worker_count)
        };

        let expected = take_batches(&mut loader(2), 30);
        let mut interrupted = loader(2);
        for count in 0..20 {
            // The state ignores the batches that were loaded ahead of time.
            let state = interrupted.state().clone();
            assert_eq!(state.step(), count as u64);

            let mut resumed = loader(1);
            resumed.restore(serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap()).unwrap();
            assert_eq!(take_batches(&mut resumed, 10), expected[count..count + 10]);
            assert_eq!(take_batches(&mut interrupted, 1), expected[count..count + 1]);
        }

        // A shard without an end has no other passes.
        let mut loader = pair_loader(Integers(2), 1).with_shuffle(5, 42).unwrap();
        let expected = take_batches(&mut loader, 12);
        assert!(expected.iter().flatten().flatten().all(|integer| integer % 2 == expected[0][0][0] % 2));
        let mut resumed = pair_loader(Integers(2), 1).with_shuffle(5, 42).unwrap();
        take_batches(&mut resumed, 3);
        resumed.restore(resumed.state().clone()).unwrap();
        assert_eq!(take_batches(&mut resumed, 9), expected[3..]);
    }

    #[test]
    fn test_stream_loader_restore() {
        let loader = |shard_count, row_count| {
            let shards = Shards((0..shard_count).map(|shard| vec![shard, shard]).collect());
            pair_loader(shards, row_count).with_key("version 1")
        };
        let mut restored = loader(4, 2);
        take_batches(&mut restored, 3);
        let state = restored.state().clone();
        let row = json!({ "pass": 1, "shard_index": 0, "position": { "start": 2, "window": 2, "offset": 0 } });
        assert_eq!(
            serde_json::to_value(&state).unwrap(),
            json!({
                "version": 1,
                "step": 3,
                "fingerprint": state.fingerprint,
                "key": "version 1",
                "rows": { "0": row, "1": row },
            }),
        );

        let restore = |state, mut loader: StreamLoader<Vec<usize>>| loader.restore(state).unwrap_err();
        assert_eq!(
            restore(state.clone(), loader(4, 2).with_key("version 2")),
            error("the saved stream loader has the key Some(\"version 1\") but this one has Some(\"version 2\")"),
        );
        assert_eq!(
            restore(StreamLoaderState { version: 2, ..state.clone() }, loader(4, 2)),
            error("version 2 of the stream loader state is not supported"),
        );

        // Every setting that changes the batches also changes the fingerprint.
        let other_settings = error("the saved stream loader has other settings or another number of shards");
        assert_eq!(restore(state.clone(), loader(5, 2)), other_settings);
        assert_eq!(restore(state.clone(), loader(4, 1)), other_settings);
        assert_eq!(restore(state.clone(), loader(4, 2).with_shuffle(1, 0).unwrap()), other_settings);
        let shards = Shards(vec![vec![0]; 4]);
        let other = StreamLoader::new(shards, |_| Ok([1]), [3], 2, |_, examples| Ok(examples)).unwrap();
        assert_eq!(restore(state.clone(), other.with_key("version 1")), other_settings);

        // A failed attempt does not move the loader. A state can have more rows than the loader needs, but not fewer.
        let partial = state.select_rows([1]).unwrap();
        assert_eq!(
            restored.restore(partial.clone()),
            Err(error("the state of the stream loader does not contain row 0")),
        );
        assert_eq!(take_batches(&mut restored, 1), [[[2, 2], [3, 3]]]);
        let mut second_row = loader(4, 2).with_rows([1]).unwrap();
        second_row.restore(state).unwrap();
        assert_eq!(second_row.state(), &partial);
        assert_eq!(take_batches(&mut second_row, 1), [[[3, 3]]]);
    }

    #[test]
    fn test_stream_loader_wait_time() {
        let mut loader = pair_loader(Integers(1), 1);
        assert_eq!(loader.wait_time(), Duration::ZERO);

        let start = Instant::now();
        loader.next().unwrap().unwrap();
        let limit = start.elapsed();
        assert!(loader.wait_time() > Duration::ZERO && loader.wait_time() <= limit);
    }

    #[test]
    fn test_stream_loader_failures() {
        // Two rows of the second batch fail. The later one fails first and the loader still reports the earlier one.
        let (sender, receiver) = channel();
        let (sender, receiver) = (Mutex::new(sender), Mutex::new(receiver));
        let dataset = Integers(3).map(move |integer| match integer {
            6 => {
                receiver.lock().unwrap().recv().unwrap();
                Err(error("first"))
            }
            8 => {
                sender.lock().unwrap().send(()).unwrap();
                Err(error("second"))
            }
            _ => Ok(integer),
        });
        let mut loader = pair_loader(dataset, 3).with_worker_count(3);
        assert_eq!(take_batches(&mut loader, 1), [[[0, 3], [1, 4], [2, 5]]]);
        let source = Box::new(DatasetError::Shard { shard: 0, source: Box::new(error("first")) });
        assert_eq!(source.to_string(), "failed to read shard 0: invalid dataset argument: first");
        assert_eq!(loader.next(), Some(Err(DatasetError::StreamRow { step: 1, row: 0, source })));

        // The loader stops at the failed batch until it returns to an earlier one.
        assert_eq!(loader.next(), None);
        assert_eq!(loader.state().step(), 1);
        let state = pair_loader(Integers(3), 3).state().clone();
        loader.restore(state).unwrap();
        assert_eq!(take_batches(&mut loader, 1), [[[0, 3], [1, 4], [2, 5]]]);

        // One thread loads all rows, so it does not get to the rows after the failure.
        let measure = |integer: &usize| match integer {
            4 => Ok([3]),
            _ => Ok([1]),
        };
        let mut loader = StreamLoader::new(Integers(3), measure, [2], 3, |_, examples| Ok(examples))
            .unwrap()
            .with_worker_count(1);
        let source = Box::new(error("the example uses 3 of a capacity of 2"));
        let source = Box::new(DatasetError::Shard { shard: 1, source });
        assert_eq!(loader.next(), Some(Err(DatasetError::StreamRow { step: 0, row: 1, source })));

        // The functions of the caller can also panic.
        let mut loader = StreamLoader::new(
            Integers(1),
            |_| Ok([1]),
            [1],
            1,
            |context, examples| {
                assert_eq!(context.step(), 0, "collate");
                Ok(examples)
            },
        )
        .unwrap();
        assert!(loader.next().unwrap().is_ok());
        let Some(Err(DatasetError::StreamRow { step: 1, row: 0, source })) = loader.next() else {
            panic!("expected an error for the second batch");
        };
        assert!(matches!(*source, DatasetError::WorkerPanicked { message } if message.contains("collate")));
    }

    #[test]
    fn test_stream_loader_failures_without_examples() {
        // The second row has no examples. The first one skips its empty shard.
        let loader = || pair_loader(Shards(vec![vec![], vec![], vec![7], vec![]]), 2);
        let source = Box::new(error("the shards of the row have no examples that use any of its capacity"));
        assert_eq!(loader().next(), Some(Err(DatasetError::StreamRow { step: 0, row: 1, source: source.clone() })));
        assert_eq!(take_batches(&mut loader().with_rows([0]).unwrap(), 2), [[[7, 7]], [[7, 7]]]);

        // Examples that use nothing would never fill a row.
        let mut loader = StreamLoader::new(vec![1, 2], |_| Ok([0]), [1], 1, |_, examples| Ok(examples)).unwrap();
        assert_eq!(loader.next(), Some(Err(DatasetError::StreamRow { step: 0, row: 0, source })));
    }

    #[test]
    fn test_stream_loader_drop() {
        let read_count = Arc::new(AtomicUsize::new(0));
        let (started_sender, started) = channel();
        let (release, release_receiver) = channel::<()>();
        let (started_sender, release_receiver) = (Mutex::new(started_sender), Mutex::new(release_receiver));
        let dataset = Integers(1).map({
            let read_count = Arc::clone(&read_count);
            move |integer| {
                if integer == 2 {
                    started_sender.lock().unwrap().send(()).unwrap();
                    release_receiver.lock().unwrap().recv().unwrap();
                }
                read_count.fetch_add(1, Ordering::Relaxed);
                Ok(integer)
            }
        });
        let mut loader = pair_loader(dataset, 1);
        loader.next().unwrap().unwrap();
        started.recv().unwrap();

        // The worker is busy with the first example of the second row while the loader is dropped.
        let limit = Arc::clone(&loader.pipeline.as_ref().unwrap().limit);
        thread::scope(|scope| {
            let dropped = scope.spawn(move || drop(loader));
            let state = limit.state.lock().unwrap();
            drop(limit.changed.wait_while(state, |state| !state.is_closed).unwrap());
            assert!(!dropped.is_finished());
            release.send(()).unwrap();
        });

        // The worker finishes its example but does not read the next one.
        assert_eq!(read_count.load(Ordering::Relaxed), 3);
    }
}
