//! Load the batches of a plan on worker threads.
//!
//! A [`DataLoader`] follows a [`BatchPlanner`]. Worker threads load the examples of each row in parallel, and the last
//! one to finish combines them by calling a `collate` function. The loader is an iterator that yields the batches in
//! the order of their steps, while the workers already load the ones that come next.
//!
//! ```text
//! BatchPlanner ──▶ Rows of the Next Steps ──▶ Worker Threads ──▶ Batches in Order ──▶ Training Loop
//!                                             load, collate
//! ```
//!
//! # Example
//!
//! Each row of this batch holds the words of two documents:
//!
//! ```rust
//! use ryft_datasets::{DataLoader, DatasetError, FixedPlanner, Remainder};
//!
//! # fn main() -> Result<(), DatasetError> {
//! let documents = vec!["a short one", "two words", "short", "four words this time", "last"];
//! let planner = FixedPlanner::new(&documents, 2, 2, Remainder::Pad)?;
//! let mut loader = DataLoader::new(documents, planner, |_, documents| Ok(documents.join(" ")))?;
//!
//! let batch = loader.next().transpose()?.unwrap();
//! assert_eq!(batch.plan().rows(), [[0, 1], [2, 3]]);
//! assert_eq!(batch.into_value(), ["a short one two words", "short four words this time"]);
//!
//! // The last batch has a row without examples.
//! let batch = loader.next().transpose()?.unwrap();
//! assert_eq!(batch.into_value(), ["last", ""]);
//! assert!(loader.next().is_none());
//! # Ok(())
//! # }
//! ```
//!
//! # Failures
//!
//! An error takes the place of the batch that it belongs to, after all earlier batches. If several rows of a batch
//! fail, the loader reports the first of them. A panic in the dataset or in `collate` becomes an error as well. The
//! loader then stops and returns [`None`] until [`DataLoader::restore`] moves it to another batch.
//!
//! A failure to load or collate a row is a [`DatasetError::Row`], which names the epoch, the step and the row. If an
//! example could not be loaded, the source of that error is a [`DatasetError::Example`] with the index of the example.
//!
//! # Resuming
//!
//! [`DataLoader::state`] describes the position after the last batch that the caller received. Batches that are loaded
//! ahead of time do not affect it. A new loader for the same data continues from there after [`DataLoader::restore`],
//! with any number of worker threads. Restoring fails if the planner has other settings or if the examples have other
//! sizes. The loader cannot notice other changes of the data. Pass a key that identifies the contents, such as the
//! version of the dataset, to [`DataLoader::with_key`] to detect them too.
//!
//! With the `checkpoints` feature, `ryft-checkpoints` can save a loader along with the rest of the training state.
//!
//! # Random Augmentation
//!
//! The `collate` function can derive random numbers from [`RowContext::random_seed`]. The seed depends on the epoch and
//! the example. The results are therefore the same for any number of worker threads and after resuming.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{iter, mem};

use serde::{Deserialize, Serialize};

use crate::datasets::IndexedDataset;
use crate::errors::DatasetError;
use crate::orders::fingerprint;
use crate::planners::{BatchPlan, BatchPlanner, EpochPlan};

/// Default number of batches that a loader loads ahead of time.
pub(crate) const DEFAULT_PREFETCH_COUNT: usize = 2;

/// Version of the format of [`DataLoaderState`].
const STATE_VERSION: u32 = 1;

/// Value of one training step together with metadata of type `P`.
///
/// The batches of a [`DataLoader`] hold the [`BatchPlan`] that they were loaded from. A stream has no plan, so the
/// batches of a [`StreamLoader`](crate::StreamLoader) hold a [`StreamStep`](crate::StreamStep) instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch<T, P = Arc<BatchPlan>> {
    /// Metadata of the batch.
    metadata: P,

    /// Contents of the batch.
    value: T,
}

impl<T, P> Batch<T, P> {
    /// Pairs `value` with its `metadata`.
    pub(crate) fn new(metadata: P, value: T) -> Self {
        Self { metadata, value }
    }

    /// Returns the metadata of this batch.
    pub fn metadata(&self) -> &P {
        &self.metadata
    }

    /// Returns the contents of this batch.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Returns the contents of this batch without its metadata.
    pub fn into_value(self) -> T {
        self.value
    }

    /// Returns the metadata and the contents of this batch.
    pub fn into_parts(self) -> (P, T) {
        (self.metadata, self.value)
    }
}

impl<T> Batch<T> {
    /// Returns the plan of the whole batch. It also contains the rows that this process did not load.
    pub fn plan(&self) -> &BatchPlan {
        &self.metadata
    }
}

/// Position of a row that a loader passes to its `collate` function along with the examples. `P` is the type of the
/// metadata of the [`Batch`] that the row belongs to.
#[derive(Clone, Debug)]
pub struct RowContext<P = Arc<BatchPlan>> {
    /// Metadata of the batch that the row belongs to.
    metadata: P,

    /// Index of the row within the batch.
    row: usize,
}

impl<P> RowContext<P> {
    /// Creates the context of `row` in the batch with the given `metadata`.
    pub(crate) fn new(metadata: P, row: usize) -> Self {
        Self { metadata, row }
    }

    /// Returns the metadata of the batch that the row belongs to.
    pub(crate) fn metadata(&self) -> &P {
        &self.metadata
    }

    /// Returns the index of the row along the leading dimension of the whole batch.
    pub fn row(&self) -> usize {
        self.row
    }
}

impl RowContext {
    /// Returns the epoch that the row belongs to.
    pub fn epoch(&self) -> u64 {
        self.metadata.epoch()
    }

    /// Returns the step within the epoch.
    pub fn step(&self) -> usize {
        self.metadata.step()
    }

    /// Returns the indices of the examples in the row, in the order in which `collate` receives them.
    pub fn indices(&self) -> &[usize] {
        &self.metadata.rows()[self.row]
    }

    /// Derives a seed for the example at `index` in this epoch. Pass it to any random number generator.
    ///
    /// Use another `seed` for each kind of augmentation, so that their random numbers are unrelated. The result is the
    /// same on every platform. If a [mixture](crate::orders#mixtures) repeats an example within an epoch, each
    /// repetition gets the same seed.
    pub fn random_seed(&self, seed: u64, index: usize) -> u64 {
        fingerprint([seed, self.epoch(), index as u64])
    }

    /// Adds the position of this row to `source`.
    pub(crate) fn error(&self, source: DatasetError) -> DatasetError {
        DatasetError::Row { epoch: self.epoch(), step: self.step(), row: self.row, source: Box::new(source) }
    }
}

/// Position from which a [`DataLoader`] continues, along with what identifies its batches.
///
/// Get it from [`DataLoader::state`], save it with any `serde` format, and pass it to [`DataLoader::restore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataLoaderState {
    /// Version of this format.
    version: u32,

    /// Epoch of the next batch.
    epoch: u64,

    /// Step of the next batch within its epoch.
    step: usize,

    /// Fingerprint of the planner.
    fingerprint: u64,

    /// Key that the caller chose for the contents of the dataset.
    key: Option<String>,
}

impl DataLoaderState {
    /// Returns the epoch of the next batch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the step of the next batch within its epoch.
    pub fn step(&self) -> usize {
        self.step
    }
}

/// Iterator that loads the batches of a [`BatchPlanner`] on worker threads and yields them in order.
///
/// The type `B` is what the `collate` function returns for one row. A [`Batch`] holds one value of this type for each
/// row that the loader loads. Refer to the [module documentation](self) for an example and for more information on
/// failures and resuming.
///
/// # Threads
///
/// The first call of [`next`](Iterator::next) starts the threads. Dropping the loader cancels the work that has not
/// started yet and waits for calls of the dataset, the planner, and `collate` that are in progress. A separate thread
/// computes the plan of each epoch while the workers load the previous one.
///
/// [`Self::wait_time`] tells whether the workers keep up with the training loop. If it grows by a noticeable part of
/// each step, try more workers or more prefetched batches.
pub struct DataLoader<B> {
    /// Source of the plans and rows.
    source: Arc<dyn RowSource<B>>,

    /// Number of rows in the whole batch.
    row_count: usize,

    /// Indices of the rows to load.
    rows: Vec<usize>,

    /// Number of epochs after which this loader ends.
    epoch_count: u64,

    /// Number of worker threads.
    worker_count: usize,

    /// Number of batches that are loaded ahead of time.
    prefetch_count: usize,

    /// Position after the last batch that the caller received.
    state: DataLoaderState,

    /// Total time that callers spent waiting for batches.
    wait_time: Duration,

    /// Whether loading a batch failed since the last call of [`Self::restore`].
    has_failed: bool,

    /// Threads and unfinished batches, or [`None`] while nothing is being loaded.
    pipeline: Option<Pipeline<B>>,
}

impl<B: 'static + Send> DataLoader<B> {
    /// Creates a loader for the batches that `planner` forms from the examples of `dataset`. It loads all rows of one
    /// epoch by default.
    ///
    /// `collate` receives the examples of one row and combines them into a value, which usually consists of arrays with
    /// a fixed shape. A row without examples results from [`Remainder::Pad`](crate::Remainder::Pad), and `collate`
    /// returns only padding for it. Pass an [`Arc`] of a dataset or of a planner to keep using the original.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `planner` was created for another number of examples.
    pub fn new<
        D: 'static + IndexedDataset,
        P: 'static + BatchPlanner,
        F: 'static + Send + Sync + Fn(&RowContext, Vec<D::Example>) -> Result<B, DatasetError>,
    >(
        dataset: D,
        planner: P,
        collate: F,
    ) -> Result<Self, DatasetError> {
        if planner.example_count() != dataset.len() {
            return Err(DatasetError::InvalidArgument {
                message: format!(
                    "the planner is for {} examples but the dataset has {}",
                    planner.example_count(),
                    dataset.len(),
                ),
            });
        }

        let row_count = planner.row_count();
        let fingerprint = planner.fingerprint();
        Ok(Self {
            source: Arc::new(IndexedRowSource { dataset, planner, collate }),
            row_count,
            rows: (0..row_count).collect(),
            epoch_count: 1,
            worker_count: thread::available_parallelism().map_or(1, NonZeroUsize::get),
            prefetch_count: DEFAULT_PREFETCH_COUNT,
            state: DataLoaderState { version: STATE_VERSION, epoch: 0, step: 0, fingerprint, key: None },
            wait_time: Duration::ZERO,
            has_failed: false,
            pipeline: None,
        })
    }

    /// Loads only the rows with the given indices. The batches hold them in the same order.
    ///
    /// Use this to load a part of each batch on every process of a distributed run. The plans still cover all rows.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if an index is not smaller than the number of rows in a batch.
    pub fn with_rows<I: IntoIterator<Item = usize>>(mut self, rows: I) -> Result<Self, DatasetError> {
        let rows = rows.into_iter().collect::<Vec<_>>();
        if let Some(row) = rows.iter().find(|row| **row >= self.row_count) {
            return Err(DatasetError::InvalidArgument {
                message: format!("row {row} is out of bounds for batches with {} rows", self.row_count),
            });
        }

        self.rows = rows;
        self.pipeline = None;
        Ok(self)
    }

    /// Ends after `epoch_count` epochs, including those before a restored state. The default is one. Pass [`u64::MAX`]
    /// to continue until the caller stops.
    pub fn with_epoch_count(mut self, epoch_count: u64) -> Self {
        self.epoch_count = epoch_count;
        self.pipeline = None;
        self
    }

    /// Uses `worker_count` threads to load and collate the examples. The default is the number of available processors.
    /// More threads can help if they mostly wait for files. The value zero has the same effect as one.
    pub fn with_worker_count(mut self, worker_count: usize) -> Self {
        self.worker_count = worker_count.max(1);
        self.pipeline = None;
        self
    }

    /// Loads `prefetch_count` batches ahead of the one that the caller waits for or works on. The default is two. This
    /// number bounds the host memory that the loader uses. With zero, loading starts when the caller asks for a batch.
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
    pub fn state(&self) -> &DataLoaderState {
        &self.state
    }

    /// Returns the total time that calls of [`next`](Iterator::next) took, which includes planning the first epoch.
    pub fn wait_time(&self) -> Duration {
        self.wait_time
    }

    /// Continues from `state` and drops the batches that were loaded ahead of time. This also works after a failure.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `state` comes from a loader with a different planner or key.
    /// This loader then stays at its current position.
    pub fn restore(&mut self, state: DataLoaderState) -> Result<(), DatasetError> {
        if state.version != STATE_VERSION {
            return Err(DatasetError::InvalidArgument {
                message: format!("version {} of the data loader state is not supported", state.version),
            });
        }

        if state.key != self.state.key {
            return Err(DatasetError::InvalidArgument {
                message: format!(
                    "the saved data loader has the key {:?} but this one has {:?}",
                    state.key, self.state.key,
                ),
            });
        }

        if state.fingerprint != self.state.fingerprint {
            return Err(DatasetError::InvalidArgument {
                message: "the saved data loader has a planner with other settings or other examples".to_string(),
            });
        }

        self.state = state;
        self.pipeline = None;
        self.has_failed = false;

        Ok(())
    }

    /// Returns whether the caller received the last batch of the last epoch.
    pub(crate) fn is_finished(&self) -> bool {
        self.state.epoch >= self.epoch_count
    }

    /// Starts the threads unless they are running, and returns the pipeline that they belong to.
    pub(crate) fn start(&mut self) -> Result<&mut Pipeline<B>, DatasetError> {
        if self.pipeline.is_none() {
            self.pipeline = Some(Pipeline::new(self)?);
        }
        Ok(self.pipeline.as_mut().unwrap())
    }

    /// Returns the next batch and starts to load the ones after it. Returns [`None`] after the last epoch.
    fn load(&mut self) -> Result<Option<Batch<Vec<B>>>, DatasetError> {
        if self.is_finished() {
            return Ok(None);
        }

        let prefetch_count = self.prefetch_count;
        let pipeline = self.start()?;
        if pipeline.batches.is_empty() {
            pipeline.schedule(true);
        }

        let Some(batch) = pipeline.batches.pop_front() else { return Ok(None) };
        let batch = batch?;
        while pipeline.batches.len() < prefetch_count && pipeline.schedule(false) {}

        let is_last = batch.is_last;
        let batch = batch.wait()?;
        let plan = batch.plan();
        (self.state.epoch, self.state.step) =
            if is_last { (plan.epoch() + 1, 0) } else { (plan.epoch(), plan.step() + 1) };
        Ok(Some(batch))
    }
}

impl<B: 'static + Send> Iterator for DataLoader<B> {
    type Item = Result<Batch<Vec<B>>, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.has_failed {
            return None;
        }

        let start = Instant::now();
        let batch = self.load();
        self.wait_time += start.elapsed();

        // Stop the threads as soon as they have nothing left to do.
        self.has_failed = batch.is_err();
        if !matches!(batch, Ok(Some(_))) {
            self.pipeline = None;
        }

        batch.transpose()
    }
}

/// Plans and rows of a [`DataLoader`]. This trait hides the types of the dataset, its examples and the planner.
trait RowSource<B>: Send + Sync {
    /// Returns the plan for `epoch`.
    fn plan(&self, epoch: u64) -> Result<Box<dyn EpochPlan>, DatasetError>;

    /// Returns the jobs that load the examples of the row that `context` describes. The last one to finish collates
    /// them and sends the result to `sender` together with `position`.
    fn jobs(
        self: Arc<Self>,
        context: RowContext,
        position: usize,
        sender: Sender<(usize, Result<B, DatasetError>)>,
    ) -> Vec<Job>;
}

/// [`RowSource`] that loads the examples of an [`IndexedDataset`].
struct IndexedRowSource<D, P, F> {
    /// Dataset that contains the examples.
    dataset: D,

    /// Planner that assigns the examples to rows.
    planner: P,

    /// Function that combines the examples of a row.
    collate: F,
}

impl<
    B: 'static + Send,
    D: 'static + IndexedDataset,
    P: 'static + BatchPlanner,
    F: 'static + Send + Sync + Fn(&RowContext, Vec<D::Example>) -> Result<B, DatasetError>,
> RowSource<B> for IndexedRowSource<D, P, F>
{
    fn plan(&self, epoch: u64) -> Result<Box<dyn EpochPlan>, DatasetError> {
        Ok(Box::new(self.planner.plan(epoch)?))
    }

    fn jobs(
        self: Arc<Self>,
        context: RowContext,
        position: usize,
        sender: Sender<(usize, Result<B, DatasetError>)>,
    ) -> Vec<Job> {
        // A row without examples still needs one job that calls `collate`.
        let job_count = context.indices().len().max(1);
        let examples = context.indices().iter().map(|_| None).collect();
        let row = Arc::new(PendingRow { context, examples: Mutex::new(examples) });
        (0..job_count)
            .map(|example| {
                let (source, row, sender) = (Arc::clone(&self), Arc::clone(&row), sender.clone());
                Box::new(move || {
                    if let Some(index) = row.context.indices().get(example) {
                        let result = catch_panic(|| source.dataset.get(*index))
                            .map_err(|error| DatasetError::Example { index: *index, source: Box::new(error) });
                        row.examples.lock().expect("a data loader worker panicked")[example] = Some(result);
                    }

                    // Only the job that finishes last gets the row back.
                    let Some(PendingRow { context, examples }) = Arc::into_inner(row) else { return };
                    let examples = examples.into_inner().expect("a data loader worker panicked");

                    // Closing the queue drops waiting jobs, so their examples can be missing.
                    let Some(examples) = examples.into_iter().collect::<Option<Result<Vec<_>, _>>>() else { return };
                    let result = examples
                        .and_then(|examples| catch_panic(|| (source.collate)(&context, examples)))
                        .map_err(|error| context.error(error));

                    if sender.send((position, result)).is_err() {
                        // The loader was dropped or restored, so nobody needs the row anymore.
                    }
                }) as Job
            })
            .collect()
    }
}

/// Row whose examples are being loaded. Each job of the row holds a reference to it.
struct PendingRow<E> {
    /// Position of the row.
    context: RowContext,

    /// Results for the examples that have been loaded so far.
    examples: Mutex<Vec<Option<Result<E, DatasetError>>>>,
}

/// Batch whose rows are being loaded.
struct PendingBatch<B> {
    /// Plan of the whole batch.
    plan: Arc<BatchPlan>,

    /// Whether this is the last batch of its epoch.
    is_last: bool,

    /// Number of rows that are being loaded.
    row_count: usize,

    /// Receives each row together with its position in the batch. The jobs of the rows hold the senders.
    receiver: Receiver<(usize, Result<B, DatasetError>)>,
}

impl<B> PendingBatch<B> {
    /// Waits for all rows of this batch. Returns the error of the first row that failed, if any.
    fn wait(self) -> Result<Batch<Vec<B>>, DatasetError> {
        let mut rows = iter::repeat_with(|| None).take(self.row_count).collect::<Vec<_>>();
        for (position, row) in self.receiver {
            rows[position] = Some(row);
        }

        // A row can only be missing if the queue was closed, in which case nobody receives this error.
        let canceled = || Err(DatasetError::InvalidArgument { message: "the data loader was stopped".to_string() });
        let rows = rows.into_iter().map(|row| row.unwrap_or_else(canceled)).collect::<Result<_, _>>()?;
        Ok(Batch::new(self.plan, rows))
    }
}

/// Threads of a running [`DataLoader`] and the batches that they work on. Dropping it stops the threads.
pub(crate) struct Pipeline<B> {
    /// Source of the plans and rows.
    source: Arc<dyn RowSource<B>>,

    /// Number of rows in the whole batch.
    row_count: usize,

    /// Indices of the rows to load.
    rows: Vec<usize>,

    /// Number of epochs after which there are no more batches.
    epoch_count: u64,

    /// Epoch of the next batch to schedule.
    epoch: u64,

    /// Step of the next batch to schedule.
    step: usize,

    /// Plan of the current epoch, once it is needed.
    plan: Option<Box<dyn EpochPlan>>,

    /// Thread that computes the plan of the epoch after `plan`, or of the current epoch if there is no `plan`.
    next_plan: Option<JoinHandle<Result<Box<dyn EpochPlan>, DatasetError>>>,

    /// Scheduled batches in the order of their steps. An error can only be the last element.
    batches: VecDeque<Result<PendingBatch<B>, DatasetError>>,

    /// Jobs that no worker has started yet.
    queue: Arc<JobQueue>,

    /// Worker threads.
    workers: Vec<JoinHandle<()>>,
}

impl<B: 'static + Send> Pipeline<B> {
    /// Starts the worker threads of `loader`.
    fn new(loader: &DataLoader<B>) -> Result<Self, DatasetError> {
        let mut pipeline = Self {
            source: Arc::clone(&loader.source),
            row_count: loader.row_count,
            rows: loader.rows.clone(),
            epoch_count: loader.epoch_count,
            epoch: loader.state.epoch,
            step: loader.state.step,
            plan: None,
            next_plan: None,
            batches: VecDeque::new(),
            queue: Arc::new(JobQueue::default()),
            workers: Vec::with_capacity(loader.worker_count),
        };

        for _ in 0..loader.worker_count {
            let queue = Arc::clone(&pipeline.queue);
            pipeline.workers.push(spawn("ryft-data-loader", move || queue.run())?);
        }

        Ok(pipeline)
    }

    /// Returns the queue of the jobs. Closing it makes a thread that waits for a batch return early.
    #[cfg(feature = "xla")]
    pub(crate) fn queue(&self) -> &Arc<JobQueue> {
        &self.queue
    }

    /// Hands the next batch to the workers and returns whether there may be more. Unless `wait` is set, this function
    /// returns `false` instead of waiting for the plan of an epoch.
    fn schedule(&mut self, wait: bool) -> bool {
        let has_failed = self.batches.back().is_some_and(Result::is_err);
        if has_failed || self.epoch >= self.epoch_count {
            return false;
        }

        match self.next_batch(wait) {
            Ok(Some(batch)) => self.batches.push_back(Ok(batch)),
            Ok(None) => return false,
            Err(error) => self.batches.push_back(Err(error)),
        }

        true
    }

    /// Implements [`Self::schedule`]. Returns [`None`] if the plan of the epoch is not ready and `wait` is not set.
    fn next_batch(&mut self, wait: bool) -> Result<Option<PendingBatch<B>>, DatasetError> {
        if self.plan.is_none() {
            if self.next_plan.is_none() {
                self.next_plan = Some(self.spawn_planner(self.epoch)?);
            }

            let Some(planner) = self.next_plan.take_if(|planner| wait || planner.is_finished()) else {
                return Ok(None);
            };

            let plan = planner.join().unwrap_or_else(|payload| Err(DatasetError::from_worker_panic(payload)))?;
            if plan.step_count() == 0 {
                return Err(DatasetError::InvalidArgument {
                    message: format!("epoch {} has no batches because it has too few examples", self.epoch),
                });
            }

            self.plan = Some(plan);
            if self.epoch + 1 < self.epoch_count {
                self.next_plan = Some(self.spawn_planner(self.epoch + 1)?);
            }
        }

        let plan = self.plan.as_ref().unwrap();
        let step_count = plan.step_count();

        let batch = plan.batch(self.step).ok_or_else(|| DatasetError::InvalidArgument {
            message: format!("step {} is out of bounds for an epoch with {} steps", self.step, step_count),
        })?;

        if batch.rows().len() != self.row_count {
            return Err(DatasetError::InvalidArgument {
                message: format!("the plan has {} rows instead of {}", batch.rows().len(), self.row_count),
            });
        }

        let is_last = self.step + 1 == step_count;
        if is_last {
            self.epoch += 1;
            self.step = 0;
            self.plan = None;
        } else {
            self.step += 1;
        }

        let plan = Arc::new(batch);
        let (sender, receiver) = channel();
        for (position, row) in self.rows.iter().enumerate() {
            let context = RowContext::new(Arc::clone(&plan), *row);
            self.queue.push(Arc::clone(&self.source).jobs(context, position, sender.clone()));
        }

        Ok(Some(PendingBatch { plan, is_last, row_count: self.rows.len(), receiver }))
    }

    /// Starts a thread that computes the plan for `epoch`.
    fn spawn_planner(&self, epoch: u64) -> Result<JoinHandle<Result<Box<dyn EpochPlan>, DatasetError>>, DatasetError> {
        let source = Arc::clone(&self.source);
        spawn("ryft-data-planner", move || source.plan(epoch))
    }
}

impl<B> Drop for Pipeline<B> {
    fn drop(&mut self) {
        self.queue.close();
        for worker in self.workers.drain(..) {
            worker.join().expect("a data loader worker panicked");
        }

        if let Some(planner) = self.next_plan.take() {
            // Nobody needs the plan anymore, so it does not matter whether computing it failed.
            drop(planner.join());
        }
    }
}

/// Work of a data loader thread. It must not panic.
type Job = Box<dyn FnOnce() + Send>;

/// Queue from which the worker threads of a [`Pipeline`] take their jobs.
#[derive(Default)]
pub(crate) struct JobQueue {
    /// Waiting jobs.
    state: Mutex<JobQueueState>,

    /// Wakes the workers when a job arrives or the queue is closed.
    changed: Condvar,
}

/// State that is shared between the users of a [`JobQueue`].
#[derive(Default)]
struct JobQueueState {
    /// Jobs that no worker has started yet.
    jobs: VecDeque<Job>,

    /// Whether the workers should stop.
    is_closed: bool,
}

impl JobQueue {
    /// Adds `jobs` to the end of this queue. Drops them if the queue is closed.
    fn push(&self, jobs: Vec<Job>) {
        let mut state = self.state.lock().expect("a data loader worker panicked");
        if !state.is_closed {
            state.jobs.extend(jobs);
            self.changed.notify_all();
        }
    }

    /// Runs jobs until this queue is closed.
    fn run(&self) {
        loop {
            let state = self.state.lock().expect("a data loader worker panicked");
            let mut state = self
                .changed
                .wait_while(state, |state| state.jobs.is_empty() && !state.is_closed)
                .expect("a data loader worker panicked");
            let Some(job) = state.jobs.pop_front() else { return };

            // Release the lock so that other workers can take jobs in the meantime.
            drop(state);
            job();
        }
    }

    /// Drops all jobs that have not started and makes the workers stop once they finish their current one.
    pub(crate) fn close(&self) {
        let mut state = self.state.lock().expect("a data loader worker panicked");
        state.is_closed = true;
        let jobs = mem::take(&mut state.jobs);

        // Release the lock before dropping the jobs, which can run destructors of the caller.
        drop(state);
        self.changed.notify_all();
        drop(jobs);
    }
}

/// Calls `function` and converts a panic to an error. A failure ends the loader, so nothing observes a value that the
/// panic left in an inconsistent state.
pub(crate) fn catch_panic<T>(function: impl FnOnce() -> Result<T, DatasetError>) -> Result<T, DatasetError> {
    catch_unwind(AssertUnwindSafe(function)).unwrap_or_else(|payload| Err(DatasetError::from_worker_panic(payload)))
}

/// Starts a thread with the given `name`, which debuggers and profilers display.
pub(crate) fn spawn<T: 'static + Send>(
    name: &str,
    function: impl 'static + Send + FnOnce() -> T,
) -> Result<JoinHandle<T>, DatasetError> {
    thread::Builder::new().name(name.to_string()).spawn(function).map_err(DatasetError::custom)
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pretty_assertions::assert_eq;

    use crate::datasets::Dataset;
    use crate::orders::{MixtureComponent, Order};
    use crate::planners::{ExampleSize, FixedPlanner, PackedPlanner, RecordedPlanner, Remainder};
    use crate::statistics::ExampleStatistics;

    use super::*;

    /// Returns a loader with one example per row whose rows consist of the indices of their examples.
    fn index_loader(example_count: usize, row_count: usize) -> DataLoader<Vec<usize>> {
        let examples = (0..example_count).collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 1, row_count, Remainder::Pad).unwrap();
        DataLoader::new(examples, planner, |_, examples| Ok(examples)).unwrap()
    }

    /// Returns the epoch, the step, and the rows of the remaining batches.
    fn collect_batches<B: 'static + Send>(loader: &mut DataLoader<B>) -> Vec<(u64, usize, Vec<B>)> {
        loader
            .map(|batch| {
                let batch = batch.unwrap();
                (batch.plan().epoch(), batch.plan().step(), batch.into_value())
            })
            .collect()
    }

    #[test]
    fn test_row_context() {
        let plan = Arc::new(BatchPlan::new(2, 3, vec![vec![4], vec![5, 6]]));
        let context = RowContext::new(plan, 1);
        assert_eq!((context.epoch(), context.step(), context.row()), (2, 3, 1));
        assert_eq!(context.indices(), [5, 6]);
        assert_eq!(
            context.error(DatasetError::WorkerPanicked { message: "unknown token".to_string() }).to_string(),
            "failed to prepare row 1 at step 3 of epoch 2: dataset worker panicked: unknown token",
        );
    }

    #[test]
    fn test_row_context_random_seed() {
        let context = |epoch, step| RowContext::new(Arc::new(BatchPlan::new(epoch, step, vec![vec![5]])), 0);

        // Compare the exact result, because another one would change the augmentation of a resumed run.
        let random_seed = context(2, 3).random_seed(42, 5);
        assert_eq!(random_seed, 0x2b768a56a60ccab3);

        // The seed depends on the epoch and the example but not on the position within the epoch.
        assert_eq!(context(2, 4).random_seed(42, 5), random_seed);
        assert_ne!(context(3, 3).random_seed(42, 5), random_seed);
        assert_ne!(context(2, 3).random_seed(43, 5), random_seed);
        assert_ne!(context(2, 3).random_seed(42, 6), random_seed);
    }

    #[test]
    fn test_data_loader_new() {
        // One worker for each row would suffice if the examples of a row were loaded one after another. Each example
        // waits for the other one, so this only succeeds if two workers share a row.
        let barrier = Barrier::new(2);
        let examples = vec![1, 2, 3, 4];
        let planner = FixedPlanner::new(&examples, 2, 1, Remainder::Pad).unwrap();
        let examples = examples.map(move |example| {
            barrier.wait();
            Ok(example)
        });
        let mut loader = DataLoader::new(examples, planner, |context, examples| Ok((context.row(), examples)))
            .unwrap()
            .with_worker_count(2)
            .with_prefetch_count(0);
        assert_eq!((loader.row_count(), loader.rows()), (1, [0].as_slice()));
        assert_eq!(collect_batches(&mut loader), [(0, 0, vec![(0, vec![1, 2])]), (0, 1, vec![(0, vec![3, 4])])]);

        let planner = FixedPlanner::new(&vec![1, 2], 1, 1, Remainder::Pad).unwrap();
        assert_eq!(
            DataLoader::new(vec![1, 2, 3], planner, |_, examples| Ok(examples)).err(),
            Some(DatasetError::InvalidArgument {
                message: "the planner is for 2 examples but the dataset has 3".to_string(),
            }),
        );
    }

    #[test]
    fn test_data_loader_with_rows() {
        let mut loader = index_loader(5, 3).with_rows([2, 0]).unwrap();
        assert_eq!(loader.rows(), [2, 0]);
        let batch = loader.next().unwrap().unwrap();
        assert_eq!(batch.plan().rows(), [[0], [1], [2]]);
        assert_eq!(batch.value(), &[[2], [0]]);
        assert_eq!(loader.next().unwrap().unwrap().into_value(), [vec![], vec![3]]);

        assert_eq!(
            index_loader(5, 3).with_rows([1, 3]).err(),
            Some(DatasetError::InvalidArgument {
                message: "row 3 is out of bounds for batches with 3 rows".to_string(),
            }),
        );
    }

    #[test]
    fn test_data_loader_with_epoch_count() {
        let mut loader = index_loader(3, 2).with_epoch_count(2);
        let epoch = [vec![vec![0], vec![1]], vec![vec![2], vec![]]];
        let expected = (0..2)
            .flat_map(|index| [(index, 0, epoch[0].clone()), (index, 1, epoch[1].clone())])
            .collect::<Vec<_>>();
        assert_eq!(collect_batches(&mut loader), expected);
        assert!(loader.next().is_none());

        // A loader at its end can continue with more epochs.
        let mut loader = loader.with_epoch_count(3);
        assert_eq!(collect_batches(&mut loader), [(2, 0, epoch[0].clone()), (2, 1, epoch[1].clone())]);

        // Without this error, a loader without an end would search for a batch forever.
        let planner = FixedPlanner::new(&vec![1], 1, 2, Remainder::Drop).unwrap();
        let mut loader = DataLoader::new(vec![1], planner, |_, examples| Ok(examples)).unwrap();
        assert_eq!(
            loader.next(),
            Some(Err(DatasetError::InvalidArgument {
                message: "epoch 0 has no batches because it has too few examples".to_string(),
            })),
        );
    }

    #[test]
    fn test_data_loader_with_prefetch_count() {
        for prefetch_count in 0..3 {
            let started = Arc::new(Mutex::new(Vec::new()));
            let examples = (0..5).collect::<Vec<_>>();
            let planner = FixedPlanner::new(&examples, 1, 1, Remainder::Pad).unwrap();
            let mut loader = DataLoader::new(examples, planner, {
                let started = Arc::clone(&started);
                move |context, _| {
                    started.lock().unwrap().push(context.step());
                    Ok(())
                }
            })
            .unwrap()
            .with_worker_count(1)
            .with_prefetch_count(prefetch_count);

            // The caller works on step one while the next batches are loaded.
            loader.next().unwrap().unwrap();
            loader.next().unwrap().unwrap();
            let pipeline = loader.pipeline.as_mut().unwrap();
            for batch in mem::take(&mut pipeline.batches) {
                batch.unwrap().wait().unwrap();
            }
            assert_eq!(*started.lock().unwrap(), (0..2 + prefetch_count).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_data_loader_order() {
        // Every row waits for the next one, so the rows of both batches finish in reverse order.
        let (senders, receivers) = (0..4).map(|_| channel::<()>()).unzip::<_, _, Vec<_>, Vec<_>>();
        let (senders, receivers) = (Mutex::new(senders), receivers.into_iter().map(Mutex::new).collect::<Vec<_>>());
        let finished = Arc::new(Mutex::new(Vec::new()));
        let examples = (0..4).collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let mut loader = DataLoader::new(examples, planner, {
            let finished = Arc::clone(&finished);
            move |_, examples| {
                let index = examples[0];
                if index < 3 {
                    receivers[index].lock().unwrap().recv().unwrap();
                }
                finished.lock().unwrap().push(index);
                if index > 0 {
                    senders.lock().unwrap()[index - 1].send(()).unwrap();
                }
                Ok(index)
            }
        })
        .unwrap()
        .with_worker_count(4)
        .with_prefetch_count(1);
        assert_eq!(collect_batches(&mut loader), [(0, 0, vec![0, 1]), (0, 1, vec![2, 3])]);
        assert_eq!(*finished.lock().unwrap(), [3, 2, 1, 0]);
    }

    #[test]
    fn test_data_loader_state() {
        let sizes = ExampleStatistics::new([5, 4, 3, 3, 2, 1, 6, 2].map(|count| ExampleSize::new([count], count)));
        let loader = |worker_count| {
            let planner = PackedPlanner::new(sizes.clone(), [8], 2, Remainder::Pad)
                .unwrap()
                .with_order(Order::Shuffled { seed: 42 })
                .with_window_step_count(1);
            DataLoader::new((0..8).collect::<Vec<_>>(), planner, |context, examples: Vec<usize>| {
                let seeds = examples.iter().map(|index| context.random_seed(7, *index)).collect::<Vec<_>>();
                Ok((examples, seeds))
            })
            .unwrap()
            .with_key("version 1")
            .with_epoch_count(3)
            .with_worker_count(worker_count)
        };

        let expected = collect_batches(&mut loader(3));
        assert_eq!(expected.last().unwrap().0, 2);
        for count in 0..=expected.len() {
            let mut interrupted = loader(2);
            assert_eq!(interrupted.by_ref().take(count).filter(Result::is_ok).count(), count);

            // The state describes the next batch, and the one after an epoch is the first batch of the next epoch.
            let state = interrupted.state().clone();
            let (epoch, step) = expected.get(count).map_or((3, 0), |batch| (batch.0, batch.1));
            assert_eq!((state.epoch(), state.step()), (epoch, step));

            // Restore another loader from a serialized state and restore the same one in place after it moved on.
            let mut resumed = loader(1);
            resumed.restore(serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap()).unwrap();
            assert_eq!(collect_batches(&mut resumed), expected[count..]);
            interrupted.next();
            interrupted.restore(state).unwrap();
            assert_eq!(collect_batches(&mut interrupted), expected[count..]);
        }
    }

    #[test]
    fn test_data_loader_state_mixed() {
        // The passes over the two datasets end at different steps, some of which are in the middle of an epoch.
        let loader = || {
            let examples = (0..8).collect::<Vec<_>>();
            let components = Arc::new([
                MixtureComponent::new(&examples[..3], 2, Order::Shuffled { seed: 1 }),
                MixtureComponent::new(&examples[3..], 1, Order::Shuffled { seed: 2 }),
            ]);
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Drop)
                .unwrap()
                .with_order(Order::Mixed { components, epoch_length: 10 });
            DataLoader::new(examples, planner, |_, examples| Ok(examples[0])).unwrap().with_epoch_count(3)
        };

        let expected = collect_batches(&mut loader());
        assert_eq!(expected.len(), 15);
        assert_eq!(expected.iter().flat_map(|(_, _, rows)| rows).filter(|index| **index < 3).count(), 20);
        for count in 0..expected.len() {
            let mut interrupted = loader();
            assert_eq!(interrupted.by_ref().take(count).filter(Result::is_ok).count(), count);
            let mut resumed = loader();
            resumed.restore(interrupted.state().clone()).unwrap();
            assert_eq!(collect_batches(&mut resumed), expected[count..]);
        }
    }

    #[test]
    fn test_data_loader_restore() {
        let mut loader = index_loader(4, 2).with_key("version 1");
        loader.next().unwrap().unwrap();
        let state = loader.state().clone();
        let serialized = serde_json::to_string(&state).unwrap();
        assert_eq!(
            serialized,
            format!(r#"{{"version":1,"epoch":0,"step":1,"fingerprint":{},"key":"version 1"}}"#, state.fingerprint),
        );

        let error = |state, mut loader: DataLoader<Vec<usize>>| loader.restore(state).unwrap_err().to_string();
        assert_eq!(
            error(state.clone(), index_loader(4, 2)),
            "invalid dataset argument: the saved data loader has the key Some(\"version 1\") but this one has None",
        );
        assert_eq!(
            error(state.clone(), index_loader(6, 2).with_key("version 1")),
            "invalid dataset argument: the saved data loader has a planner with other settings or other examples",
        );
        assert_eq!(
            error(DataLoaderState { version: 2, ..state.clone() }, index_loader(4, 2).with_key("version 1")),
            "invalid dataset argument: version 2 of the data loader state is not supported",
        );

        // A failed attempt does not move the loader.
        assert!(loader.restore(DataLoaderState { key: None, step: 0, ..state.clone() }).is_err());
        assert_eq!(collect_batches(&mut loader), [(0, 1, vec![vec![2], vec![3]])]);

        // A state with a matching fingerprint can only point past the end of an epoch if it was modified.
        loader.restore(DataLoaderState { step: 2, ..state }).unwrap();
        assert_eq!(
            loader.next().unwrap().unwrap_err().to_string(),
            "invalid dataset argument: step 2 is out of bounds for an epoch with 2 steps",
        );
    }

    #[test]
    fn test_data_loader_wait_time() {
        let mut loader = index_loader(4, 2);
        assert_eq!(loader.wait_time(), Duration::ZERO);

        let start = Instant::now();
        loader.next().unwrap().unwrap();
        let limit = start.elapsed();
        let wait_time = loader.wait_time();
        assert!(wait_time > Duration::ZERO && wait_time <= limit);

        loader.next().unwrap().unwrap();
        assert!(loader.wait_time() > wait_time);
    }

    #[test]
    fn test_data_loader_failures() {
        // Two rows of the second batch fail. The later one fails first and the loader still reports the earlier one.
        let (sender, receiver) = channel();
        let (sender, receiver) = (Mutex::new(sender), Mutex::new(receiver));
        let examples = (0..6).collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let examples = examples.map(move |index| match index {
            2 => {
                receiver.lock().unwrap().recv().unwrap();
                Err(DatasetError::WorkerPanicked { message: "first".to_string() })
            }
            3 => {
                sender.lock().unwrap().send(()).unwrap();
                Err(DatasetError::WorkerPanicked { message: "second".to_string() })
            }
            _ => Ok(index),
        });
        let mut loader =
            DataLoader::new(examples, planner, |_, examples| Ok(examples[0])).unwrap().with_worker_count(2);
        assert_eq!(loader.next().unwrap().unwrap().into_value(), [0, 1]);
        let source = Box::new(DatasetError::WorkerPanicked { message: "first".to_string() });
        let source = Box::new(DatasetError::Example { index: 2, source });
        assert_eq!(loader.next(), Some(Err(DatasetError::Row { epoch: 0, step: 1, row: 0, source })));

        // The loader stops at the failed batch. Restoring its state skips to any other one.
        assert!(loader.next().is_none());
        assert_eq!((loader.state().epoch(), loader.state().step()), (0, 1));
        let state = DataLoaderState { step: 2, ..loader.state().clone() };
        loader.restore(state).unwrap();
        assert_eq!(collect_batches(&mut loader), [(0, 2, vec![4, 5])]);

        // The error of `collate` names the row. There is no plan for the epoch after the recorded one.
        let batches = [BatchPlan::new(0, 0, vec![vec![0], vec![1]])];
        let planner = RecordedPlanner::new(&vec![1, 2], batches).unwrap();
        let mut loader = DataLoader::new(vec![1, 2], planner.clone(), |context, _| match context.row() {
            0 => Ok(()),
            _ => Err(DatasetError::WorkerPanicked { message: "collate".to_string() }),
        })
        .unwrap();
        let source = Box::new(DatasetError::WorkerPanicked { message: "collate".to_string() });
        assert_eq!(loader.next(), Some(Err(DatasetError::Row { epoch: 0, step: 0, row: 1, source })));
        let error = planner.plan(1).err();
        assert!(error.is_some());
        let mut loader =
            DataLoader::new(vec![1, 2], planner, |_, examples| Ok(examples)).unwrap().with_epoch_count(u64::MAX);
        assert!(loader.next().unwrap().is_ok());
        assert_eq!(loader.next().unwrap().err(), error);
    }

    #[test]
    fn test_data_loader_panics() {
        /// Planner that panics after the first epoch.
        struct PanickingPlanner(FixedPlanner);

        impl BatchPlanner for PanickingPlanner {
            type Plan = <FixedPlanner as BatchPlanner>::Plan;

            fn example_count(&self) -> usize {
                self.0.example_count()
            }

            fn row_count(&self) -> usize {
                self.0.row_count()
            }

            fn fingerprint(&self) -> u64 {
                self.0.fingerprint()
            }

            fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError> {
                assert_eq!(epoch, 0, "no plan");
                self.0.plan(epoch)
            }
        }

        let panicked = |message: &str| Box::new(DatasetError::WorkerPanicked { message: message.to_string() });
        let examples = vec![0, 1];
        let planner = FixedPlanner::new(&examples, 1, 1, Remainder::Pad).unwrap();
        let dataset = examples.clone().map(|index| if index == 1 { panic!("example") } else { Ok(index) });
        let mut loader = DataLoader::new(dataset, planner.clone(), |_, examples| Ok(examples)).unwrap();
        assert_eq!(loader.next().unwrap().unwrap().into_value(), [[0]]);
        let source = Box::new(DatasetError::Example { index: 1, source: panicked("example") });
        assert_eq!(loader.next(), Some(Err(DatasetError::Row { epoch: 0, step: 1, row: 0, source })));

        let mut loader = DataLoader::new(examples.clone(), planner.clone(), |context, examples| {
            assert_eq!(context.step(), 0, "collate");
            Ok(examples)
        })
        .unwrap();
        assert_eq!(loader.next().unwrap().unwrap().into_value(), [[0]]);
        let Some(Err(DatasetError::Row { epoch: 0, step: 1, row: 0, source })) = loader.next() else {
            panic!("expected an error for the second batch");
        };
        assert!(matches!(*source, DatasetError::WorkerPanicked { message } if message.contains("collate")));

        let mut loader = DataLoader::new(examples, PanickingPlanner(planner), |_, examples| Ok(examples))
            .unwrap()
            .with_epoch_count(2);
        assert_eq!(loader.by_ref().take(2).filter(Result::is_ok).count(), 2);
        let error = loader.next().unwrap().unwrap_err();
        assert!(matches!(error, DatasetError::WorkerPanicked { message } if message.contains("no plan")));
    }

    #[test]
    fn test_data_loader_drop() {
        let load_count = Arc::new(AtomicUsize::new(0));
        let collate_count = Arc::new(AtomicUsize::new(0));
        let (started_sender, started) = channel();
        let (release, release_receiver) = channel::<()>();
        let release_receiver = Mutex::new(release_receiver);
        let examples = (0..8).collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 2, 1, Remainder::Pad).unwrap();
        let examples = examples.map({
            let load_count = Arc::clone(&load_count);
            move |index| {
                if index == 2 {
                    started_sender.send(()).unwrap();
                    release_receiver.lock().unwrap().recv().unwrap();
                }
                load_count.fetch_add(1, Ordering::Relaxed);
                Ok(index)
            }
        });
        let mut loader = DataLoader::new(examples, planner, {
            let collate_count = Arc::clone(&collate_count);
            move |_, _| {
                collate_count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        })
        .unwrap()
        .with_worker_count(1)
        .with_prefetch_count(3);
        loader.next().unwrap().unwrap();
        started.recv().unwrap();

        // The only worker is busy with the first example of the second row while the loader is dropped.
        let queue = Arc::clone(&loader.pipeline.as_ref().unwrap().queue);
        thread::scope(|scope| {
            let dropped = scope.spawn(move || drop(loader));
            let state = queue.state.lock().unwrap();
            let state = queue.changed.wait_while(state, |state| !state.is_closed).unwrap();
            assert!(state.jobs.is_empty());
            assert!(!dropped.is_finished());

            // Let the worker continue only after the queue has been closed.
            drop(state);
            release.send(()).unwrap();
        });

        // The worker finishes its example but does not collate the row, whose other example is missing.
        assert_eq!(load_count.load(Ordering::Relaxed), 3);
        assert_eq!(collate_count.load(Ordering::Relaxed), 1);
    }
}
