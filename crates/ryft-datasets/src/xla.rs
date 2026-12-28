//! Place the batches of a data loader on the devices of a mesh.
//!
//! A [`PlacedDataLoader`] turns the rows of a [`DataLoader`] or a [`StreamLoader`] into global arrays. It splits the
//! rows evenly along one mesh axis and replicates them along the others. Each process loads only the rows of its own
//! devices. A separate thread uploads the batches, so that the next one is usually on the devices before the current
//! step ends.
//!
//! # Example
//!
//! Each of two simulated devices receives half of the four rows:
//!
//! ```rust
//! # use ryft_core::{Array, MeshAxis, MeshAxisType};
//! # use ryft_datasets::{DataLoader, FixedPlanner, PlacedDataLoader, Remainder};
//! # use ryft_pjrt::{ClientOptions, CpuClientOptions};
//! # use ryft_xla::{Platform, Session};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() });
//! let session = Session::builder().platform(Platform::Cpu).client_options(options).build()?;
//! let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Auto)?])?;
//!
//! // The function returns the inputs and the target of one row.
//! let examples = vec![1f32, 2.0, 3.0, 4.0];
//! let planner = FixedPlanner::new(&examples, 1, 4, Remainder::Pad)?;
//! let loader = DataLoader::new(examples, planner, |_, examples| {
//!     let inputs = Array::vector(vec![examples[0], -examples[0]]).unwrap();
//!     Ok((inputs, Array::scalar(2.0 * examples[0]).unwrap()))
//! })?;
//!
//! let mut loader = PlacedDataLoader::new(loader, &session, mesh, "data")?;
//! let (inputs, targets) = loader.next().transpose()?.unwrap().into_value();
//! assert_eq!(inputs.copy_to_host()?, Array::matrix(4, 2, vec![1f32, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0])?);
//! assert_eq!(targets.copy_to_host()?, Array::vector(vec![2f32, 4.0, 6.0, 8.0])?);
//! # Ok(())
//! # }
//! ```
//!
//! # Batches With Several Shapes
//!
//! A training step is compiled again for every new shape of its inputs. By default, all batches must therefore have the
//! shapes of the first one. Wrap the planner of a [`DataLoader`] in a [`BucketedPlanner`](crate::BucketedPlanner) to
//! use a few shapes instead. The `collate` function pads its row to the [capacities](BatchPlan::capacities) of the
//! batch.
//!
//! ```rust
//! # use ryft_core::{Array, MeshAxis, MeshAxisType, Typed};
//! # use ryft_datasets::{BucketedPlanner, DataLoader, ExampleSize, ExampleStatistics, FixedPlanner};
//! # use ryft_datasets::{PlacedDataLoader, Remainder};
//! # use ryft_pjrt::{ClientOptions, CpuClientOptions};
//! # use ryft_xla::{Platform, Session};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() });
//! # let session = Session::builder().platform(Platform::Cpu).client_options(options).build()?;
//! # let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Auto)?])?;
//! let documents = vec![vec![1, 2, 3], vec![4], vec![5, 6, 7, 8, 9], vec![10, 11]];
//! let sizes = documents.iter().map(|tokens| ExampleSize::new([tokens.len() as u64], 1)).collect::<Vec<_>>();
//!
//! // Each row has space for four or for eight tokens.
//! let planner = FixedPlanner::new(&documents, 1, 2, Remainder::Drop)?;
//! let planner = BucketedPlanner::new(planner, ExampleStatistics::new(sizes), [[4], [8]])?;
//! let loader = DataLoader::new(documents, planner, |context, documents| {
//!     let mut tokens = documents.concat();
//!     tokens.resize(context.plan().capacities()[0] as usize, 0);
//!     Ok(Array::vector(tokens).unwrap())
//! })?;
//!
//! let loader = PlacedDataLoader::new(loader, &session, mesh, "data")?;
//! let shapes = loader.map(|batch| Ok(batch?.value().r#type().static_dimensions().unwrap()));
//! assert_eq!(shapes.collect::<Result<Vec<_>, ryft_datasets::DatasetError>>()?, [[2, 4], [2, 8]]);
//! # Ok(())
//! # }
//! ```
//!
//! Batches with the same capacities must have the same shapes. A mistake in `collate` can therefore not cause a
//! compilation in every step. The capacities come from the plan of the whole batch, so all processes of a distributed
//! run use the same ones. Each row of a [`StreamLoader`] takes examples on its own, without knowing those of the other
//! rows, so all of its batches have the same shapes.
//!
//! # Mesh Axes
//!
//! The mesh axis can be automatic or explicit. An automatic one fits most training steps. The gradient of a matrix
//! product contracts the rows, so with an explicit axis the step has to name the sharding of the result.
//!
//! # Distributed Runs
//!
//! Every process creates the same loader. Before the first batch and after each restore, the processes of the mesh
//! compare their states through the session's [`DistributedRuntime`](ryft_xla::DistributedRuntime). If the planner,
//! number of epochs, key or position of one process differs, all of them return an error. Each process must request the
//! first batches of its loaders in the same order, even for a loader that has finished. The processes do not compare
//! the types of their rows, and a session without a distributed runtime skips this check.
//!
//! The state of a [`DataLoader`] does not depend on the number of processes. A run can save it with two processes and
//! continue with one, as long as the number of rows and the planner stay the same.
//!
//! The state of a [`StreamLoader`] contains only the rows of its own process. The processes compare the step, the
//! settings, and the key, but not the positions of the rows. To continue with another number of processes, a run needs
//! the rows of all of them, which `StreamLoaderHandler` of the `checkpoints` feature saves and restores.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::iter;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[cfg(feature = "checkpoints")]
use std::collections::BTreeMap;

use ryft_core::{
    Array as HostArray, ArrayType, DeviceId, DeviceMesh, ParameterPath, Parameterized, ParameterizedFamily, Sharding,
    ShardingDimension, StaticShape, Typed,
};
use ryft_pjrt::{Error as PjrtError, KeyValueStore};
use ryft_xla::{Array, Error as XlaError, Session, ShardLayout};

#[cfg(feature = "checkpoints")]
use ryft_checkpoints::MultiprocessingOptions;

use crate::loaders::spawn;
use crate::{
    Batch, BatchPlan, DataLoader, DataLoaderState, DatasetError, RowContext, StreamLoader, StreamLoaderState,
    StreamStep,
};

/// Time that a process waits for the others to request their first batch.
const AGREEMENT_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Iterator that places the batches of a [`DataLoader`] or a [`StreamLoader`] on the devices of a mesh.
///
/// The `collate` function of the loader returns the value of one row, which can be any [`Parameterized`] structure of
/// host arrays. Each [`Batch`] holds the same structure with global XLA arrays, whose leading dimension consists of the
/// rows. Refer to the [module documentation](self) for an example and for more information on distributed runs.
///
/// The arrays of all rows must have the same paths, data types and shapes as those of the first row. If the
/// planner selects the [capacities](BatchPlan::capacities) of each batch, this only applies to batches with the same
/// capacities. Refer to ["Batches With Several Shapes"](self#batches-with-several-shapes) for more information. The
/// loader ignores the layouts and shardings of the arrays. It copies any fields outside the arrays from the first local
/// row of each batch, so keep these fields the same across rows and processes. See how
/// [`DataLoader`](crate::loaders#failures) and [`StreamLoader`](crate::streams#failures) report failures.
pub struct PlacedDataLoader<L: BatchLoader> {
    /// Loader of the local rows. The placement thread locks it for as long as it runs.
    loader: Arc<Mutex<L>>,

    /// Destination of the rows.
    placement: Arc<RowPlacement>,

    /// Number of batches that wait on the devices.
    device_prefetch_count: usize,

    /// Position after the last batch that the caller received.
    state: L::State,

    /// Total time that callers spent waiting for batches.
    wait_time: Duration,

    /// Whether loading ended or failed since the last call of [`Self::restore`].
    has_stopped: bool,

    /// Thread that places the batches, or [`None`] while nothing is being loaded.
    stage: Option<PlacementStage<L>>,
}

impl<L: BatchLoader> PlacedDataLoader<L>
where
    PlacedRows<L>: Send,
{
    /// Creates a loader that splits the rows of `loader` along the axis of `mesh` with the name `axis`.
    ///
    /// Each device along that axis receives an equal number of consecutive rows. Devices that differ only in their
    /// position along other axes receive the same rows. This function replaces the rows that `loader` loads (e.g.,
    /// those that [`DataLoader::with_rows`] selected) with the rows of the devices of this process.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the rows cannot be divided evenly along the axis or if none of the
    /// devices in `mesh` belongs to this process. A [`StreamLoader`] that has already loaded batches must know the
    /// positions of all rows assigned to this process. Returns [`DatasetError::Custom`] if `mesh` has no such axis.
    pub fn new(loader: L, session: &Session, mesh: DeviceMesh, axis: &str) -> Result<Self, DatasetError> {
        let row_count = loader.row_count();
        let layout = row_layout(row_count, &mesh, axis)?;

        // An uneven division gives the first devices more rows than the last ones.
        let mut row_counts = layout.descriptors().iter().map(|shard| shard.slice()[0].len());
        let rows_per_device = row_counts.next().unwrap_or(0);
        if row_counts.any(|count| count != rows_per_device) {
            return Err(DatasetError::InvalidArgument {
                message: format!("cannot divide {row_count} rows evenly along the mesh axis `{axis}`"),
            });
        }

        let process_index =
            session.client().process_index().map_err(|error| DatasetError::custom(XlaError::from(error)))?;
        let local_shards = layout
            .descriptors()
            .iter()
            .filter(|shard| shard.device().process_index() == process_index)
            .map(|shard| (shard.device().id(), shard.slice()[0].start))
            .collect::<Vec<_>>();
        if local_shards.is_empty() {
            return Err(DatasetError::InvalidArgument {
                message: format!("the mesh has no devices of process {process_index}"),
            });
        }

        // Replicas start at the same row, so they share a block.
        let mut blocks = local_shards.iter().map(|(_, start)| *start).collect::<Vec<_>>();
        blocks.sort_unstable();
        blocks.dedup();
        let devices = local_shards
            .into_iter()
            .map(|(device, start)| (device, blocks.binary_search(&start).unwrap()))
            .collect();
        let rows = blocks.iter().flat_map(|start| *start..*start + rows_per_device).collect::<Vec<_>>();
        let loader = loader.with_rows(rows.iter().copied())?;

        Ok(Self {
            state: loader.state().clone(),
            loader: Arc::new(Mutex::new(loader)),
            placement: Arc::new(RowPlacement {
                session: session.clone(),
                mesh,
                axis: axis.to_string(),
                row_count,
                rows_per_device,
                rows,
                devices,
            }),
            device_prefetch_count: 1,
            wait_time: Duration::ZERO,
            has_stopped: false,
            stage: None,
        })
    }

    /// Lets up to `device_prefetch_count` batches wait on the devices in addition to the one that the caller works on.
    /// The default is one. The value zero has the same effect as one. [`DataLoader::with_prefetch_count`] separately
    /// limits the batches in host memory.
    ///
    /// Changing this setting restarts placement. In a distributed run, call this function on every process at the same
    /// step so that all processes compare their states again together.
    pub fn with_device_prefetch_count(mut self, device_prefetch_count: usize) -> Self {
        self.stop();
        self.device_prefetch_count = device_prefetch_count.max(1);
        self
    }

    /// Returns the state from which a loader continues with the batch after the last one that the caller received. For
    /// a [`DataLoader`], it is the same on all processes. For a [`StreamLoader`], it contains the rows of this process.
    pub fn state(&self) -> &L::State {
        &self.state
    }

    /// Returns the total time that calls of [`next`](Iterator::next) took.
    pub fn wait_time(&self) -> Duration {
        self.wait_time
    }

    /// Returns the rows that this process saves. In a shared checkpoint, the participant with the lowest index among
    /// those holding a row saves it on behalf of its replicas.
    #[cfg(feature = "checkpoints")]
    pub(crate) fn primary_rows(&self, multiprocessing: &MultiprocessingOptions) -> Result<Vec<usize>, DatasetError> {
        if multiprocessing.primary_process().is_none() || multiprocessing.participant_count() == 1 {
            return Ok(self.placement.rows.clone());
        }

        let RowPlacement { session, mesh, axis, row_count, rows_per_device, .. } = &*self.placement;
        if let Some(runtime) = session.distributed_runtime()
            && (runtime.process_index() != multiprocessing.process_index()
                || runtime.process_count() != multiprocessing.process_count())
        {
            return Err(DatasetError::InvalidArgument {
                message: "the saving processes must match the distributed XLA runtime".to_string(),
            });
        }

        let mut processes = BTreeMap::new();
        for shard in row_layout(*row_count, mesh, axis)?.descriptors() {
            let process = shard.device().process_index();
            if multiprocessing.is_participant(process) {
                let lowest = processes.entry(shard.slice()[0].start).or_insert(process);
                *lowest = process.min(*lowest);
            }
        }

        let blocks = processes.into_iter().filter(|(_, process)| *process == multiprocessing.process_index());
        Ok(blocks.flat_map(|(start, _)| start..start + rows_per_device).collect())
    }

    /// Continues from `state`, which can come from a loader without placement or from a run with another number of
    /// processes. Refer to [`DataLoader::restore`] and [`StreamLoader::restore`] for more information. Every process of
    /// the mesh must restore a state from the same step.
    ///
    /// # Errors
    ///
    /// Returns the errors of these functions.
    pub fn restore(&mut self, state: L::State) -> Result<(), DatasetError> {
        self.stop();

        let state = {
            // Keep the lock through the read of the restored state, which holds only the rows of this process.
            let mut loader = self.lock_loader();
            loader.restore(state)?;
            loader.state().clone()
        };

        self.state = state;
        self.has_stopped = false;
        Ok(())
    }

    /// Returns the next batch, or [`None`] if there are no more.
    fn load(&mut self) -> Result<Option<Batch<PlacedRows<L>, L::Metadata>>, DatasetError> {
        if self.stage.is_none() {
            self.stage = self.start()?;
        }

        let Some(stage) = &mut self.stage else { return Ok(None) };
        let Some((batch, state)) = stage.receive()? else { return Ok(None) };
        let batch = batch?;
        self.state = state;
        Ok(Some(batch))
    }

    /// Compares the states of all processes and starts the placement thread if there are batches left.
    fn start(&self) -> Result<Option<PlacementStage<L>>, DatasetError> {
        // Even a finished loader must take part in the comparison or the other processes can wait for it until timeout.
        let stop = {
            // Release the loader after starting the workers so that the placement thread can take it.
            let mut loader = self.lock_loader();
            self.placement.compare_states(&*loader)?;
            if loader.is_finished() {
                return Ok(None);
            }

            loader.start()?
        };

        // The thread holds one more batch while it waits for space in the channel.
        let (sender, receiver) = sync_channel(self.device_prefetch_count - 1);
        let (loader, placement) = (Arc::clone(&self.loader), Arc::clone(&self.placement));
        let thread = spawn("ryft-data-placement", move || {
            // Hold the loader until the thread finishes. Stopping the workers uses a separate handle.
            let mut loader = loader.lock().unwrap_or_else(PoisonError::into_inner);
            placement.run::<L>(&mut loader, sender);
        })?;
        Ok(Some(PlacementStage { receiver: Some(receiver), stop, thread: Some(thread) }))
    }

    /// Stops the placement thread and moves the loader back to the last batch that the caller received.
    fn stop(&mut self) {
        self.stage = None;

        // The state belongs to this loader, so it is always valid.
        self.lock_loader().restore(self.state.clone()).unwrap();
    }

    /// Locks the loader. A panic of the placement thread does not matter, because [`Self::stop`] resets the loader.
    fn lock_loader(&self) -> MutexGuard<'_, L> {
        self.loader.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<L: BatchLoader> Iterator for PlacedDataLoader<L>
where
    PlacedRows<L>: Send,
{
    type Item = Result<Batch<PlacedRows<L>, L::Metadata>, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.has_stopped {
            return None;
        }

        let start = Instant::now();
        let batch = self.load();

        self.wait_time += start.elapsed();

        if !matches!(batch, Ok(Some(_))) {
            // Further calls must not start another comparison that the other processes may never enter.
            self.has_stopped = true;
            self.stop();
        }

        batch.transpose()
    }
}

/// Loader whose batches a [`PlacedDataLoader`] can place on devices. Only [`DataLoader`] and [`StreamLoader`] implement
/// this trait, if their `collate` function returns a [`Parameterized`] structure of host arrays.
pub trait BatchLoader:
    'static
    + Send
    + Iterator<Item = Result<Batch<Vec<Self::Row>, Self::Metadata>, DatasetError>>
    + sealed::PlaceableLoader<<Self as BatchLoader>::Metadata, <Self as BatchLoader>::State>
{
    /// Value of one row.
    type Row: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>;

    /// Metadata of the batches.
    type Metadata: 'static + Send;

    /// State from which the loader can continue.
    type State: 'static + Clone + Send;
}

impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>> BatchLoader for DataLoader<B> {
    type Row = B;
    type Metadata = Arc<BatchPlan>;
    type State = DataLoaderState;
}

impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>>
    sealed::PlaceableLoader<Arc<BatchPlan>, DataLoaderState> for DataLoader<B>
{
    fn with_rows<I: IntoIterator<Item = usize>>(self, rows: I) -> Result<Self, DatasetError> {
        self.with_rows(rows)
    }

    fn row_count(&self) -> usize {
        self.row_count()
    }

    fn state(&self) -> &DataLoaderState {
        self.state()
    }

    fn describe_state(&self) -> Result<String, DatasetError> {
        // A checkpoint can resume for more epochs, but every process in the same run must stop together.
        serde_json::to_string(&(self.state(), self.epoch_count())).map_err(DatasetError::custom)
    }

    fn is_finished(&self) -> bool {
        self.is_finished()
    }

    fn restore(&mut self, state: DataLoaderState) -> Result<(), DatasetError> {
        self.restore(state)
    }

    fn start(&mut self) -> Result<Box<dyn Fn() + Send>, DatasetError> {
        self.start_for_placement()
    }

    fn capacities(metadata: &Arc<BatchPlan>) -> &[u64] {
        metadata.capacities()
    }

    fn row_error(metadata: Arc<BatchPlan>, row: usize, source: DatasetError) -> DatasetError {
        RowContext::new(metadata, row).error(source)
    }
}

impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>> BatchLoader for StreamLoader<B> {
    type Row = B;
    type Metadata = StreamStep;
    type State = StreamLoaderState;
}

impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>>
    sealed::PlaceableLoader<StreamStep, StreamLoaderState> for StreamLoader<B>
{
    fn with_rows<I: IntoIterator<Item = usize>>(self, rows: I) -> Result<Self, DatasetError> {
        self.with_rows(rows)
    }

    fn row_count(&self) -> usize {
        self.row_count()
    }

    fn state(&self) -> &StreamLoaderState {
        self.state()
    }

    fn describe_state(&self) -> Result<String, DatasetError> {
        // Processes load different rows and cannot know the positions of the others.
        serde_json::to_string(&self.state().select_rows([])?).map_err(DatasetError::custom)
    }

    fn is_finished(&self) -> bool {
        false
    }

    fn restore(&mut self, state: StreamLoaderState) -> Result<(), DatasetError> {
        self.restore(state)
    }

    fn start(&mut self) -> Result<Box<dyn Fn() + Send>, DatasetError> {
        self.start_for_placement()
    }

    fn capacities(_metadata: &StreamStep) -> &[u64] {
        &[]
    }

    fn row_error(metadata: StreamStep, row: usize, source: DatasetError) -> DatasetError {
        RowContext::new(metadata, row).error(source)
    }
}

/// Operations that the placement thread needs from a loader.
mod sealed {
    use crate::DatasetError;

    /// Functions of a [`BatchLoader`](super::BatchLoader) with metadata of type `M` and states of type `S` that a
    /// [`PlacedDataLoader`](super::PlacedDataLoader) needs. This trait keeps them out of the public API and prevents
    /// other crates from implementing [`BatchLoader`](super::BatchLoader).
    pub trait PlaceableLoader<M, S>: Sized {
        /// Loads only the rows with the given indices.
        fn with_rows<I: IntoIterator<Item = usize>>(self, rows: I) -> Result<Self, DatasetError>;

        /// Returns the number of rows in the whole batch.
        fn row_count(&self) -> usize;

        /// Returns the state after the last batch that the caller received.
        fn state(&self) -> &S;

        /// Describes the part of the state that must be the same on all processes.
        fn describe_state(&self) -> Result<String, DatasetError>;

        /// Returns whether there are no more batches.
        fn is_finished(&self) -> bool;

        /// Continues from `state`. Returns an error if it belongs to a loader with other batches.
        fn restore(&mut self, state: S) -> Result<(), DatasetError>;

        /// Starts the threads of this loader unless they are running. Calling the returned function stops them, so that
        /// another thread that waits for a batch does not wait any longer.
        fn start(&mut self) -> Result<Box<dyn Fn() + Send>, DatasetError>;

        /// Returns the capacities that determine the shapes of the batch with the given `metadata`.
        /// They are empty if all batches have the same shapes.
        fn capacities(metadata: &M) -> &[u64];

        /// Returns the error for a failure in `row` of the batch with the given `metadata`.
        fn row_error(metadata: M, row: usize, source: DatasetError) -> DatasetError;
    }
}

/// Value of the batches of a [`PlacedDataLoader`], which has the structure of one row of the loader `L`.
type PlacedRows<L> = <<L as BatchLoader>::Row as Parameterized<HostArray>>::To<Array>;

/// Batch along with the state after it, or the error that takes its place.
type PlacedBatch<L> =
    (Result<Batch<PlacedRows<L>, <L as BatchLoader>::Metadata>, DatasetError>, <L as BatchLoader>::State);

/// Thread that places batches before the caller asks for them. Dropping it stops the thread.
struct PlacementStage<L: BatchLoader> {
    /// Receives the batches in the order of their steps. It is only [`None`] while this stage is being dropped.
    receiver: Option<Receiver<PlacedBatch<L>>>,

    /// Stops the loader that the thread reads from.
    stop: Box<dyn Fn() + Send>,

    /// Placement thread, or [`None`] once it has been joined.
    thread: Option<JoinHandle<()>>,
}

impl<L: BatchLoader> PlacementStage<L> {
    /// Waits for the next batch. Returns [`None`] if the thread has reached the end.
    fn receive(&mut self) -> Result<Option<PlacedBatch<L>>, DatasetError> {
        if let Ok(batch) = self.receiver.as_ref().unwrap().recv() {
            return Ok(Some(batch));
        }

        // The thread also closes the channel if it panics, which must not look like the end of the data.
        match self.thread.take().map(JoinHandle::join) {
            Some(Err(payload)) => Err(DatasetError::from_worker_panic(payload)),
            _ => Ok(None),
        }
    }
}

impl<L: BatchLoader> Drop for PlacementStage<L> {
    fn drop(&mut self) {
        // Wake the thread, whether it waits for the rows of a batch or for space in the channel.
        (self.stop)();
        self.receiver = None;

        if let Some(thread) = self.thread.take() {
            // The caller no longer needs any batches, so it does not matter how the thread ended.
            drop(thread.join());
        }
    }
}

/// Mesh devices that receive the rows of a batch.
struct RowPlacement {
    /// Session that uploads the rows.
    session: Session,

    /// Mesh over which the global arrays are placed.
    mesh: DeviceMesh,

    /// Name of the mesh axis that divides the rows.
    axis: String,

    /// Number of rows in the whole batch.
    row_count: usize,

    /// Number of consecutive rows on each device. The rows of a process consist of blocks of this size.
    rows_per_device: usize,

    /// Indices of the rows of this process.
    rows: Vec<usize>,

    /// Devices of this process, each with the index of its block among the rows of this process.
    devices: Vec<(DeviceId, usize)>,
}

impl RowPlacement {
    /// Fails on every process of the mesh if the shared part of the state of `loader` differs between processes.
    ///
    /// The process with the lowest index compares the states and publishes the result, so that the number of requests
    /// grows linearly with the number of processes.
    fn compare_states(&self, loader: &impl BatchLoader) -> Result<(), DatasetError> {
        let Some(runtime) = self.session.distributed_runtime() else { return Ok(()) };
        let processes = self.mesh.devices().iter().map(|device| device.process_index()).collect::<BTreeSet<_>>();
        if processes.len() <= 1 {
            return Ok(());
        }

        let state = loader.describe_state()?;
        let convert = |error: PjrtError| DatasetError::custom(XlaError::from(error));
        let store = runtime.key_value_store();
        let prefix = runtime.reserve_key_prefix("ryft/data-loader-states/v1/");
        let key = |name: &str| [prefix.as_slice(), name.as_bytes()].concat();

        let leader = *processes.first().unwrap();
        let message = if runtime.process_index() == leader {
            let mut message = String::new();
            for process in processes.iter().skip(1) {
                let other = store.get(&key(&process.to_string()), AGREEMENT_TIMEOUT).map_err(convert)?;
                if other != state.as_bytes() {
                    let other = String::from_utf8_lossy(&other);
                    message = format!(
                        "processes {leader} and {process} would load different batches from the states `{state}` and \
                         `{other}`",
                    );
                    break;
                }
            }
            store.put(&key("result"), message.as_bytes()).map_err(convert)?;
            message
        } else {
            store.put(&key(&runtime.process_index().to_string()), state.as_bytes()).map_err(convert)?;
            let message = store.get(&key("result"), AGREEMENT_TIMEOUT).map_err(convert)?;
            String::from_utf8_lossy(&message).into_owned()
        };

        if message.is_empty() { Ok(()) } else { Err(DatasetError::InvalidArgument { message }) }
    }

    /// Places the batches of `loader` and sends them to `sender` until there are no more or nobody receives them.
    fn run<L: BatchLoader>(&self, loader: &mut L, sender: SyncSender<PlacedBatch<L>>) {
        let mut types = HashMap::new();
        while let Some(batch) = loader.next() {
            let batch = batch.and_then(|batch| self.place::<L>(batch, &mut types));
            let has_failed = batch.is_err();
            if sender.send((batch, loader.state().clone())).is_err() || has_failed {
                break;
            }
        }
    }

    /// Combines the rows of `batch`, which belong to this process, into global arrays. All arrays must have the `types`
    /// for the capacities of the batch, which this function sets to those of the first row if they are not known yet.
    fn place<L: BatchLoader>(
        &self,
        batch: Batch<Vec<L::Row>, L::Metadata>,
        types: &mut HashMap<Vec<u64>, Vec<(ParameterPath, ArrayType)>>,
    ) -> Result<Batch<PlacedRows<L>, L::Metadata>, DatasetError> {
        let (metadata, values) = batch.into_parts();
        let structure = values[0].parameter_structure();

        // Remember the paths and logical types once. Later rows can have different physical layouts.
        let types = types.entry(L::capacities(&metadata).to_vec()).or_insert_with(|| {
            values[0]
                .named_parameters()
                .map(|(path, array)| {
                    let r#type = array.r#type();
                    (path, ArrayType::new(r#type.data_type(), r#type.shape().clone()))
                })
                .collect()
        });

        let mut arrays = Vec::with_capacity(values.len());
        for (row, value) in iter::zip(&self.rows, values) {
            match validate_row(value, types) {
                Ok(row_arrays) => arrays.push(row_arrays),
                Err(error) => return Err(L::row_error(metadata, *row, error)),
            }
        }

        let arrays = types
            .iter()
            .enumerate()
            .map(|(parameter, (_, r#type))| self.place_parameter(r#type, &arrays, parameter))
            .collect::<Result<Vec<_>, _>>()?;
        let value = PlacedRows::<L>::from_parameters(structure, arrays).map_err(DatasetError::custom)?;
        Ok(Batch::new(metadata, value))
    }

    /// Creates the global array for the parameter at index `parameter` from the arrays of all local `rows`. The array
    /// of each row has the type `r#type`.
    fn place_parameter(
        &self,
        r#type: &ArrayType,
        rows: &[Vec<HostArray>],
        parameter: usize,
    ) -> Result<Array, DatasetError> {
        // Replicas on this process share the allocation of their block.
        let blocks = rows
            .chunks_exact(self.rows_per_device)
            .map(|rows| {
                let rows = rows.iter().map(|arrays| dense_bytes(&arrays[parameter])).collect::<Vec<_>>();
                let mut block = iter::repeat_n(0, rows.iter().map(|row| row.len()).sum()).collect::<Arc<[u8]>>();
                let mut remaining = Arc::get_mut(&mut block).unwrap();
                for row in rows {
                    let (target, rest) = remaining.split_at_mut(row.len());
                    target.copy_from_slice(&row);
                    remaining = rest;
                }
                block
            })
            .collect::<Vec<_>>();

        let shape = iter::once(self.row_count).chain(r#type.static_dimensions().unwrap()).collect::<Vec<_>>();
        let mut dimensions = vec![ShardingDimension::replicated(); shape.len()];
        dimensions[0] = ShardingDimension::sharded([&self.axis]);
        let sharding = Sharding::new(self.mesh.logical_mesh().clone(), dimensions).map_err(DatasetError::custom)?;

        Array::from_host_shards(
            &self.session,
            ArrayType::new_static(r#type.data_type(), shape),
            self.mesh.clone(),
            Some(sharding),
            self.devices.iter().map(|(device, block)| (*device, Arc::clone(&blocks[*block]))),
        )
        .map_err(DatasetError::custom)
    }
}

/// Returns the rows of each device if `row_count` rows are divided along the axis of `mesh` with the name `axis`.
fn row_layout(row_count: usize, mesh: &DeviceMesh, axis: &str) -> Result<ShardLayout, DatasetError> {
    let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded([axis])])
        .map_err(DatasetError::custom)?;
    ShardLayout::new(&StaticShape::new(vec![row_count]), mesh, &sharding).map_err(DatasetError::custom)
}

/// Returns the elements of `array` as densely packed bytes in row-major order.
fn dense_bytes(array: &HostArray) -> Cow<'_, [u8]> {
    if array.r#type().has_contiguous_row_major_layout() {
        Cow::Borrowed(array.storage_bytes())
    } else {
        Cow::Owned(array.logical_bytes())
    }
}

/// Extracts the arrays of `row` and checks their paths, data types and shapes against those of the first row.
fn validate_row<B: Parameterized<HostArray>>(
    row: B,
    types: &[(ParameterPath, ArrayType)],
) -> Result<Vec<HostArray>, DatasetError> {
    let count = row.parameter_count();
    if count != types.len() {
        return Err(DatasetError::InvalidArgument {
            message: format!("found {count} parameters but the first row has {}", types.len()),
        });
    }

    let mut arrays = Vec::with_capacity(count);
    for ((path, array), (expected_path, expected_type)) in row.into_named_parameters().zip(types) {
        if path != *expected_path {
            return Err(DatasetError::InvalidArgument {
                message: format!("found the parameter `{path}` but the first row has `{expected_path}`"),
            });
        }

        let r#type = array.r#type();
        if r#type.data_type() != expected_type.data_type() || r#type.shape() != expected_type.shape() {
            let r#type = ArrayType::new(r#type.data_type(), r#type.shape().clone());
            return Err(DatasetError::InvalidArgument {
                message: format!("parameter `{path}` has the type `{type}` but the first row has `{expected_type}`"),
            });
        }

        arrays.push(array);
    }

    Ok(arrays)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::net::TcpListener;
    use std::thread;

    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, Layout, LogicalMesh, MeshAxis, MeshAxisType, ShardingError, StridedLayout};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};
    use ryft_xla::{DistributedRuntime, Platform};

    use crate::streams::tests::Shards;
    use crate::{BucketedPlanner, ExampleSize, ExampleStatistics, FixedPlanner, Order, Remainder};

    use super::*;

    /// Returns a CPU session with `device_count` devices for each process of `runtime`, if there is one.
    pub(crate) fn cpu_session(device_count: usize, runtime: Option<&DistributedRuntime>) -> Session {
        let options = CpuClientOptions { device_count: Some(device_count), ..Default::default() };
        let builder = Session::builder().platform(Platform::Cpu).client_options(ClientOptions::CPU(options));
        match runtime {
            Some(runtime) => builder.distributed_runtime(runtime.clone()).build().unwrap(),
            None => builder.build().unwrap(),
        }
    }

    /// Returns a mesh over all devices of `session` with a `data` axis and a `model` axis of the given sizes.
    pub(crate) fn mesh(session: &Session, data: usize, model: usize) -> DeviceMesh {
        session
            .mesh([
                MeshAxis::new("data", data, MeshAxisType::Explicit).unwrap(),
                MeshAxis::new("model", model, MeshAxisType::Explicit).unwrap(),
            ])
            .unwrap()
    }

    /// Returns a loader for two epochs of batches with four rows. A row consists of a vector and a scalar.
    fn row_loader(example_count: i32, seed: u64) -> DataLoader<(HostArray, HostArray)> {
        let examples = (0..example_count).collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 1, 4, Remainder::Drop).unwrap().with_order(Order::Shuffled { seed });
        DataLoader::new(examples, planner, |_, examples| {
            let vector = HostArray::vector(vec![examples[0], -examples[0], 7]).unwrap();
            Ok((vector, HostArray::scalar(examples[0] as f32).unwrap()))
        })
        .unwrap()
        .with_epoch_count(2)
    }

    /// Returns a stream loader for batches with four rows of two integers each.
    pub(crate) fn stream_loader(seed: u64) -> StreamLoader<HostArray> {
        let shards = Shards::new((0..8).map(|shard| (10 * shard..10 * shard + 5).collect()).collect());
        let loader = StreamLoader::new(
            shards,
            |_| Ok([1]),
            [2],
            4,
            |_, examples| Ok(HostArray::vector(examples.into_iter().map(|example| example as i32).collect()).unwrap()),
        )
        .unwrap();
        loader.with_shuffle(3, seed).unwrap()
    }

    /// Checks that each local shard holds the rows assigned to it by the plan of `batch`.
    fn check_batch(batch: &Batch<(Array, Array)>) {
        let (vectors, scalars) = batch.value();
        let examples = batch.plan().indices().map(|index| index as i32).collect::<Vec<_>>();
        for shard in vectors.addressable_shards() {
            let rows = &examples[shard.slice()[0].clone()];
            let bytes = rows.iter().flat_map(|row| [*row, -row, 7]).flat_map(i32::to_ne_bytes).collect::<Vec<_>>();
            assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes);
        }

        for shard in scalars.addressable_shards() {
            let rows = &examples[shard.slice()[0].clone()];
            let bytes = rows.iter().flat_map(|row| (*row as f32).to_ne_bytes()).collect::<Vec<_>>();
            assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes);
        }
    }

    /// Checks that both processes see the same error for loaders with different settings or positions.
    fn check_disagreement(error: DatasetError, states: &[String; 2]) {
        assert_eq!(
            error,
            DatasetError::InvalidArgument {
                message: format!(
                    "processes 0 and 1 would load different batches from the states `{}` and `{}`",
                    states[0], states[1],
                ),
            },
        );
    }

    /// Runs `test` on two threads that each act as one process of a distributed run.
    pub(crate) fn with_two_processes(test: impl Fn(&DistributedRuntime) + Sync) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();

        // Release the port so that the first process can bind to it.
        drop(listener);

        let plugin = load_cpu_plugin().unwrap();
        thread::scope(|scope| {
            for index in 0..2 {
                let (plugin, address, test) = (&plugin, &address, &test);
                scope.spawn(move || {
                    let runtime = DistributedRuntime::initialize(plugin, address, 2, index).unwrap();
                    test(&runtime);
                    runtime.shutdown().unwrap();
                });
            }
        });
    }

    #[test]
    fn test_placed_data_loader_new() {
        let session = cpu_session(4, None);
        let automatic = session.mesh([MeshAxis::new("data", 4, MeshAxisType::Auto).unwrap()]).unwrap();
        for (mesh, data) in
            [(mesh(&session, 4, 1), 4), (mesh(&session, 2, 2), 2), (mesh(&session, 1, 4), 1), (automatic, 4)]
        {
            let loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh.clone(), "data").unwrap();
            assert_eq!(loader.lock_loader().rows(), [0, 1, 2, 3]);

            let batches = loader.map(Result::unwrap).collect::<Vec<_>>();
            assert_eq!(batches.len(), 4);
            for batch in &batches {
                check_batch(batch);
                let (vectors, scalars) = batch.value();
                assert_eq!(vectors.r#type().static_dimensions(), Some(vec![4, 3]));
                assert_eq!(scalars.r#type().static_dimensions(), Some(vec![4]));
                assert_eq!(vectors.mesh(), &mesh);
                assert_eq!(
                    vectors.sharding().dimensions(),
                    [ShardingDimension::sharded(["data"]), ShardingDimension::replicated()],
                );
                assert_eq!(vectors.addressable_shards().next().unwrap().slice(), [0..4 / data, 0..3]);
            }
        }

        // A missing axis keeps the original sharding error.
        let loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh(&session, 4, 1), "batch");
        let error = loader.err().unwrap();
        assert_eq!(
            error.downcast_custom::<ShardingError>(),
            Some(&ShardingError::UnknownMeshAxisName { name: "batch".to_string() }),
        );

        // The last device would receive fewer rows than the others.
        let axes = [MeshAxis::new("data", 3, MeshAxisType::Explicit).unwrap()];
        let session = cpu_session(3, None);
        assert_eq!(
            PlacedDataLoader::new(row_loader(10, 42), &session, session.mesh(axes).unwrap(), "data").err(),
            Some(DatasetError::InvalidArgument {
                message: "cannot divide 4 rows evenly along the mesh axis `data`".to_string(),
            }),
        );
    }

    #[test]
    fn test_placed_data_loader_new_with_different_types() {
        let session = cpu_session(2, None);
        let load = |collate: fn(usize) -> Vec<HostArray>| {
            let examples = vec![0, 1, 2, 3];
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
            let loader =
                DataLoader::new(examples, planner, move |_, examples: Vec<usize>| Ok(collate(examples[0]))).unwrap();
            let mut loader = PlacedDataLoader::new(loader, &session, mesh(&session, 2, 1), "data").unwrap();
            loader.next().unwrap().unwrap();

            // The last row has another type than the first row of the previous batch.
            let Some(Err(DatasetError::Row { epoch: 0, step: 1, row: 1, source })) = loader.next() else {
                panic!("expected an error for the last row");
            };
            assert!(loader.next().is_none());
            *source
        };

        assert_eq!(
            load(|index| {
                let first = HostArray::scalar(0i32).unwrap();
                vec![first, HostArray::vector(vec![0f32; if index == 3 { 2 } else { 1 }]).unwrap()]
            }),
            DatasetError::InvalidArgument {
                message: "parameter `$[1]` has the type `f32[2]` but the first row has `f32[1]`".to_string(),
            },
        );
        assert_eq!(
            load(|index| vec![HostArray::scalar(0i32).unwrap(); if index == 3 { 2 } else { 1 }]),
            DatasetError::InvalidArgument { message: "found 2 parameters but the first row has 1".to_string() },
        );
    }

    #[test]
    fn test_placed_data_loader_new_with_several_shapes() {
        // The first batch has a row with three tokens and the second one a row with five. The third batch has the same
        // capacities as the first one. The last row has the wrong length for its capacities.
        let lengths = vec![3, 1, 5, 2, 4, 4, 1, 2];
        let loader = |has_error: bool| {
            let sizes = lengths.iter().map(|length| ExampleSize::new([*length], 1)).collect::<Vec<_>>();
            let planner = FixedPlanner::new(&lengths, 1, 2, Remainder::Drop).unwrap();
            let planner = BucketedPlanner::new(planner, ExampleStatistics::new(sizes), [[4], [8]]).unwrap();
            DataLoader::new(lengths.clone(), planner, move |context, examples| {
                let capacity = context.plan().capacities()[0] as usize;
                let is_last = (context.step(), context.row()) == (3, 1);
                Ok(HostArray::vector(vec![examples[0]; if has_error && is_last { 8 } else { capacity }]).unwrap())
            })
            .unwrap()
        };

        let session = cpu_session(2, None);
        let loader_without_error =
            PlacedDataLoader::new(loader(false), &session, mesh(&session, 2, 1), "data").unwrap();
        let batches = loader_without_error.map(Result::unwrap).collect::<Vec<_>>();
        let shapes = batches.iter().map(|batch| batch.value().r#type().static_dimensions().unwrap());
        assert_eq!(shapes.collect::<Vec<_>>(), [[2, 4], [2, 8], [2, 4], [2, 4]]);
        for (batch, expected) in batches.iter().zip([[3u64, 1], [5, 2], [4, 4], [1, 2]]) {
            let capacity = batch.plan().capacities()[0] as usize;
            let bytes = expected.iter().flat_map(|value| vec![*value; capacity]).flat_map(u64::to_ne_bytes);
            assert_eq!(batch.value().copy_to_host_bytes().unwrap(), bytes.collect::<Vec<_>>());
        }

        // Batches with the same capacities must have the same shapes, even if other batches came between them.
        let mut loader = PlacedDataLoader::new(loader(true), &session, mesh(&session, 2, 1), "data").unwrap();
        assert_eq!(loader.by_ref().take(3).filter(Result::is_ok).count(), 3);
        assert_eq!(
            loader.next().unwrap().unwrap_err(),
            DatasetError::Row {
                epoch: 0,
                step: 3,
                row: 1,
                source: Box::new(DatasetError::InvalidArgument {
                    message: "parameter `$` has the type `u64[8]` but the first row has `u64[4]`".to_string(),
                }),
            },
        );
    }

    #[test]
    fn test_placed_data_loader_new_with_strided_rows() {
        let session = cpu_session(2, None);
        let examples = vec![0, 1];
        let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let loader = DataLoader::new(examples, planner, |_, examples| {
            // Store consecutive elements of each column next to one another.
            let layout = Layout::Strided(StridedLayout::new(vec![1, 2]));
            let r#type = ArrayType::new_static(DataType::U8, [2, 2]).with_layout(layout);
            HostArray::from_elements(r#type, &[examples[0] * 4, 1, 2, 3].map(|element| element as u8))
                .map_err(DatasetError::custom)
        })
        .unwrap();

        let mut loader = PlacedDataLoader::new(loader, &session, mesh(&session, 2, 1), "data").unwrap();
        let batch = loader.next().unwrap().unwrap().into_value();
        assert_eq!(batch.copy_to_host_bytes().unwrap(), [0, 1, 2, 3, 4, 1, 2, 3]);
    }

    #[test]
    fn test_placed_data_loader_with_device_prefetch_count() {
        let session = cpu_session(2, None);
        let loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh(&session, 2, 1), "data").unwrap();
        assert_eq!(loader.device_prefetch_count, 1);

        let mut loader = loader.with_device_prefetch_count(0);
        assert_eq!(loader.device_prefetch_count, 1);
        check_batch(&loader.next().unwrap().unwrap());

        // Changing the setting keeps the position, even though other batches were already placed.
        let batches = loader.with_device_prefetch_count(3).map(Result::unwrap).collect::<Vec<_>>();
        batches.iter().for_each(check_batch);
        let steps = batches.iter().map(|batch| (batch.plan().epoch(), batch.plan().step())).collect::<Vec<_>>();
        assert_eq!(steps, [(0, 1), (1, 0), (1, 1)]);
    }

    #[test]
    fn test_placed_data_loader_wait_time() {
        let session = cpu_session(2, None);
        let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh(&session, 2, 1), "data").unwrap();
        assert_eq!(loader.wait_time(), Duration::ZERO);

        let start = Instant::now();
        loader.next().unwrap().unwrap();
        let limit = start.elapsed();
        assert!(loader.wait_time() > Duration::ZERO && loader.wait_time() <= limit);
    }

    #[test]
    fn test_placed_data_loader_restore() {
        let session = cpu_session(2, None);
        let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh(&session, 2, 1), "data").unwrap();
        let expected = row_loader(10, 42).map(|batch| batch.unwrap().plan().clone()).collect::<Vec<_>>();

        for count in 0..=expected.len() {
            loader.restore(row_loader(10, 42).state().clone()).unwrap();
            assert_eq!(loader.by_ref().take(count).filter(Result::is_ok).count(), count);

            // The state ignores the batches that already wait on the devices.
            let state = loader.state().clone();
            let position = expected.get(count).map_or((2, 0), |plan| (plan.epoch(), plan.step()));
            assert_eq!((state.epoch(), state.step()), position);

            loader.restore(state).unwrap();
            let plans = loader.by_ref().map(|batch| batch.unwrap().plan().clone()).collect::<Vec<_>>();
            assert_eq!(plans, expected[count..]);
        }

        // A state that does not match leaves the loader at its position.
        loader.restore(row_loader(10, 42).state().clone()).unwrap();
        loader.next().unwrap().unwrap();
        assert_eq!(
            loader.restore(row_loader(10, 43).state().clone()),
            Err(DatasetError::InvalidArgument {
                message: "the saved data loader has a planner with other settings or other examples".to_string(),
            }),
        );
        assert_eq!(loader.next().unwrap().unwrap().plan(), &expected[1]);
    }

    #[test]
    fn test_placed_data_loader_restore_stream() {
        let session = cpu_session(2, None);
        let expected = stream_loader(42)
            .take(12)
            .map(|batch| batch.unwrap().value().iter().flat_map(HostArray::logical_bytes).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        let mut loader = PlacedDataLoader::new(stream_loader(42), &session, mesh(&session, 2, 1), "data").unwrap();
        for (step, expected) in expected[..8].iter().enumerate() {
            // The state ignores the batches that already wait on the devices.
            let state = loader.state().clone();
            assert_eq!(state.step(), step as u64);
            loader.next().unwrap().unwrap();
            loader.restore(state).unwrap();

            let batch = loader.next().unwrap().unwrap();
            assert_eq!(batch.step(), step as u64);
            assert_eq!(batch.value().r#type().static_dimensions(), Some(vec![4, 2]));
            assert_eq!(batch.value().copy_to_host_bytes().unwrap(), *expected);
        }

        // The rows of a loader that has already been used keep their positions.
        let mut loader = stream_loader(42);
        assert_eq!(loader.by_ref().take(8).filter(Result::is_ok).count(), 8);
        let loader = PlacedDataLoader::new(loader, &session, mesh(&session, 2, 1), "data").unwrap();
        let batches = loader.take(4).map(|batch| batch.unwrap().into_value().copy_to_host_bytes().unwrap());
        assert_eq!(batches.collect::<Vec<_>>(), expected[8..]);
    }

    #[test]
    fn test_placed_data_loader_next_errors() {
        let session = cpu_session(1, None);
        let examples = vec![0f32, 1.0, 2.0];
        let planner = FixedPlanner::new(&examples, 1, 1, Remainder::Pad).unwrap();
        let loader = DataLoader::new(examples, planner, |context, examples| match context.step() {
            1 => Err(DatasetError::InvalidArgument { message: "step 1".to_string() }),
            _ => Ok(HostArray::scalar(examples[0]).unwrap()),
        })
        .unwrap();

        let mut loader = PlacedDataLoader::new(loader, &session, mesh(&session, 1, 1), "data").unwrap();
        loader.next().unwrap().unwrap();

        let source = Box::new(DatasetError::InvalidArgument { message: "step 1".to_string() });
        assert_eq!(loader.next().unwrap().err(), Some(DatasetError::Row { epoch: 0, step: 1, row: 0, source }));
        assert!(loader.next().is_none());
        assert_eq!((loader.state().epoch(), loader.state().step()), (0, 1));

        // The error for a row of a stream does not name an epoch.
        let loader = StreamLoader::new(
            vec![1, 2],
            |_| Ok([1]),
            [1],
            1,
            |context, _| Ok(HostArray::vector(vec![0f32; context.step() as usize + 1]).unwrap()),
        );
        let mut loader = PlacedDataLoader::new(loader.unwrap(), &session, mesh(&session, 1, 1), "data").unwrap();
        loader.next().unwrap().unwrap();

        let source = Box::new(DatasetError::InvalidArgument {
            message: "parameter `$` has the type `f32[2]` but the first row has `f32[1]`".to_string(),
        });
        assert_eq!(loader.next().unwrap().err(), Some(DatasetError::StreamRow { step: 1, row: 0, source }));
        assert_eq!(loader.state().step(), 1);
    }

    #[test]
    fn test_placed_data_loader_next_on_two_processes() {
        let expected = row_loader(10, 42).map(|batch| batch.unwrap().plan().clone()).collect::<Vec<_>>();

        for (data, model) in [(4, 1), (2, 2), (1, 4)] {
            let states = Mutex::new(Vec::new());
            with_two_processes(|runtime| {
                let session = cpu_session(2, Some(runtime));
                let mesh = mesh(&session, data, model);
                let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh, "data").unwrap();

                // The rows of a process that shares them with the other one are the same on both.
                let process = runtime.process_index();
                let row_count = if model == 4 { 4 } else { 2 };
                let first_row = if model == 4 { 0 } else { 2 * process };
                assert_eq!(loader.lock_loader().rows(), (first_row..first_row + row_count).collect::<Vec<_>>());
                assert_eq!(loader.placement.devices.len(), 2);

                for plan in &expected[..3] {
                    let batch = loader.next().unwrap().unwrap();
                    assert_eq!(batch.plan(), plan);
                    assert_eq!(batch.value().0.addressable_shards().count(), 2);
                    check_batch(&batch);
                }

                states.lock().unwrap().push(loader.state().clone());
            });

            // A single process continues with the state that both processes share.
            let states = states.into_inner().unwrap();
            assert_eq!(states[0], states[1]);

            let session = cpu_session(2, None);
            let mesh = mesh(&session, 2, 1);
            let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh, "data").unwrap();
            loader.restore(states[0].clone()).unwrap();
            let batches = loader.map(Result::unwrap).collect::<Vec<_>>();
            batches.iter().for_each(check_batch);
            assert_eq!(batches.iter().map(Batch::plan).collect::<Vec<_>>(), [&expected[3]]);
        }
    }

    #[test]
    fn test_placed_data_loader_next_on_two_processes_with_several_shapes() {
        with_two_processes(|runtime| {
            // Only the first process loads the long row of the second batch, but both must use the larger shape.
            let session = cpu_session(1, Some(runtime));
            let lengths = vec![3, 1, 5, 2];
            let sizes = lengths.iter().map(|length| ExampleSize::new([*length], 1)).collect::<Vec<_>>();
            let planner = FixedPlanner::new(&lengths, 1, 2, Remainder::Drop).unwrap();
            let planner = BucketedPlanner::new(planner, ExampleStatistics::new(sizes), [[4], [8]]).unwrap();
            let loader = DataLoader::new(lengths, planner, |context, examples| {
                Ok(HostArray::vector(vec![examples[0]; context.plan().capacities()[0] as usize]).unwrap())
            })
            .unwrap();

            let mesh = mesh(&session, 2, 1);
            let loader = PlacedDataLoader::new(loader, &session, mesh, "data").unwrap();
            for (batch, (rows, capacity)) in loader.zip([([3u64, 1], 4), ([5, 2], 8)]) {
                let batch = batch.unwrap().into_value();
                assert_eq!(batch.r#type().static_dimensions(), Some(vec![2, capacity]));

                let bytes = vec![rows[runtime.process_index()]; capacity].into_iter().flat_map(u64::to_ne_bytes);
                let shard = batch.addressable_shards().next().unwrap();
                assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes.collect::<Vec<_>>());
            }
        });
    }

    #[test]
    fn test_placed_data_loader_next_on_two_processes_with_local_mesh() {
        with_two_processes(|runtime| {
            // The mesh contains only the devices of the first process.
            let session = cpu_session(2, Some(runtime));
            let mesh = mesh(&session, 2, 2);
            let axes = vec![MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap()];
            let devices = mesh.devices().iter().filter(|device| device.process_index() == 0).cloned().collect();
            let mesh = DeviceMesh::new(LogicalMesh::new(axes).unwrap(), devices).unwrap();
            let loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh, "data");
            if runtime.process_index() == 0 {
                // The first batch does not wait for the other process.
                check_batch(&loader.unwrap().next().unwrap().unwrap());
            } else {
                assert_eq!(
                    loader.err(),
                    Some(DatasetError::InvalidArgument { message: "the mesh has no devices of process 1".to_string() }),
                );
            }
        });
    }

    #[test]
    fn test_placed_data_loader_next_on_two_processes_with_different_states() {
        let states = [42, 43].map(|seed| serde_json::to_string(&(row_loader(10, seed).state(), 2)).unwrap());
        with_two_processes(|runtime| {
            let session = cpu_session(1, Some(runtime));
            let process = runtime.process_index();
            let seed = 42 + process as u64;
            let mesh = mesh(&session, 2, 1);
            let mut loader = PlacedDataLoader::new(row_loader(10, seed), &session, mesh.clone(), "data").unwrap();
            check_disagreement(loader.next().unwrap().unwrap_err(), &states);
            assert!(loader.next().is_none());
            assert_eq!(loader.state().step(), 0);

            // Even a loader that has finished must compare its state. Both loaders start at the same step.
            let states = [0, 1].map(|count| serde_json::to_string(&(row_loader(10, 42).state(), count)).unwrap());
            let loader = row_loader(10, 42).with_epoch_count(process as u64);
            let mut loader = PlacedDataLoader::new(loader, &session, mesh.clone(), "data").unwrap();
            check_disagreement(loader.next().unwrap().unwrap_err(), &states);

            // A subsequent loader with matching settings works.
            let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh, "data").unwrap();
            check_batch(&loader.next().unwrap().unwrap());
        });
    }

    #[test]
    fn test_placed_data_loader_next_on_two_processes_with_different_streams() {
        with_two_processes(|runtime| {
            // The processes load different rows, which is not a difference between their settings.
            let session = cpu_session(1, Some(runtime));
            let process = runtime.process_index();
            let mesh = mesh(&session, 2, 1);
            let mut loader = PlacedDataLoader::new(stream_loader(42), &session, mesh.clone(), "data").unwrap();
            assert_eq!(loader.lock_loader().rows(), [2 * process, 2 * process + 1]);
            loader.next().unwrap().unwrap();

            // Restoring a state with all rows keeps only those of this process.
            let state = loader.state().clone();
            let mut other = stream_loader(42);
            other.next().unwrap().unwrap();
            loader.restore(other.state().clone()).unwrap();
            assert_eq!(*loader.state(), state);

            // Different seeds affect every row, even if the processes load disjoint subsets.
            let states = [42, 43].map(|seed| {
                let state = stream_loader(seed).state().select_rows([]).unwrap();
                serde_json::to_string(&state).unwrap()
            });
            let mut loader = PlacedDataLoader::new(stream_loader(42 + process as u64), &session, mesh, "data").unwrap();
            check_disagreement(loader.next().unwrap().unwrap_err(), &states);
        });
    }

    #[test]
    fn test_validate_row() {
        let array = HostArray::scalar(1i32).unwrap();
        let types = [(ParameterPath::root(), ArrayType::scalar(DataType::I32))];

        // Wrapping the scalar in a vector changes its path, even though its shape and data type stay the same.
        assert_eq!(
            validate_row(vec![array], &types),
            Err(DatasetError::InvalidArgument {
                message: "found the parameter `$[0]` but the first row has `$`".to_string(),
            }),
        );
    }
}
