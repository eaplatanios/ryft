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
//! The mesh axis can be automatic or explicit. An automatic one fits most training steps. The gradient of a matrix
//! product contracts the rows, so with an explicit axis the step has to name the sharding of the result.
//!
//! # Distributed Runs
//!
//! Every process creates the same planner and loader. The plans cover all rows, so each process knows the composition
//! of the whole batch, and all of them take the same number of steps. Processes that plan with different data would
//! train on inconsistent batches without noticing. Before the first batch, and after each restored state, the processes
//! of the mesh therefore compare their states through the [`DistributedRuntime`](ryft_xla::DistributedRuntime) of the
//! session. If the planner, the key or the position of one process differs, all of them return an error. All processes
//! must request the first batches of their loaders in the same order. The processes do not compare the types of their
//! rows, and nothing is compared for a session without a distributed runtime.
//!
//! The state of a [`DataLoader`] does not depend on the number of processes. A run can save it with two processes and
//! continue with one, as long as the number of rows and the planner stay the same.
//!
//! The state of a [`StreamLoader`] contains only the rows of its own process. The processes compare the step, the
//! settings, and the key, but not the positions of the rows. To continue with another number of processes, a run needs
//! the rows of all of them, which `StreamLoaderHandler` of the `checkpoints` feature saves and restores.

use std::borrow::Cow;
use std::collections::BTreeSet;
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
use ryft_xla::{Array, Session, ShardLayout};

use crate::errors::DatasetError;
use crate::loaders::{Batch, DataLoader, DataLoaderState, RowContext, spawn};
use crate::planners::BatchPlan;
use crate::streams::{StreamLoader, StreamLoaderState, StreamStep};

use self::sealed::PlaceableLoader;

/// Time that a process waits for the others to request their first batch.
const AGREEMENT_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Iterator that places the batches of a [`DataLoader`] or a [`StreamLoader`] on the devices of a mesh.
///
/// The `collate` function of the loader returns the value of one row, which can be any [`Parameterized`] structure of
/// host arrays. Each [`Batch`] holds the same structure with global XLA arrays, whose leading dimension consists of the
/// rows. Refer to the [module documentation](self) for an example and for more information on distributed runs.
///
/// The arrays of all rows must have the same data types and shapes as those of the first row. This loader ignores
/// their layouts and shardings. Failures work as described for the [`DataLoader`](crate::loaders#failures) and the
/// [`StreamLoader`](crate::streams#failures).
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

    /// Whether loading or placing a batch failed since the last call of [`Self::restore`].
    has_failed: bool,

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
    /// devices in `mesh` belongs to this process. Returns [`DatasetError::Custom`] if `mesh` has no such axis.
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

        let process_index = local_process_index(session)?;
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
        let blocks = local_shards.iter().map(|(_, start)| *start).collect::<BTreeSet<_>>();
        let devices = local_shards.iter().map(|(device, start)| (*device, blocks.range(..start).count())).collect();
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
            has_failed: false,
            stage: None,
        })
    }

    /// Lets up to `device_prefetch_count` batches wait on the devices in addition to the one that the caller works on.
    /// The default is one. The value zero has the same effect as one. [`DataLoader::with_prefetch_count`] separately
    /// limits the batches in host memory.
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

    /// Continues from `state`, which can come from a loader without placement or from a run with another number of
    /// processes. Refer to [`DataLoader::restore`] and [`StreamLoader::restore`] for more information. Every process of
    /// the mesh must restore a state from the same step.
    ///
    /// # Errors
    ///
    /// Returns the errors of these functions.
    pub fn restore(&mut self, state: L::State) -> Result<(), DatasetError> {
        self.stop();

        // The loader only keeps the rows of this process.
        let mut loader = self.lock_loader();
        loader.restore(state)?;
        let state = loader.state().clone();
        drop(loader);

        self.state = state;
        self.has_failed = false;
        Ok(())
    }

    /// Returns the next batch, or [`None`] if there are no more.
    fn load(&mut self) -> Result<Option<Batch<PlacedRows<L>, L::Metadata>>, DatasetError> {
        if self.stage.is_none() {
            if self.lock_loader().is_finished() {
                return Ok(None);
            }
            self.stage = Some(self.start()?);
        }

        let Some((batch, state)) = self.stage.as_mut().unwrap().receive()? else { return Ok(None) };
        let batch = batch?;
        self.state = state;
        Ok(Some(batch))
    }

    /// Returns the rows of this process that no process with a lower index holds. Every row of the batch is one of
    /// these rows on exactly one process.
    #[cfg(feature = "checkpoints")]
    pub(crate) fn primary_rows(&self) -> Result<Vec<usize>, DatasetError> {
        let RowPlacement { session, mesh, axis, row_count, rows_per_device, .. } = &*self.placement;
        let mut processes = BTreeMap::new();
        for shard in row_layout(*row_count, mesh, axis)?.descriptors() {
            let process = shard.device().process_index();
            let lowest = processes.entry(shard.slice()[0].start).or_insert(process);
            *lowest = process.min(*lowest);
        }

        let process_index = local_process_index(session)?;
        let blocks = processes.into_iter().filter(|(_, process)| *process == process_index);
        Ok(blocks.flat_map(|(start, _)| start..start + rows_per_device).collect())
    }

    /// Compares the states of all processes and starts the placement thread.
    fn start(&self) -> Result<PlacementStage<L>, DatasetError> {
        let state = self.lock_loader().describe_state()?;
        self.placement.compare_states(state)?;

        // The thread holds one more batch while it waits for space in the channel.
        let (sender, receiver) = sync_channel(self.device_prefetch_count - 1);
        let stop = self.lock_loader().start()?;
        let (loader, placement) = (Arc::clone(&self.loader), Arc::clone(&self.placement));
        let thread = spawn("ryft-data-placement", move || {
            let mut loader = loader.lock().unwrap_or_else(PoisonError::into_inner);
            placement.run::<L>(&mut loader, sender);
        })?;
        Ok(PlacementStage { receiver: Some(receiver), stop, thread: Some(thread) })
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
        if self.has_failed {
            return None;
        }

        let start = Instant::now();
        let batch = self.load();

        self.wait_time += start.elapsed();
        self.has_failed = batch.is_err();

        if !matches!(batch, Ok(Some(_))) {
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
    PlaceableLoader<Arc<BatchPlan>, DataLoaderState> for DataLoader<B>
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
        serde_json::to_string(self.state()).map_err(DatasetError::custom)
    }

    fn is_finished(&self) -> bool {
        self.is_finished()
    }

    fn restore(&mut self, state: DataLoaderState) -> Result<(), DatasetError> {
        self.restore(state)
    }

    fn start(&mut self) -> Result<Box<dyn Fn() + Send>, DatasetError> {
        let queue = Arc::clone(self.start()?.queue());
        Ok(Box::new(move || queue.close()))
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
    PlaceableLoader<StreamStep, StreamLoaderState> for StreamLoader<B>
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
        let limit = Arc::clone(self.start()?.limit());
        Ok(Box::new(move || limit.close()))
    }

    fn row_error(metadata: StreamStep, row: usize, source: DatasetError) -> DatasetError {
        RowContext::new(metadata, row).error(source)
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
    /// Fails on every process of the mesh if they do not all start from the same `state`, which is a description of the
    /// part that the processes share.
    ///
    /// The process with the lowest index compares the states and publishes the result, so that the number of requests
    /// grows linearly with the number of processes.
    fn compare_states(&self, state: String) -> Result<(), DatasetError> {
        let processes = self.mesh.devices().iter().map(|device| device.process_index()).collect::<BTreeSet<_>>();
        let Some(runtime) = self.session.distributed_runtime().filter(|_| processes.len() > 1) else {
            return Ok(());
        };

        let convert = |error: PjrtError| DatasetError::custom(ryft_xla::Error::from(error));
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
        let mut types = None;
        while let Some(batch) = loader.next() {
            let batch = batch.and_then(|batch| self.place::<L>(batch, &mut types));
            let has_failed = batch.is_err();
            if sender.send((batch, loader.state().clone())).is_err() || has_failed {
                break;
            }
        }
    }

    /// Combines the rows of `batch`, which belong to this process, into global arrays. All arrays must have the given
    /// `types`, which this function sets to those of the first row if they are not known yet.
    fn place<L: BatchLoader>(
        &self,
        batch: Batch<Vec<L::Row>, L::Metadata>,
        types: &mut Option<Vec<(ParameterPath, ArrayType)>>,
    ) -> Result<Batch<PlacedRows<L>, L::Metadata>, DatasetError> {
        let (metadata, values) = batch.into_parts();
        let structure = values[0].parameter_structure();
        let mut arrays = Vec::with_capacity(values.len());
        for (row, value) in iter::zip(&self.rows, values) {
            let (paths, row_arrays): (Vec<_>, Vec<_>) = value.into_named_parameters().unzip();
            let row_types = iter::zip(paths, &row_arrays)
                .map(|(path, array)| {
                    let r#type = array.r#type();
                    (path, ArrayType::new(r#type.data_type(), r#type.shape().clone()))
                })
                .collect::<Vec<_>>();

            let types = types.get_or_insert_with(|| row_types.clone());
            if row_types != *types {
                let error = DatasetError::InvalidArgument { message: describe_difference(types, &row_types) };
                return Err(L::row_error(metadata, *row, error));
            }

            arrays.push(row_arrays);
        }

        let types = types.as_deref().unwrap_or_default();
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

/// Returns the index of the process that `session` belongs to.
fn local_process_index(session: &Session) -> Result<usize, DatasetError> {
    session.client().process_index().map_err(|error| DatasetError::custom(ryft_xla::Error::from(error)))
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

/// Describes the first difference between the types of the first row and those of another row.
fn describe_difference(expected: &[(ParameterPath, ArrayType)], actual: &[(ParameterPath, ArrayType)]) -> String {
    match iter::zip(expected, actual).find(|(expected, actual)| expected != actual) {
        Some(((expected_path, expected_type), (path, r#type))) if expected_path == path => {
            format!("parameter `{path}` has the type `{type}` but the first row has `{expected_type}`")
        }
        Some(((expected_path, _), (path, _))) => {
            format!("found the parameter `{path}` but the first row has `{expected_path}`")
        }
        None => format!("found {} parameters but the first row has {}", actual.len(), expected.len()),
    }
}

mod sealed {
    use crate::errors::DatasetError;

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

        /// Returns the error for a failure in `row` of the batch with the given `metadata`.
        fn row_error(metadata: M, row: usize, source: DatasetError) -> DatasetError;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::net::TcpListener;
    use std::thread;

    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, Layout, LogicalMesh, MeshAxis, MeshAxisType, StridedLayout};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};
    use ryft_xla::{DistributedRuntime, Platform};

    use crate::orders::Order;
    use crate::planners::{FixedPlanner, Remainder};
    use crate::streams::tests::Shards;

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
    fn mesh(session: &Session, data: usize, model: usize) -> DeviceMesh {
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
    fn stream_loader(seed: u64) -> StreamLoader<HostArray> {
        let shards = Shards((0..8).map(|shard| (10 * shard..10 * shard + 5).collect()).collect());
        let collate = |_: &_, examples: Vec<usize>| {
            Ok(HostArray::vector(examples.into_iter().map(|example| example as i32).collect()).unwrap())
        };
        let loader = StreamLoader::new(shards, |_| Ok([1]), [2], 4, collate).unwrap();
        loader.with_shuffle(3, seed).unwrap()
    }

    /// Checks that each local shard of `arrays` holds the rows of `plan` that belong to it.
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

        let error =
            |mesh, axis| PlacedDataLoader::new(row_loader(10, 42), &session, mesh, axis).err().unwrap().to_string();
        assert_eq!(error(mesh(&session, 4, 1), "batch"), "unknown mesh axis name: `batch`");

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
            assert!(loader.next().unwrap().is_ok());

            // The last row has another type than the first row of the previous batch.
            let Some(Err(DatasetError::Row { epoch: 0, step: 1, row: 1, source })) = loader.next() else {
                panic!("expected an error for the last row");
            };
            assert!(loader.next().is_none());
            source.to_string()
        };

        assert_eq!(
            load(|index| {
                let first = HostArray::scalar(0i32).unwrap();
                vec![first, HostArray::vector(vec![0f32; if index == 3 { 2 } else { 1 }]).unwrap()]
            }),
            "invalid dataset argument: parameter `$[1]` has the type `f32[2]` but the first row has `f32[1]`",
        );
        assert_eq!(
            load(|index| vec![HostArray::scalar(0i32).unwrap(); if index == 3 { 2 } else { 1 }]),
            "invalid dataset argument: found 2 parameters but the first row has 1",
        );
    }

    #[test]
    fn test_placed_data_loader_new_with_strided_rows() {
        // The rows store their columns next to each other.
        let session = cpu_session(2, None);
        let examples = vec![0, 1];
        let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let loader = DataLoader::new(examples, planner, |_, examples| {
            let layout = Layout::Strided(StridedLayout::new(vec![1, 2]));
            let r#type = ArrayType::new_static(DataType::U8, [2, 2]).with_layout(layout);
            let row = HostArray::from_elements(r#type, &[examples[0] * 4, 1, 2, 3].map(|element| element as u8));
            Ok(row.unwrap())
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
        assert!(loader.restore(row_loader(10, 43).state().clone()).is_err());
        assert_eq!(loader.next().unwrap().unwrap().plan(), &expected[1]);
    }

    #[test]
    fn test_placed_data_loader_restore_stream() {
        let session = cpu_session(2, None);
        let rows = |batch: Vec<HostArray>| batch.iter().flat_map(|row| row.logical_bytes()).collect::<Vec<_>>();
        let expected = stream_loader(42).take(12).map(|batch| rows(batch.unwrap().into_value())).collect::<Vec<_>>();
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
    fn test_placed_data_loader_failures() {
        let session = cpu_session(1, None);
        let examples = vec![0f32, 1.0, 2.0];
        let planner = FixedPlanner::new(&examples, 1, 1, Remainder::Pad).unwrap();
        let loader = DataLoader::new(examples, planner, |context, examples| match context.step() {
            1 => Err(DatasetError::InvalidArgument { message: "step 1".to_string() }),
            _ => Ok(HostArray::scalar(examples[0]).unwrap()),
        })
        .unwrap();
        let mut loader = PlacedDataLoader::new(loader, &session, mesh(&session, 1, 1), "data").unwrap();
        assert!(loader.next().unwrap().is_ok());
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
        assert!(loader.next().unwrap().is_ok());
        assert_eq!(
            loader.next().unwrap().unwrap_err().to_string(),
            "failed to prepare row 0 at step 1: invalid dataset argument: parameter `$` has the type `f32[2]` but the \
             first row has `f32[1]`",
        );
        assert_eq!(loader.state().step(), 1);
    }

    #[test]
    fn test_placed_data_loader_on_two_processes() {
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
    fn test_placed_data_loader_on_two_processes_with_local_mesh() {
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
    fn test_placed_data_loader_on_two_processes_with_different_states() {
        let states = [42, 43].map(|seed| serde_json::to_string(row_loader(10, seed).state()).unwrap());
        with_two_processes(|runtime| {
            let session = cpu_session(1, Some(runtime));
            let process = runtime.process_index();
            let seed = 42 + process as u64;
            let mesh = mesh(&session, 2, 1);
            let mut loader = PlacedDataLoader::new(row_loader(10, seed), &session, mesh.clone(), "data").unwrap();
            assert_eq!(
                loader.next().unwrap().err(),
                Some(DatasetError::InvalidArgument {
                    message: format!(
                        "processes 0 and 1 would load different batches from the states `{}` and `{}`",
                        states[0], states[1],
                    ),
                }),
            );

            // Neither process has started to load anything. A loader with the same planner works afterwards.
            assert!(loader.next().is_none());
            assert!(loader.lock_loader().start().is_ok());
            let mut loader = PlacedDataLoader::new(row_loader(10, 42), &session, mesh, "data").unwrap();
            check_batch(&loader.next().unwrap().unwrap());
        });
    }

    #[test]
    fn test_placed_data_loader_on_two_processes_with_different_streams() {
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

            let mut loader = PlacedDataLoader::new(stream_loader(42 + process as u64), &session, mesh, "data").unwrap();
            let Some(Err(DatasetError::InvalidArgument { message })) = loader.next() else {
                panic!("expected an error for the different seeds");
            };
            assert!(
                message.starts_with("processes 0 and 1 would load different batches from the states `{\"version\":1,")
            );
            assert!(message.contains("\"rows\":{}"));
        });
    }
}
