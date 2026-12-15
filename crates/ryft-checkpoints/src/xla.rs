//! Saving and restoring arrays on XLA devices with the `xla` feature.
//!
//! An [`XlaLeafHandler`] converts between [`ryft_xla::Array`]s and host arrays. Pass it to a
//! [`Context`](crate::contexts::Context) to let the [`ParameterizedHandler`](crate::handlers::ParameterizedHandler)
//! copy one leaf at a time. On load, the handler places each leaf on the selected devices with its requested sharding.
//! On save, it reads each leaf back to the host. The handler borrows its session, so it supports synchronous saves and
//! loads only.
//!
//! [`XlaProcessBarrier`] synchronizes the processes of a distributed XLA runtime while they save one checkpoint
//! together (refer to [`MultiprocessingOptions`](crate::multiprocessing::MultiprocessingOptions)), through the key
//! value store of the coordination service of that runtime. Every process counts how often it has waited at each key,
//! and the processes meet at equal counts. A save that fails in one process can therefore leave the counts of the
//! processes apart, so the job should end after a failed save instead of retrying it (refer to the
//! [`multiprocessing`](crate::multiprocessing) module).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ryft_core::{Array as HostArray, ArrayType, DeviceMesh, ParameterPath, Sharding, Typed, decode_logical_bytes};
use ryft_pjrt::KeyValueStore;
use ryft_xla::{Array, DistributedRuntime, Session};

use crate::{CheckpointError, LeafHandler, ProcessBarrier};

// TODO(eaplatanios): Review this module.

/// [`LeafHandler`] for structures whose leaves are [`ryft_xla::Array`]s on the devices of one [`DeviceMesh`]. Loading
/// uses [`Array::from_host_buffer`] with the sharding selected by [`Self::with_shardings`]. Without a selection, XLA
/// uses the sharding of the requested type or replicates the leaf if the type has none. A layout in that type is a
/// device layout and must be supported by the backend.
///
/// Saving reads each leaf back with [`Array::copy_to_host`], which synchronizes that leaf. Leaves are stored as dense
/// host arrays without their placement, so a checkpoint can be loaded onto another mesh or backend.
pub struct XlaLeafHandler<'s> {
    /// Session whose devices hold the leaves.
    session: &'s Session,

    /// Mesh that loaded leaves are placed on.
    mesh: DeviceMesh,

    /// Selector of the runtime sharding of every loaded leaf.
    shardings: Box<ShardingSelector<'s>>,
}

impl<'s> XlaLeafHandler<'s> {
    /// Creates a new [`XlaLeafHandler`] that replicates leaves without a sharding over `mesh`.
    ///
    /// # Parameters
    ///
    ///   - `session`: Session whose devices hold the leaves.
    ///   - `mesh`: Mesh that loaded leaves are placed on.
    #[inline]
    pub fn new(session: &'s Session, mesh: DeviceMesh) -> Self {
        Self { session, mesh, shardings: Box::new(|_, _| None) }
    }

    /// Returns this handler with `shardings` selecting the runtime [`Sharding`] over the mesh of every loaded leaf from
    /// its [`ParameterPath`] and the type of its host array (e.g., to split the leading dimension of large projections
    /// across devices). Returning [`None`] leaves placement to [`Array::from_host_buffer`].
    #[inline]
    pub fn with_shardings<F: 's + Fn(&ParameterPath, &ArrayType) -> Option<Sharding>>(mut self, shardings: F) -> Self {
        self.shardings = Box::new(shardings);
        self
    }

    /// Returns the session whose devices hold the leaves.
    #[inline]
    pub fn session(&self) -> &'s Session {
        self.session
    }

    /// Returns the mesh that loaded leaves are placed on.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }
}

impl LeafHandler for XlaLeafHandler<'_> {
    type Leaf = Array;

    #[inline]
    fn r#type(&self, path: &ParameterPath, leaf: &Array) -> Result<ArrayType, CheckpointError> {
        let _ = path;
        Ok(ArrayType::new(leaf.data_type(), leaf.shape().into()))
    }

    fn serialize<'o>(&self, path: &ParameterPath, leaf: &'o Array) -> Result<Cow<'o, HostArray>, CheckpointError> {
        let array = leaf.copy_to_host().map_err(|error| leaf_error(path, error))?;
        Ok(Cow::Owned(array))
    }

    fn deserialize(&self, path: &ParameterPath, array: HostArray) -> Result<Array, CheckpointError> {
        let host_type = array.r#type();
        let sharding = (self.shardings)(path, &host_type);

        // The upload takes logical row-major bytes even when the requested layout has padding or strides.
        let bytes = if host_type.has_contiguous_row_major_layout() {
            Cow::Borrowed(array.storage_bytes())
        } else {
            Cow::Owned(decode_logical_bytes(&host_type, array.storage_bytes())?)
        };
        Array::from_host_buffer(self.session, host_type.into_owned(), self.mesh.clone(), sharding, bytes)
            .map_err(|error| leaf_error(path, error))
    }
}

/// Timeout of an [`XlaProcessBarrier`] wait for which the caller provides none, because the key value store of the
/// distributed runtime only waits for a bounded time.
const DEFAULT_BARRIER_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);

/// [`ProcessBarrier`] across the processes of a [`DistributedRuntime`], which uses the key value store of the
/// coordination service of that runtime. A process that reaches the barrier announces itself under a key that names the
/// barrier, the round, and its process index, and then waits until every process of the runtime has announced itself
/// for the same round. The store never overwrites a key, so every wait on the same barrier key is a new round, which
/// this barrier counts per key. Processes therefore stay synchronized as long as each of them waits on the same keys
/// the same number of times, which is the case for processes that save the same checkpoints.
pub struct XlaProcessBarrier {
    /// Runtime whose key value store the processes announce themselves in.
    runtime: DistributedRuntime,

    /// Number of completed waits per barrier key.
    rounds: Mutex<HashMap<String, u64>>,
}

impl XlaProcessBarrier {
    /// Creates a barrier for all processes of `runtime`.
    #[inline]
    pub fn new(runtime: DistributedRuntime) -> Self {
        Self { runtime, rounds: Mutex::new(HashMap::new()) }
    }

    /// Returns the index of this process.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.runtime.process_index()
    }

    /// Returns the number of processes of the runtime.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.runtime.process_count()
    }
}

impl Debug for XlaProcessBarrier {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("XlaProcessBarrier")
            .field("process_index", &self.process_index())
            .field("process_count", &self.process_count())
            .finish_non_exhaustive()
    }
}

impl ProcessBarrier for XlaProcessBarrier {
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
        let start = Instant::now();
        let timeout = timeout.unwrap_or(DEFAULT_BARRIER_TIMEOUT);
        let barrier_error = |message: String| CheckpointError::Barrier { key: key.to_string(), message };

        // Include the round in each key so an announcement from a previous wait cannot satisfy this one.
        let round = {
            let mut rounds =
                self.rounds.lock().map_err(|_| barrier_error("the barrier lock was poisoned".to_string()))?;
            let round = rounds.entry(key.to_string()).or_insert(0);
            *round += 1;
            *round
        };

        let store = self.runtime.key_value_store();
        let announcement = |process_index: usize| format!("ryft-checkpoints/barrier/{key}/{round}/{process_index}");
        store
            .put(announcement(self.process_index()).as_bytes(), b"reached")
            .map_err(|error| barrier_error(error.to_string()))?;

        // All peer lookups share the same timeout. The local announcement has already succeeded.
        for process_index in 0..self.process_count() {
            if process_index == self.process_index() {
                continue;
            }

            let peer = announcement(process_index);
            let remaining = timeout.saturating_sub(start.elapsed());
            let result = if remaining.is_zero() {
                store.try_get(peer.as_bytes())
            } else {
                store.get(peer.as_bytes(), remaining)
            };
            result.map_err(|error| {
                barrier_error(format!("process {process_index} did not reach the barrier: {error}"))
            })?;
        }
        Ok(())
    }
}

/// Function that selects the runtime [`Sharding`] of a loaded leaf from its [`ParameterPath`] and the type of its host
/// array, or [`None`] to use the placement that [`Array::from_host_buffer`] infers from the type.
type ShardingSelector<'s> = dyn Fn(&ParameterPath, &ArrayType) -> Option<Sharding> + 's;

/// Returns the [`CheckpointError`] for a failed conversion of the leaf at `path`.
fn leaf_error<E: std::fmt::Display>(path: &ParameterPath, error: E) -> CheckpointError {
    CheckpointError::Leaf { path: path.to_string(), message: error.to_string() }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;

    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, MeshAxis, MeshAxisType, Parameterized, ShardingDimension};
    use ryft_pjrt::load_cpu_plugin;
    use ryft_xla::Platform;

    use crate::formats::tests::TestFormat;
    use crate::{Context, SaveOptions, load, save};

    use super::*;

    #[test]
    fn test_xla_leaf_handler_deserialize() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let device_count = session.devices().unwrap().len().min(2);
        let mesh = session.mesh([MeshAxis::new("device", device_count, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = HostArray::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let vector = HostArray::vector(vec![5i32, 6, 7]).unwrap();
        let host = (matrix.clone(), vec![vector.clone()]);

        // Shard the rows of the matrix along an explicit axis and let the vector use the replicated default.
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["device"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let leaf_handler = XlaLeafHandler::new(&session, mesh.clone()).with_shardings({
            let sharding = sharding.clone();
            move |path, r#type| (path.to_string() == "$.0" && r#type.rank() == 2).then(|| sharding.clone())
        });
        assert_eq!(leaf_handler.mesh(), &mesh);

        let device = host.clone().try_map_named_parameters(|path, leaf| leaf_handler.deserialize(path, leaf)).unwrap();
        assert_eq!(device.0.sharding(), &sharding);
        assert_eq!(device.1[0].sharding(), &Sharding::replicated(mesh.logical_mesh().clone(), 1));

        let context = Context::new(leaf_handler, Arc::new(TestFormat));
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        save(&path, &device, &SaveOptions::default(), &context).unwrap();

        let abstract_state =
            (ArrayType::new_static(DataType::F32, [2, 2]), vec![ArrayType::new_static(DataType::I32, [3])]);
        let loaded = load(&path, abstract_state, &context).unwrap();
        assert_eq!(loaded.0.copy_to_host().unwrap(), matrix);
        assert_eq!(loaded.1[0].copy_to_host().unwrap(), vector);
        assert_eq!(loaded.0.sharding(), &sharding);
    }

    #[test]
    fn test_xla_process_barrier_wait() {
        // The runtime needs a loopback interface to start its local coordination service.
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            return;
        };
        let address = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
        drop(listener);

        let plugin = load_cpu_plugin().unwrap();
        thread::scope(|scope| {
            for index in 0..2 {
                let (plugin, address) = (&plugin, &address);
                scope.spawn(move || {
                    let runtime = DistributedRuntime::initialize(plugin, address, 2, index).unwrap();
                    let barrier = XlaProcessBarrier::new(runtime.clone());
                    assert_eq!((barrier.process_index(), barrier.process_count()), (index, 2));

                    // Both participants must reach each successive round of the same key.
                    for _ in 0..2 {
                        assert_eq!(barrier.wait("save_start", Some(Duration::from_secs(10))), Ok(()));
                    }

                    // The second process never announces this key. A zero timeout makes the lookup return immediately.
                    if index == 0 {
                        assert!(matches!(
                            barrier.wait("commit", Some(Duration::ZERO)),
                            Err(CheckpointError::Barrier { key, message })
                                if key == "commit" && message.starts_with("process 1 did not reach the barrier"),
                        ));
                    }

                    runtime.shutdown().unwrap();
                });
            }
        });
    }
}
