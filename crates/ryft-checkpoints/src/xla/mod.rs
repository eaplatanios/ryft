//! Save arrays from XLA devices and restore them on a different mesh or on the host. This module requires the `xla`
//! feature.
//!
//! Pair an [`XlaArrayHandler`] with an array format in [`ParameterizedHandler::new`](crate::ParameterizedHandler::new)
//! and pass the result to [`Context::new`](crate::Context::new). The [`ArrayCheckpoint`] stores each parameter as one
//! logical array, so you can choose its sharding when you load it. For example, you can save a matrix split by rows and
//! restore it split by columns. Each process reads just the ranges its devices need from each row.
//!
//! If no process holds the whole matrix, the processes must [save their shards together](shards). Configure
//! [`MultiprocessingOptions`] with a shared primary and an [`XlaProcessBarrier`] for the distributed runtime. Have
//! every process save the same steps to the same paths. End the job after a failed save because the processes may have
//! reached different [barrier rounds](crate::multiprocessing). Loading requires no barrier.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ryft_core::{
    Array as HostArray, ArrayAddressing, ArrayType, ConvertElementType, DeviceMesh, ParameterPath, Sharding, Typed,
    decode_logical_bytes,
};
use ryft_pjrt::KeyValueStore;
use ryft_xla::{Array, DistributedRuntime, Error as XlaError, Session};

use crate::arrays::convert_byte_order;
use crate::filesystems::read_buffer;
use crate::handlers::parameterized::resolve_array;
use crate::{
    ArrayCheckpoint, ArrayFormat, CheckpointError, CheckpointPath, MultiprocessingOptions, ParameterHandler,
    ParameterMetadata, ProcessBarrier,
};

pub mod shards;

/// A [`ParameterHandler`] that saves XLA [`Array`]s and restores them onto a [`DeviceMesh`].
///
/// The handler keeps a clone of the [`Session`] handle. You can use [`Context::save_async`](crate::Context::save_async)
/// and [`Context::load_async`](crate::Context::load_async) or their counterparts on
/// [`Checkpointer`](crate::training::Checkpointer) even after dropping the original handle.
///
/// When you pass a clone of the training state to a background save, the worker shares the arrays' device buffers.
/// Ryft skips [buffer donation](ryft_xla::CompilationOptions::with_donation_flags) for any array whose buffers are
/// still shared. The next step may need fresh buffers for its outputs, increasing peak device memory usage. If memory
/// is tight, wait for the save before starting that step or save synchronously.
///
/// # Restoring Arrays
///
/// By default, XLA uses the sharding in the requested type or replicates the array if the type has none. Use
/// [`Self::with_shardings`] to choose a runtime sharding for each parameter. Any layout in the requested type
/// is a device layout that the backend must support.
///
/// Each process reads its addressable shards in logical row-major order. Local replicas share each read. XLA finishes
/// uploading a [chunk](Self::with_chunk_byte_size) to all its local replicas before reading the next one. When data
/// types match, [`Array::from_host_chunk_reader`] passes the ranges of each strided upload to
/// [`ArrayCheckpoint::read_ranges_into`]. Safetensors can then read several ranges concurrently on an object store and
/// Zarr can combine rows from the same storage chunk. For data type conversion, [`Array::from_host_reader`] supplies
/// one contiguous range at a time.
///
/// # Saving Arrays
///
/// An independent save uses [`Array::copy_to_host`] for one complete array at a time. The process must have a local
/// copy of every contribution to that array. When several processes share a primary, each distinct rectangular slice
/// (a tile) has one writer. The sharding must describe [one value per slice](Sharding::holds_one_value_per_slice).
///
/// With [`ArrayFormat::shard_writer`] and [shared writes](crate::FileSystem::supports_shared_writes), each process
/// writes directly to disjoint ranges of the safetensors file or Zarr chunks. On object stores, processes can write
/// an array directly if each tile spans whole Zarr chunks. The default Zarr grid follows regular sharding along any
/// combination of dimensions, including smaller tiles at the edges. Other arrays need space for one temporary copy
/// on shared storage. Both save paths produce the same dense logical arrays for any mesh or backend.
#[derive(Clone)]
pub struct XlaArrayHandler {
    /// Session whose devices hold the arrays.
    session: Session,

    /// Devices that receive the restored shards.
    mesh: DeviceMesh,

    /// Chooses a runtime sharding for each parameter at load time.
    shardings: Arc<ShardingSelector>,

    /// Maximum number of bytes per chunk before and after data type conversion.
    chunk_byte_size: usize,
}

impl XlaArrayHandler {
    /// Creates a handler that restores arrays on `mesh`. It clones the `session` handle, sharing the same client,
    /// compilation cache and effect scope. Arrays whose type has no sharding are replicated across the mesh by default.
    #[inline]
    pub fn new(session: &Session, mesh: DeviceMesh) -> Self {
        Self { session: session.clone(), mesh, shardings: Arc::new(|_, _| None), chunk_byte_size: 64 * 1024 * 1024 }
    }

    /// Uses `shardings` to choose a runtime [`Sharding`] from each parameter's [`ParameterPath`] and requested type.
    /// For example, you can split large projection matrices across devices and replicate the biases. Clones of the
    /// handler share the callback and may call it concurrently. Use a `move` closure to capture an owned sharding.
    ///
    /// Return [`None`] to let [`Array::from_host_reader`] use the type's sharding or replicate an unsharded array.
    /// A selected sharding must match any sharding in the type after [removing auto axes](Sharding::without_auto_axes)
    /// from the selection. A conflict fails the restore.
    #[inline]
    pub fn with_shardings<F>(mut self, shardings: F) -> Self
    where
        F: 'static + Send + Sync + Fn(&ParameterPath, &ArrayType) -> Option<Sharding>,
    {
        self.shardings = Arc::new(shardings);
        self
    }

    /// Limits each transfer during a distributed save or restore to `chunk_byte_size` bytes (64 MiB by default).
    /// The transfer fails if one element in either the stored or requested data type exceeds the limit. For example,
    /// restoring `F64` as `F32` with a limit of 24 bytes transfers at most three elements at a time.
    ///
    /// A shard larger than the limit in either representation requires dense row-major device storage and a backend
    /// that supports partial transfers in the requested direction. Gathering a strided shard or converting elements may
    /// require several buffers of this size. Zarr chunk sizes and file system buffering are independent of this limit.
    /// An independent save still copies one whole array at a time.
    #[inline]
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: usize) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Returns the session handle the handler uses to restore arrays.
    #[inline]
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Returns the mesh used for restores.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Returns the maximum number of bytes per transfer during distributed saves and restores.
    #[inline]
    pub fn chunk_byte_size(&self) -> usize {
        self.chunk_byte_size
    }
}

impl ParameterHandler for XlaArrayHandler {
    type Parameter = Array;

    #[inline]
    fn r#type(&self, path: &ParameterPath, array: &Array) -> Result<ArrayType, CheckpointError> {
        let _ = path;
        Ok(ArrayType::new(array.data_type(), array.shape().into()))
    }

    #[inline]
    fn serialize<'o>(&self, path: &ParameterPath, array: &'o Array) -> Result<Cow<'o, HostArray>, CheckpointError> {
        array.copy_to_host().map(Cow::Owned).map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })
    }

    fn deserialize(&self, path: &ParameterPath, array: HostArray) -> Result<Array, CheckpointError> {
        let host_type = array.r#type();
        let sharding = (self.shardings)(path, &host_type);

        // XLA applies the requested layout on the device, so strip any padding and strides from the host input.
        let bytes = if host_type.has_contiguous_row_major_layout() {
            Cow::Borrowed(array.storage_bytes())
        } else {
            Cow::Owned(decode_logical_bytes(&host_type, array.storage_bytes())?)
        };

        Array::from_host_buffer(&self.session, host_type.into_owned(), self.mesh.clone(), sharding, bytes).map_err(
            |error| CheckpointError::ParameterConversion { path: path.to_string(), message: error.to_string() },
        )
    }

    #[inline]
    fn save_shards(
        &self,
        directory: &CheckpointPath,
        format: &dyn ArrayFormat,
        parameters: &[(ParameterMetadata, &Array)],
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<bool, CheckpointError> {
        shards::save(directory, format, parameters, self.chunk_byte_size, multiprocessing)?;
        Ok(true)
    }

    fn load_parameter(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn ArrayCheckpoint,
        name: &str,
        r#type: ArrayType,
    ) -> Result<Array, CheckpointError> {
        let descriptor = resolve_array(checkpoint, name, path, &r#type, true)?;
        let sharding = (self.shardings)(path, &r#type);
        let (stored, target) = (descriptor.data_type(), r#type.data_type());
        let stored_width = ArrayAddressing::element_byte_width_for_data_type(stored);
        let target_width = ArrayAddressing::element_byte_width_for_data_type(target);

        // XLA limits uploads in target bytes. Use the wider element to keep reads within budget when narrowing.
        let width = stored_width.max(target_width).max(1);
        if self.chunk_byte_size < width {
            return Err(CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: format!("restoring `{stored}` as `{target}` requires at least {width} bytes per chunk"),
            });
        }

        let limit = self.chunk_byte_size / width * target_width;
        let element_bytes = stored_width as u64;
        if stored == target {
            // Reuse the checkpoint's allocation for one span. For a strided shard, pass all ranges to the format
            // so it can combine adjacent reads in storage and gather directly into the upload buffer.
            Array::from_host_chunk_reader(&self.session, r#type, self.mesh.clone(), sharding, limit, |count, ranges| {
                let mut ranges =
                    ranges.map(|range| range.start as u64 * element_bytes..range.end as u64 * element_bytes).peekable();
                let first = ranges.peek().unwrap();
                let length = count * stored_width;
                let data = if first.end - first.start == length as u64 {
                    checkpoint.read_bytes(name, first.clone()).map_err(XlaError::custom)?
                } else {
                    let mut buffer = read_buffer(name, length).map_err(XlaError::custom)?;
                    checkpoint.read_ranges_into(name, &mut ranges, &mut buffer).map_err(XlaError::custom)?;
                    buffer
                };
                Ok(convert_byte_order(data, stored))
            })
        } else {
            // Convert each span before gathering the next so a strided shard needs no second full chunk of source data.
            Array::from_host_reader(&self.session, r#type, self.mesh.clone(), sharding, limit, |range| {
                let bytes = range.start as u64 * element_bytes..range.end as u64 * element_bytes;
                checkpoint
                    .read_bytes(name, bytes)
                    .and_then(|data| {
                        let data = convert_byte_order(data, stored);
                        let array = HostArray::new(ArrayType::new_static(stored, [range.len()]), data)?;
                        let converted = array.convert_element_type(target)?.shared_storage_bytes().clone();
                        Ok(Arc::unwrap_or_clone(converted))
                    })
                    .map_err(XlaError::custom)
            })
        }
        .map_err(|error| {
            // A read can fail after earlier chunks reached the device. Keep the original storage path and error.
            error.downcast_custom::<CheckpointError>().cloned().unwrap_or_else(|| {
                CheckpointError::ParameterConversion { path: path.to_string(), message: error.to_string() }
            })
        })
    }
}

/// The runtime's key-value store requires a finite wait even when the caller omits the timeout.
const DEFAULT_BARRIER_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);

/// A [`ProcessBarrier`] that waits for every process in a [`DistributedRuntime`] to reach the same round of a save.
///
/// Reuse one barrier per process across saves. Each [`wait`](ProcessBarrier::wait) starts a new round for its key. The
/// process announces its arrival in the coordination service's key-value store under the barrier key, round and process
/// index. The store never overwrites an announcement. Starting over with a new barrier would reuse old keys.
///
/// Every process must wait on the same keys the same number of times. A failed wait still advances the local round, so
/// end the job after a failed save. If you omit the timeout, the barrier allows 24 hours for all peers together. A zero
/// timeout checks only announcements already present.
pub struct XlaProcessBarrier {
    /// Runtime that supplies the process identities and the shared key-value store.
    runtime: DistributedRuntime,

    /// Number of waits started for each key, including failed waits.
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

    /// Returns the number of processes that must reach each round.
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

        // Reserve a fresh round before publishing. Release the lock before waiting on the store so other keys can make
        // progress.
        let round = {
            let mut rounds = self.rounds.lock().map_err(|_| CheckpointError::Barrier {
                key: key.to_string(),
                message: "the barrier lock was poisoned".to_string(),
            })?;
            let round = rounds.entry(key.to_string()).or_insert(0);
            *round += 1;
            *round
        };

        let store = self.runtime.key_value_store();
        let prefix = format!("ryft-checkpoints/barrier/{key}/{round}");
        store
            .put(format!("{}/{}", prefix, self.process_index()).as_bytes(), b"reached")
            .map_err(|error| CheckpointError::Barrier { key: key.to_string(), message: error.to_string() })?;

        // All peer lookups share one deadline. After it passes, a peer that has already announced can still count.
        for process_index in 0..self.process_count() {
            if process_index == self.process_index() {
                continue;
            }

            let peer = format!("{prefix}/{process_index}");
            let remaining = timeout.saturating_sub(start.elapsed());
            let result = if remaining.is_zero() {
                store.try_get(peer.as_bytes())
            } else {
                store.get(peer.as_bytes(), remaining)
            };

            result.map_err(|error| CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("process {process_index} did not reach the barrier: {error}"),
            })?;
        }

        Ok(())
    }
}

/// Chooses a runtime [`Sharding`] from a [`ParameterPath`] and requested type. Returning [`None`] leaves placement to
/// [`Array::from_host_reader`].
type ShardingSelector = dyn Fn(&ParameterPath, &ArrayType) -> Option<Sharding> + Send + Sync;

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, Layout, MeshAxis, MeshAxisType, Parameterized, ShardingDimension, TiledLayout};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};
    use ryft_xla::Platform;

    use crate::formats::tests::TestFormat;
    use crate::training::{Checkpointer, CheckpointerOptions};
    use crate::{ArraySpecification, Context, LocalProcessBarrier, ParameterizedHandler, SaveOptions};

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::HostArrayHandler;
    #[cfg(feature = "safetensors")]
    use crate::SafetensorsFormat;
    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::tests::RecordingFileSystem;

    #[cfg(all(feature = "object-store", any(feature = "safetensors", feature = "zarr")))]
    use crate::filesystems::objects::tests::test_object_store_root;
    #[cfg(all(feature = "object-store", feature = "zarr"))]
    use crate::metadata::read_json;

    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;

    use super::*;

    /// Measures how many bytes the writers staged before the primary removes the temporary files.
    #[cfg(all(feature = "object-store", feature = "zarr"))]
    #[derive(Debug)]
    struct RecordingBarrier {
        /// Barrier shared by the distributed CPU job.
        barrier: Arc<dyn ProcessBarrier>,

        /// Directory containing the temporary tiles and coordination markers.
        staging: CheckpointPath,

        /// Total size of the temporary tiles, excluding coordination markers.
        bytes: Mutex<Option<u64>>,
    }

    #[cfg(all(feature = "object-store", feature = "zarr"))]
    impl ProcessBarrier for RecordingBarrier {
        fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
            self.barrier.wait(key, timeout)?;
            if key.starts_with("prepared:") {
                let mut bytes = 0;
                for name in self.staging.list()? {
                    let path = self.staging.join(name);
                    if !path.is_directory()? {
                        bytes += path.size()?;
                    }
                }
                *self.bytes.lock().unwrap() = Some(bytes);
            }
            Ok(())
        }
    }

    /// Runs both participants of a distributed CPU job on separate threads. Skips the test if loopback is unavailable.
    fn with_two_processes(test: impl Fn(usize, &DistributedRuntime) + Sync) {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            return;
        };
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);

        let plugin = load_cpu_plugin().unwrap();
        thread::scope(|scope| {
            for index in 0..2 {
                let (plugin, address, test) = (&plugin, &address, &test);
                scope.spawn(move || {
                    let runtime = DistributedRuntime::initialize(plugin, address, 2, index).unwrap();
                    test(index, &runtime);
                    runtime.shutdown().unwrap();
                });
            }
        });
    }

    #[test]
    fn test_xla_array_handler_with_shardings() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_shardings({
            let sharding = sharding.clone();
            move |_, _| Some(sharding.clone())
        });

        // The handler must keep the session alive even before any array holds a handle to it.
        drop(session);
        let host = HostArray::vector(vec![1i32, 2, 3, 4]).unwrap();
        let state = handler.deserialize(&ParameterPath::root(), host.clone()).unwrap();
        let structure = host.r#type().into_owned();
        let timeout = Some(Duration::from_secs(10));
        let formats: &[Arc<dyn ArrayFormat>] = &[
            Arc::new(TestFormat),
            #[cfg(feature = "safetensors")]
            Arc::new(SafetensorsFormat),
            #[cfg(feature = "zarr")]
            Arc::new(ZarrFormat::new()),
        ];
        for format in formats {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("checkpoint");
            let context = Context::new(ParameterizedHandler::new(handler.clone(), format.clone()));
            let mut save = context.save_async(&path, state.clone(), SaveOptions::new()).unwrap();
            assert_eq!(save.result(timeout), Ok(()));
            let mut load = context.load_async(&path, structure.clone()).unwrap();
            let restored = load.result(timeout).unwrap();
            assert_eq!(restored.copy_to_host().unwrap(), host);
            assert_eq!(restored.sharding(), &sharding);

            // Selecting the latest step joins the save. The load owns everything it needs after the run closes.
            let mut checkpointer =
                Checkpointer::new(directory.path().join("run"), context, CheckpointerOptions::new()).unwrap();
            assert_eq!(checkpointer.save_async(1, state.clone(), SaveOptions::new()), Ok(true));
            let mut load = checkpointer.load_async(None, structure.clone()).unwrap();
            checkpointer.close().unwrap();
            let restored = load.result(timeout).unwrap();
            assert_eq!(restored.copy_to_host().unwrap(), host);
            assert_eq!(restored.sharding(), &sharding);
        }
    }

    #[test]
    fn test_xla_array_handler_with_chunk_byte_size() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(3);
        assert_eq!(handler.chunk_byte_size(), 3);

        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let vector = HostArray::vector(vec![1i32, 2]).unwrap();
        let r#type = vector.r#type().into_owned();
        let specification = ArraySpecification::new("vector", r#type.clone());
        TestFormat.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&vector))).unwrap();
        let checkpoint = TestFormat.open(&directory).unwrap();
        let path = ParameterPath::root();
        assert_eq!(
            handler.load_parameter(&path, checkpoint.as_ref(), "vector", r#type.clone()).map(|_| ()),
            Err(CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "restoring `i32` as `i32` requires at least 4 bytes per chunk".to_string(),
            }),
        );

        // Truncate the second element so the first upload succeeds. The next read must retain its path and message.
        directory.join("array_0").write(&1i32.to_le_bytes()).unwrap();
        let handler = handler.with_chunk_byte_size(4);
        assert_eq!(
            handler.load_parameter(&path, checkpoint.as_ref(), "vector", r#type).map(|_| ()),
            Err(checkpoint.read_bytes("vector", 4..8).unwrap_err()),
        );
    }

    #[test]
    fn test_xla_array_handler_deserialize() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let device_count = session.devices().unwrap().len().min(2);
        let mesh = session.mesh([MeshAxis::new("device", device_count, MeshAxisType::Explicit).unwrap()]).unwrap();
        // The matrix is stored by column. Uploading its storage bytes in row order would transpose it.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let matrix_type = ArrayType::new_static(DataType::U8, [2, 2]).with_layout(layout);
        let matrix = HostArray::new(matrix_type, vec![1, 3, 2, 4]).unwrap();
        let vector = HostArray::vector(vec![5i32, 6, 7]).unwrap();
        let host = (matrix, vec![vector.clone()]);

        // Shard the rows of the matrix along an explicit axis and let the vector use the replicated default.
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["device"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone()).with_shardings({
            let sharding = sharding.clone();
            move |path, r#type| (path.to_string() == "$.0" && r#type.rank() == 2).then(|| sharding.clone())
        });
        assert!(std::ptr::eq(handler.session().client(), session.client()));
        assert_eq!(handler.mesh(), &mesh);

        let device = host.try_map_named_parameters(|path, array| handler.deserialize(path, array)).unwrap();
        assert_eq!(device.0.sharding(), &sharding);
        assert_eq!(device.1[0].sharding(), &Sharding::replicated(mesh.logical_mesh().clone(), 1));

        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)));
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        context.save(&path, &device, &SaveOptions::default()).unwrap();

        let structure = (ArrayType::new_static(DataType::U8, [2, 2]), vec![ArrayType::new_static(DataType::I32, [3])]);
        let loaded = context.load(&path, structure).unwrap();
        assert_eq!(loaded.0.copy_to_host().unwrap(), HostArray::matrix(2, 2, vec![1u8, 2, 3, 4]).unwrap());
        assert_eq!(loaded.1[0].copy_to_host().unwrap(), vector);
        assert_eq!(loaded.0.sharding(), &sharding);
    }

    #[test]
    fn test_xla_array_handler_save_shards_invalid_options() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(3);
        let path = ParameterPath::root().field("step");
        let step = handler.deserialize(&path, HostArray::scalar(1i32).unwrap()).unwrap();
        let parameters = [(ParameterMetadata::new(path, DataType::I32, []), &step)];
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = MultiprocessingOptions::default();
        assert_eq!(
            handler.save_shards(&directory, &TestFormat, &parameters, &options),
            Err(CheckpointError::InvalidArgument {
                message: "saving distributed shards requires a shared primary process and a barrier".to_string(),
            }),
        );

        let options = options.with_barrier(Arc::new(LocalProcessBarrier::new(1)));
        assert_eq!(
            handler.save_shards(&directory, &TestFormat, &parameters, &options),
            Err(CheckpointError::ParameterConversion {
                path: "$.step".to_string(),
                message: "cannot store `i32` in 3-byte chunks".to_string(),
            }),
        );
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_xla_array_handler_save_shards() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        #[cfg(feature = "object-store")]
        let storage = test_object_store_root();

        with_two_processes(|index, runtime| {
            let options = CpuClientOptions { device_count: Some(1), ..Default::default() };
            let session = Session::builder()
                .platform(Platform::Cpu)
                .client_options(ClientOptions::CPU(options))
                .distributed_runtime(runtime.clone())
                .build()
                .unwrap();
            let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            let sharding = Sharding::new(
                mesh.logical_mesh().clone(),
                vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
            )
            .unwrap();

            // Each process supplies its own columns and rows. Both hold the scalar and the empty vector.
            let columns: &[u8] = if index == 0 { &[0, 1, 2, 5, 6, 7, 10, 11, 12] } else { &[3, 4, 8, 9, 13, 14] };
            let device = session.addressable_devices().unwrap()[0].id();
            let rows = if index == 0 { 0u16..6 } else { 6u16..10 };
            let bytes = rows.flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
            let split = Sharding::new(
                mesh.logical_mesh().clone(),
                vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
            )
            .unwrap();
            let matrix = ArrayType::new_static(DataType::U8, [3, 5]);
            let weights = ArrayType::new_static(DataType::U16, [5, 2]);
            let scalar = ArrayType::scalar(DataType::U8);
            let empty = ArrayType::new_static(DataType::U8, [0]);
            let state = (
                Array::from_host_shards(&session, matrix.clone(), mesh.clone(), Some(sharding), [(device, columns)])
                    .unwrap(),
                Array::from_host_shards(
                    &session,
                    weights.clone(),
                    mesh.clone(),
                    Some(split),
                    [(device, bytes.as_slice())],
                )
                .unwrap(),
                Array::from_host_buffer(&session, scalar.clone(), mesh.clone(), None, [42]).unwrap(),
                Array::from_host_buffer(&session, empty.clone(), mesh.clone(), None, []).unwrap(),
            );

            // A local job cannot claim ownership of shards that belong to the other runtime participant.
            let local = MultiprocessingOptions::default().with_barrier(Arc::new(LocalProcessBarrier::new(1)));
            let parameters = [(ParameterMetadata::new(ParameterPath::root(), DataType::U8, [3, 5]), &state.0)];
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_chunk_byte_size(6);
            let local_path = CheckpointPath::local(directory.path().join(format!("local-{index}")));
            assert_eq!(
                handler.save_shards(&local_path, &TestFormat, &parameters, &local),
                Err(CheckpointError::ParameterConversion {
                    path: "$".to_string(),
                    message: "the saving processes must match the distributed XLA runtime".to_string(),
                }),
            );

            let multiprocessing = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_primary_process(Some(1))
                .unwrap()
                .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())))
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let formats: &[Arc<dyn ArrayFormat>] = &[
                #[cfg(feature = "safetensors")]
                Arc::new(SafetensorsFormat),
                #[cfg(feature = "zarr")]
                Arc::new(ZarrFormat::new().with_chunk_byte_size(Some(10))),
            ];
            for format in formats {
                let path = CheckpointPath::new(filesystem.clone(), directory.path().join(format.name()));

                // A six-byte readback can span rows or cross the boundary between two eight-byte Zarr chunks.
                let context = Context::new(ParameterizedHandler::new(handler.clone(), format.clone()))
                    .with_multiprocessing_options(multiprocessing.clone());
                let mut save = context.save_async(&path, state.clone(), SaveOptions::new()).unwrap();
                assert_eq!(save.result(Some(Duration::from_secs(30))), Ok(()));

                // Direct writes need no reads to assemble shared files or chunks. Only the safetensors header length
                // needs a read.
                if multiprocessing.is_primary() {
                    let reads = filesystem.take_reads();
                    #[cfg(feature = "safetensors")]
                    if format.name() == SafetensorsFormat.name() {
                        assert_eq!(reads.len(), 1);
                        assert!(reads[0].0.ends_with(SafetensorsFormat::FILE_NAME));
                        assert_eq!(reads[0].1, 0..8);
                    } else {
                        assert!(reads.is_empty());
                    }
                    #[cfg(not(feature = "safetensors"))]
                    assert!(reads.is_empty());
                }

                // The published files need no device mesh, with either atomic renames or commit files.
                let check = |path: &CheckpointPath| {
                    assert_eq!(path.join("state/_shards").exists(), Ok(false));
                    let host = Context::new(ParameterizedHandler::new(HostArrayHandler, format.clone()));
                    let types = (matrix.clone(), weights.clone(), scalar.clone(), empty.clone());
                    assert_eq!(
                        host.load(path, types),
                        Ok((
                            HostArray::matrix(3, 5, (0u8..15).collect()).unwrap(),
                            HostArray::matrix(5, 2, (0u16..10).collect()).unwrap(),
                            HostArray::scalar(42u8).unwrap(),
                            HostArray::vector(Vec::<u8>::new()).unwrap(),
                        )),
                    );
                };
                if multiprocessing.is_primary() {
                    check(&CheckpointPath::local(path.path()));
                }
                #[cfg(feature = "object-store")]
                {
                    let path = storage.join(format.name());
                    assert_eq!(context.save(&path, &state, &SaveOptions::default()), Ok(()));
                    if multiprocessing.is_primary() {
                        check(&path);
                    }
                }
            }

            // Each row occupies four bytes. The default puts one shard in each chunk and pads the last by one row. Five
            // bytes fit one row. Eight-byte chunks cross the shard boundary at byte 12, so all 20 bytes must pass
            // through staging.
            #[cfg(all(feature = "object-store", feature = "zarr"))]
            for (size, rows, staged) in [(None, 3, 0), (Some(5), 1, 0), (Some(8), 2, 20)] {
                let path = storage.join(format!("rows-{rows}"));
                let barrier = Arc::new(RecordingBarrier {
                    barrier: multiprocessing.barrier().unwrap().clone(),
                    staging: path.join("state/_shards"),
                    bytes: Mutex::new(None),
                });
                let format = Arc::new(ZarrFormat::new().with_chunk_byte_size(size));
                let context = Context::new(ParameterizedHandler::new(handler.clone(), format.clone()))
                    .with_multiprocessing_options(multiprocessing.clone().with_barrier(barrier.clone()));
                let values = (state.1.clone(), state.2.clone(), state.3.clone());
                assert_eq!(context.save(&path, &values, &SaveOptions::default()), Ok(()));
                assert_eq!(*barrier.bytes.lock().unwrap(), Some(staged));
                if multiprocessing.is_primary() {
                    let metadata: serde_json::Value = read_json(&path.join("state/$.0/zarr.json")).unwrap();
                    assert_eq!(metadata["chunk_grid"]["configuration"]["chunk_shape"], serde_json::json!([rows, 2]));

                    let host = Context::new(ParameterizedHandler::new(HostArrayHandler, format));
                    let types = (weights.clone(), scalar.clone(), empty.clone());
                    let restored = host.load(&path, types).unwrap();
                    assert_eq!(restored.0, HostArray::matrix(5, 2, (0u16..10).collect()).unwrap());
                    assert_eq!(restored.1, HostArray::scalar(42u8).unwrap());
                }
            }

            // The writers disagree on chunk boundaries. Publishing either layout could leave gaps in the matrix.
            #[cfg(feature = "zarr")]
            {
                let path = directory.path().join("inconsistent");
                let format = ZarrFormat::new().with_chunk_byte_size(Some([5, 15][index]));
                let context =
                    Context::new(ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(format)))
                        .with_multiprocessing_options(multiprocessing.clone());
                let error = context.save(&path, &state, &SaveOptions::default()).unwrap_err();
                if multiprocessing.is_primary() {
                    let staging = CheckpointPath::local(&path).temporary_path().join("state/_shards");
                    assert_eq!(
                        error,
                        CheckpointError::InvalidArgument {
                            message: format!(
                                "processes did not complete `prepared` with the same shards and layout for `{staging}`",
                            ),
                        },
                    );
                    assert!(!path.exists());
                }
            }
        });
    }

    #[cfg(all(feature = "object-store", feature = "zarr"))]
    #[test]
    fn test_xla_array_handler_save_shards_multidimensional() {
        let path = test_object_store_root().join("grid");
        with_two_processes(|index, runtime| {
            let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
            let session = Session::builder()
                .platform(Platform::Cpu)
                .client_options(ClientOptions::CPU(options))
                .distributed_runtime(runtime.clone())
                .build()
                .unwrap();
            let mesh = session
                .mesh([
                    MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
                    MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
                ])
                .unwrap();
            let sharding = Sharding::new(
                mesh.logical_mesh().clone(),
                vec![
                    ShardingDimension::replicated(),
                    ShardingDimension::sharded(["x"]),
                    ShardingDimension::sharded(["y"]),
                ],
            )
            .unwrap();
            let r#type = ArrayType::new_static(DataType::U8, [2, 3, 5]).with_sharding(sharding).unwrap();
            let values = (1u8..=30).collect::<Vec<_>>();
            let array = Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, &values).unwrap();

            // Five-byte transfers cut across rows and planes. Both inner dimensions have shorter edge shards, so the
            // corner chunk needs padding along both dimensions even though it has a single writer.
            let barrier = Arc::new(RecordingBarrier {
                barrier: Arc::new(XlaProcessBarrier::new(runtime.clone())),
                staging: path.join("state/_shards"),
                bytes: Mutex::new(None),
            });
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(5);
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(ZarrFormat::new())))
                .with_multiprocessing_options(processes);
            assert_eq!(context.save(&path, &array, &SaveOptions::default()), Ok(()));
            assert_eq!(*barrier.bytes.lock().unwrap(), Some(0));
            assert_eq!(path.join("state/$/c/0/1/1").read(), Ok(vec![14, 15, 0, 0, 0, 0, 29, 30, 0, 0, 0, 0]));

            let restored = context.load(&path, r#type).unwrap();
            assert_eq!(restored.sharding(), array.sharding());
            for (actual, expected) in restored.addressable_shards().zip(array.addressable_shards()) {
                assert_eq!(actual.copy_to_host_bytes().unwrap(), expected.copy_to_host_bytes().unwrap());
            }
        });
    }

    #[test]
    fn test_xla_array_handler_save_shards_varying_manual_axis() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let devices = session.addressable_devices().unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["m"]).unwrap();

        // Only the second process sees two different values for one slice. Its missing marker must prevent the primary
        // from publishing the complete array it has already staged.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |index, sharding, value| {
            let shards = [(devices[0].id(), &[1u8]), (devices[1].id(), &[value])];
            let r#type = ArrayType::new_static(DataType::U8, [1]);
            let array = Array::from_host_shards(&session, r#type, mesh.clone(), Some(sharding), shards).unwrap();
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(5)));
            let handler = XlaArrayHandler::new(&session, mesh.clone());
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)))
                .with_multiprocessing_options(processes);
            context.save(&path, &array, &SaveOptions::default())
        };
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(0, replicated, 1));
            assert_eq!(
                run(1, varying, 2),
                Err(CheckpointError::ParameterConversion {
                    path: "$".to_string(),
                    message: "distributed saving requires a single value per slice".to_string(),
                }),
            );
            let staging = CheckpointPath::local(&path).temporary_path().join("state/_shards");
            assert_eq!(
                primary.join().unwrap(),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "processes did not complete `prepared` with the same shards and layout for `{staging}`"
                    ),
                }),
            );
            assert_eq!(staging.exists(), Ok(false));
        });
        assert!(!path.exists());
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_xla_array_handler_load_parameter() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        let matrix = HostArray::matrix(3, 7, (0..21).map(f64::from).collect::<Vec<_>>()).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [3, 7]).with_sharding(sharding.clone()).unwrap();

        // The larger shard has four columns. A 24-byte transfer fits six converted `F32` values but only three stored
        // `F64` values, so even one row of that shard must span multiple transfers.
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(24);
        let load_parameter = |format: &dyn ArrayFormat| {
            let directory = tempfile::tempdir().unwrap();
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = CheckpointPath::new(filesystem.clone(), directory.path());
            let specification = ArraySpecification::new("matrix", matrix.r#type().into_owned());
            format.write(&path, &[specification], &mut |_| Ok(Cow::Borrowed(&matrix))).unwrap();
            let checkpoint = format.open(&path).unwrap();
            filesystem.take_reads();

            let path = ParameterPath::root();
            let wrong_shape = ArrayType::new_static(DataType::F32, [3, 2]);
            assert_eq!(
                handler.load_parameter(&path, checkpoint.as_ref(), "matrix", wrong_shape).map(|_| ()),
                Err(CheckpointError::InvalidArray {
                    name: "matrix".to_string(),
                    message: "parameter `$` must have type `f32[3, 2]` but the stored array has type `f64[3, 7]`"
                        .to_string(),
                }),
            );
            assert!(filesystem.take_reads().is_empty());

            let restored = handler.load_parameter(&path, checkpoint.as_ref(), "matrix", r#type.clone()).unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix.convert_element_type(DataType::F32).unwrap());

            // Reading full rows for each shard would duplicate columns. Reading the whole last Zarr chunk would include
            // padding. Either mistake increases the total beyond the matrix's logical size.
            let reads = filesystem.take_reads();
            assert!(reads.iter().all(|(_, range)| range.end - range.start <= 24));
            assert_eq!(
                reads.iter().map(|(_, range)| range.end - range.start).sum::<u64>(),
                matrix.storage_bytes().len() as u64
            );
        };

        #[cfg(feature = "safetensors")]
        load_parameter(&SafetensorsFormat);
        #[cfg(feature = "zarr")]
        load_parameter(&ZarrFormat::new().with_chunk_byte_size(Some(112)));

        // With matching types an upload can gather the tail of one row and the start of the next concurrently.
        #[cfg(all(feature = "safetensors", feature = "object-store"))]
        {
            let directory = test_object_store_root();
            let stored = matrix.r#type().into_owned();
            let specification = ArraySpecification::new("matrix", stored.clone());
            SafetensorsFormat.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&matrix))).unwrap();
            let checkpoint = SafetensorsFormat.open(&directory).unwrap();
            let target = stored.with_sharding(sharding.clone()).unwrap();
            let restored =
                handler.load_parameter(&ParameterPath::root(), checkpoint.as_ref(), "matrix", target).unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix);
        }
    }

    #[test]
    fn test_xla_process_barrier_wait() {
        with_two_processes(|index, runtime| {
            let barrier = XlaProcessBarrier::new(runtime.clone());
            assert_eq!((barrier.process_index(), barrier.process_count()), (index, 2));
            assert_eq!(
                format!("{barrier:?}"),
                format!("XlaProcessBarrier {{ process_index: {index}, process_count: 2, .. }}"),
            );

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
        });
    }
}
