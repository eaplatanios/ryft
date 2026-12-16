//! Saving and restoring arrays on XLA devices with the `xla` feature.
//!
//! Pass an [`XlaArrayHandler`] to a [`Context`](crate::Context) to restore parameters on a device mesh. Each process
//! reads only the ranges that its local shards need, using the same [`Checkpoint`] as a host restore. Processes saving
//! together write their local tiles to a shared checkpoint. The handler borrows its session, so it supports synchronous
//! saves and loads only.
//!
//! [`XlaProcessBarrier`] synchronizes the processes of a distributed XLA runtime while they save one checkpoint
//! together (refer to [`MultiprocessingOptions`]). It uses the key value store of the runtime's coordination service.
//! Every process counts how often it has waited at each key, and the processes meet at equal counts. A save that fails
//! in one process can leave the counts out of sync. End the job after a failed save (refer to the
//! [`multiprocessing`](crate::multiprocessing) module).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Display, Formatter};
use std::ops::Range;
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
    ArrayFormat, Checkpoint, CheckpointError, CheckpointPath, MultiprocessingOptions, ParameterHandler,
    ParameterMetadata, ProcessBarrier,
};

pub mod shards;

// TODO(eaplatanios): Review this module.

/// [`ParameterHandler`] for XLA [`Array`]s on a single [`DeviceMesh`].
///
/// Loading uses the sharding selected by [`Self::with_shardings`]. Without a selection, XLA uses the sharding of the
/// requested type or replicates the array if the type has none. Each process reads the elements of its addressable
/// shards in logical row-major order, converting and uploading them in bounded chunks. A layout in the requested type
/// is a device layout and must be supported by the backend.
///
/// When the data types match, [`Array::from_host_chunk_reader`] lets the checkpoint read all the ranges of a transfer
/// together. Conversions use [`Array::from_host_reader`] to convert one contiguous range at a time.
///
/// When multiple processes share a primary, each distinct tile has one writer. With [`ArrayFormat::shard_writer`] and
/// [shared writes](crate::FileSystem::supports_shared_writes), each process writes directly to disjoint ranges of the
/// safetensors file or Zarr chunks. On object stores, processes can write an array directly if each tile spans whole
/// Zarr chunks. The default Zarr grid follows regular sharding along any combination of dimensions, including smaller
/// tiles at the edges. Other arrays require space for one temporary copy on shared storage. The sharding must describe
/// one value per slice (refer to [`Sharding::holds_one_value_per_slice`]).
///
/// Independent saves use [`Array::copy_to_host`] for one complete array at a time. Both paths store the same dense
/// logical arrays, so a checkpoint can be loaded onto another mesh or backend.
pub struct XlaArrayHandler<'s> {
    /// Session whose devices hold the arrays.
    session: &'s Session,

    /// Mesh that loaded arrays are placed on.
    mesh: DeviceMesh,

    /// Selector of the runtime sharding of every loaded array.
    shardings: Box<ShardingSelector<'s>>,

    /// Maximum number of bytes per chunk before and after data type conversion.
    chunk_byte_size: usize,
}

impl<'s> XlaArrayHandler<'s> {
    /// Creates a new [`XlaArrayHandler`] that replicates arrays across `mesh` when their type has no sharding.
    ///
    /// # Parameters
    ///
    ///   - `session`: Session whose devices hold the arrays.
    ///   - `mesh`: Mesh that loaded arrays are placed on.
    #[inline]
    pub fn new(session: &'s Session, mesh: DeviceMesh) -> Self {
        Self { session, mesh, shardings: Box::new(|_, _| None), chunk_byte_size: 64 * 1024 * 1024 }
    }

    /// Returns this handler with `shardings` selecting a runtime [`Sharding`] for each array from its [`ParameterPath`]
    /// and requested type (e.g., to split the leading dimension of large projections across devices). Returning
    /// [`None`] leaves placement to [`Array::from_host_reader`].
    #[inline]
    pub fn with_shardings<F: 's + Fn(&ParameterPath, &ArrayType) -> Option<Sharding>>(mut self, shardings: F) -> Self {
        self.shardings = Box::new(shardings);
        self
    }

    /// Limits each transfer during a distributed save or a restore to `chunk_byte_size` bytes (64 MiB by default). The
    /// limit must fit one element of both the stored and the requested data type. Gathering a strided shard or
    /// converting elements may require several buffers of this size. The limit is independent of Zarr chunk sizes and
    /// any buffering by the file system.
    ///
    /// A shard larger than the limit in either representation requires dense row-major device storage and a backend
    /// that supports partial transfers in the requested direction.
    #[inline]
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: usize) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Returns the session whose devices hold the arrays.
    #[inline]
    pub fn session(&self) -> &'s Session {
        self.session
    }

    /// Returns the mesh that loaded arrays are placed on.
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

impl ParameterHandler for XlaArrayHandler<'_> {
    type Parameter = Array;

    #[inline]
    fn r#type(&self, path: &ParameterPath, array: &Array) -> Result<ArrayType, CheckpointError> {
        let _ = path;
        Ok(ArrayType::new(array.data_type(), array.shape().into()))
    }

    fn serialize<'o>(&self, path: &ParameterPath, array: &'o Array) -> Result<Cow<'o, HostArray>, CheckpointError> {
        let host = array.copy_to_host().map_err(|error| conversion_error(path, error))?;
        Ok(Cow::Owned(host))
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
            .map_err(|error| conversion_error(path, error))
    }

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

    fn restore(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn Checkpoint,
        name: &str,
        r#type: ArrayType,
    ) -> Result<Array, CheckpointError> {
        let descriptor = resolve_array(checkpoint, name, path, &r#type, true)?;
        let sharding = (self.shardings)(path, &r#type);
        let (stored, target) = (descriptor.data_type(), r#type.data_type());
        let stored_width = ArrayAddressing::element_byte_width_for_data_type(stored);
        let target_width = ArrayAddressing::element_byte_width_for_data_type(target);

        // XLA requests ranges of target elements. Bound the stored bytes too when the conversion narrows them.
        let width = stored_width.max(target_width).max(1);
        if self.chunk_byte_size < width {
            return Err(conversion_error(
                path,
                format!("restoring `{stored}` as `{target}` requires at least {width} bytes per chunk"),
            ));
        }

        let limit = self.chunk_byte_size / width * target_width;
        let byte_range =
            |range: Range<usize>| range.start as u64 * stored_width as u64..range.end as u64 * stored_width as u64;
        if stored == target {
            // A single span can reuse the allocation returned by the checkpoint. Otherwise gather directly
            // into the upload buffer, giving the format all the ranges that belong to this transfer.
            Array::from_host_chunk_reader(self.session, r#type, self.mesh.clone(), sharding, limit, |count, ranges| {
                let mut ranges = ranges.map(byte_range).peekable();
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
            // Convert one span at a time so narrowing a strided shard needs no full source chunk.
            let read = |range: Range<usize>| -> Result<Vec<u8>, CheckpointError> {
                let count = range.len();
                let data = convert_byte_order(checkpoint.read_bytes(name, byte_range(range))?, stored);
                let array = HostArray::new(ArrayType::new_static(stored, [count]), data)?;
                let converted = array.convert_element_type(target)?.shared_storage_bytes().clone();
                Ok(Arc::unwrap_or_clone(converted))
            };
            Array::from_host_reader(self.session, r#type, self.mesh.clone(), sharding, limit, |range| {
                read(range).map_err(XlaError::custom)
            })
        }
        .map_err(|error| {
            error.downcast_custom::<CheckpointError>().cloned().unwrap_or_else(|| conversion_error(path, error))
        })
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

/// Function that selects the runtime [`Sharding`] of a loaded array from its [`ParameterPath`] and requested type, or
/// [`None`] to use the placement that [`Array::from_host_reader`] infers from the type.
type ShardingSelector<'s> = dyn Fn(&ParameterPath, &ArrayType) -> Option<Sharding> + 's;

/// Returns the [`CheckpointError`] for a failed conversion of the parameter at `path`.
fn conversion_error<E: Display>(path: &ParameterPath, error: E) -> CheckpointError {
    CheckpointError::ParameterConversion { path: path.to_string(), message: error.to_string() }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, MeshAxis, MeshAxisType, Parameterized, ShardingDimension};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};
    use ryft_xla::Platform;

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::HostArrayHandler;
    #[cfg(feature = "safetensors")]
    use crate::SafetensorsFormat;
    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
    #[cfg(all(feature = "object-store", any(feature = "safetensors", feature = "zarr")))]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::formats::tests::TestFormat;
    #[cfg(all(feature = "object-store", feature = "zarr"))]
    use crate::metadata::read_json;
    use crate::paths::temporary_path;
    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::tests::RecordingFileSystem;
    use crate::{ArraySpecification, Context, LocalProcessBarrier, SaveOptions, load, save};

    use super::*;

    /// Counts staged payload bytes after all processes have prepared their writes and before cleanup.
    #[cfg(all(feature = "object-store", feature = "zarr"))]
    #[derive(Debug)]
    struct RecordingBarrier {
        /// Barrier of the distributed CPU job.
        barrier: Arc<dyn ProcessBarrier>,

        /// Temporary directory of the parameter structure.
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

    /// Runs the two participants of a distributed CPU job on separate threads when loopback is available.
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
            handler.restore(&path, checkpoint.as_ref(), "vector", r#type.clone()).map(|_| ()),
            Err(CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "restoring `i32` as `i32` requires at least 4 bytes per chunk".to_string(),
            }),
        );

        // A storage error after the first upload must reach the caller with its original path and message.
        directory.join("array_0").write(&1i32.to_le_bytes()).unwrap();
        let handler = handler.with_chunk_byte_size(4);
        assert_eq!(
            handler.restore(&path, checkpoint.as_ref(), "vector", r#type).map(|_| ()),
            Err(checkpoint.read_bytes("vector", 4..8).unwrap_err()),
        );
    }

    #[test]
    fn test_xla_array_handler_deserialize() {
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
        let handler = XlaArrayHandler::new(&session, mesh.clone()).with_shardings({
            let sharding = sharding.clone();
            move |path, r#type| (path.to_string() == "$.0" && r#type.rank() == 2).then(|| sharding.clone())
        });
        assert_eq!(handler.mesh(), &mesh);

        let device = host.try_map_named_parameters(|path, array| handler.deserialize(path, array)).unwrap();
        assert_eq!(device.0.sharding(), &sharding);
        assert_eq!(device.1[0].sharding(), &Sharding::replicated(mesh.logical_mesh().clone(), 1));

        let context = Context::new(handler, Arc::new(TestFormat));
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

                // A single six-byte readback may span rows, or straddle the boundary of two eight-byte chunks.
                let handler = XlaArrayHandler::new(&session, mesh.clone()).with_chunk_byte_size(6);
                let context =
                    Context::new(handler, format.clone()).with_multiprocessing_options(multiprocessing.clone());
                assert_eq!(save(&path, &state, &SaveOptions::default(), &context), Ok(()));

                // Each process writes its columns directly, even where they share a file or a Zarr chunk.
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
                    let host = Context::new(HostArrayHandler, format.clone());
                    let types = (matrix.clone(), weights.clone(), scalar.clone(), empty.clone());
                    assert_eq!(
                        load(path, types, &host),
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
                    assert_eq!(save(&path, &state, &SaveOptions::default(), &context), Ok(()));
                    if multiprocessing.is_primary() {
                        check(&path);
                    }
                }
            }

            // The default places one shard in each chunk, with four bytes of padding in the last chunk. A five-byte
            // budget fits one row per chunk. Eight-byte chunks cross the shard boundary at byte 12.
            #[cfg(all(feature = "object-store", feature = "zarr"))]
            for (size, rows, staged) in [(None, 3, 0), (Some(5), 1, 0), (Some(8), 2, 20)] {
                let path = storage.join(format!("rows-{rows}"));
                let barrier = Arc::new(RecordingBarrier {
                    barrier: multiprocessing.barrier().unwrap().clone(),
                    staging: path.join("state/_shards"),
                    bytes: Mutex::new(None),
                });
                let format = Arc::new(ZarrFormat::new().with_chunk_byte_size(size));
                let handler = XlaArrayHandler::new(&session, mesh.clone()).with_chunk_byte_size(6);
                let context = Context::new(handler, format.clone())
                    .with_multiprocessing_options(multiprocessing.clone().with_barrier(barrier.clone()));
                let values = (state.1.clone(), state.2.clone(), state.3.clone());
                assert_eq!(save(&path, &values, &SaveOptions::default(), &context), Ok(()));
                assert_eq!(*barrier.bytes.lock().unwrap(), Some(staged));
                if multiprocessing.is_primary() {
                    let metadata: serde_json::Value = read_json(&path.join("state/$.0/zarr.json")).unwrap();
                    assert_eq!(metadata["chunk_grid"]["configuration"]["chunk_shape"], serde_json::json!([rows, 2]));

                    let host = Context::new(HostArrayHandler, format);
                    let types = (weights.clone(), scalar.clone(), empty.clone());
                    let restored = load(&path, types, &host).unwrap();
                    assert_eq!(restored.0, HostArray::matrix(5, 2, (0u16..10).collect()).unwrap());
                    assert_eq!(restored.1, HostArray::scalar(42u8).unwrap());
                }
            }

            // Different chunk layouts would assign different parts of the matrix to the two writers.
            #[cfg(feature = "zarr")]
            {
                let path = directory.path().join("inconsistent");
                let format = ZarrFormat::new().with_chunk_byte_size(Some([5, 15][index]));
                let context = Context::new(XlaArrayHandler::new(&session, mesh), Arc::new(format))
                    .with_multiprocessing_options(multiprocessing.clone());
                let error = save(&path, &state, &SaveOptions::default(), &context).unwrap_err();
                if multiprocessing.is_primary() {
                    assert!(matches!(
                        error,
                        CheckpointError::InvalidArgument { message } if message.contains("the same shards and layout")
                    ));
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

            // Both inner dimensions have shorter edge shards. Five-byte transfers cut across rows and planes.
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
            let context = Context::new(handler, Arc::new(ZarrFormat::new())).with_multiprocessing_options(processes);
            assert_eq!(save(&path, &array, &SaveOptions::default(), &context), Ok(()));
            assert_eq!(*barrier.bytes.lock().unwrap(), Some(0));
            assert_eq!(path.join("state/$/c/0/1/1").read(), Ok(vec![14, 15, 0, 0, 0, 0, 29, 30, 0, 0, 0, 0]));

            let restored = load(&path, r#type, &context).unwrap();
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

        // Only the second process sees two different values for one slice. The primary must also fail, even though it
        // has already staged a complete array.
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
            let context = Context::new(handler, Arc::new(TestFormat)).with_multiprocessing_options(processes);
            save(&path, &array, &SaveOptions::default(), &context)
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
            let staging = temporary_path(&CheckpointPath::local(&path)).join("state/_shards");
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
    fn test_xla_array_handler_restore() {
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

        // The larger shard holds four columns, but the read limit fits only three stored elements, even though six
        // converted elements would fit.
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(24);
        let restore = |format: &dyn ArrayFormat| {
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
                handler.restore(&path, checkpoint.as_ref(), "matrix", wrong_shape).map(|_| ()),
                Err(CheckpointError::InvalidArray {
                    name: "matrix".to_string(),
                    message: "parameter `$` must have type `f32[3, 2]` but the stored array has type `f64[3, 7]`"
                        .to_string(),
                }),
            );
            assert!(filesystem.take_reads().is_empty());

            let restored = handler.restore(&path, checkpoint.as_ref(), "matrix", r#type.clone()).unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix.convert_element_type(DataType::F32).unwrap());

            // Neither the other columns nor the padding of the last Zarr chunk should inflate the reads.
            let reads = filesystem.take_reads();
            assert!(reads.iter().all(|(_, range)| range.end - range.start <= 24));
            assert_eq!(
                reads.iter().map(|(_, range)| range.end - range.start).sum::<u64>(),
                matrix.storage_bytes().len() as u64
            );
        };

        #[cfg(feature = "safetensors")]
        restore(&SafetensorsFormat);
        #[cfg(feature = "zarr")]
        restore(&ZarrFormat::new().with_chunk_byte_size(Some(112)));
    }

    #[test]
    fn test_xla_process_barrier_wait() {
        with_two_processes(|index, runtime| {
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
        });
    }
}
