//! Save arrays from XLA devices and restore them on a different mesh or on the host. This module requires the `xla`
//! feature.
//!
//! Pair an [`XlaArrayHandler`] with an array format in [`ParameterizedHandler::new`](crate::ParameterizedHandler::new)
//! and pass the result to [`Context::new`](crate::Context::new). The [`ArrayCheckpoint`] stores each parameter as one
//! logical array, so you can choose its sharding when you load it. For example, you can save a matrix split by rows and
//! restore it split by columns. Each process reads just the ranges its devices need from each row.
//!
//! If no process holds the whole matrix, the processes must save their shards together. Configure
//! [`MultiprocessingOptions`] with a shared primary and an [`XlaProcessBarrier`] for the distributed runtime.
//! Have every process propose the same steps. If a barrier fails, stop all writers and choose a fresh
//! [attempt identifier](MultiprocessingOptions::with_attempt_id) before restarting. Ordinary loads require no barrier.
//! To share reads across processes, use [`Context::load_and_broadcast`](crate::Context::load_and_broadcast) for
//! `state` or [`Context::load_checkpointables_and_broadcast`](crate::Context::load_checkpointables_and_broadcast) for
//! a tuple of named entries or a derived struct.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use ryft_core::{
    Array as HostArray, ArrayAddressing, ArrayType, DeviceMesh, Memory, ParameterPath, Parameterized, Sharding, Typed,
    decode_logical_bytes,
};
use ryft_pjrt::Error as PjrtError;
use ryft_xla::{Array, ArrayError, DistributedRuntime, Error as XlaError, Session, ShardLayout};

use crate::arrays::array_byte_count;
use crate::handlers::parameterized::resolve_array;
use crate::memory::Budget;
use crate::multiprocessing::DEFAULT_BARRIER_TIMEOUT;
use crate::resizing::{conversion_bytes_per_element, read_elements};
use crate::xla::shards::save;
use crate::{
    ArrayCheckpoint, ArrayFormat, CheckpointError, CheckpointOperationContext, CheckpointPath, MemoryLimits,
    MultiprocessingOptions, ParameterHandler, ParameterMetadata, ParameterizedMetadata, ProcessBarrier,
};

mod broadcast;
mod shards;

pub(crate) use broadcast::CollectiveRestore;

/// A [`ParameterHandler`] that saves XLA [`Array`]s and restores them onto a [`DeviceMesh`].
///
/// The handler keeps a clone of the [`Session`] handle. You can use [`Context::save_async`](crate::Context::save_async)
/// and [`Context::load_async`](crate::Context::load_async) or their counterparts on
/// [`Checkpointer`](crate::Checkpointer) even after dropping the original handle.
///
/// When you pass a clone of the training state to a background save, the worker shares the arrays' device buffers.
/// Ryft skips [buffer donation](ryft_xla::CompilationOptions::with_donation_flags) for arrays whose buffers are still
/// shared. The next step may need fresh buffers for its outputs, increasing peak device memory usage. To release the
/// shared buffers before that step, use [`Checkpointer::save_staged_async`](crate::Checkpointer::save_staged_async)
/// or [stage a standalone snapshot](Self::stage_for_save). You can also wait for the save or save synchronously.
///
/// # Restoring Arrays
///
/// By default, XLA uses the sharding in the requested type or replicates the array if the type has none. Use
/// [`Self::with_saved_shardings`] to reuse the saved partitions on a compatible mesh or [`Self::with_shardings`] to
/// choose a new sharding for each parameter. Any layout in the requested type is a device layout that the backend must
/// support.
///
/// Each process reads its addressable shards in logical row-major order. Local replicas share each read. XLA
/// finishes uploading a [chunk](Self::with_chunk_byte_size) to all its local replicas before reading the next one.
/// [`Array::from_host_chunk_reader`] passes the ranges of each strided upload to [`ArrayCheckpoint::read_ranges_into`].
/// Safetensors can then read several ranges concurrently on an object store and Zarr can combine rows from the same
/// storage chunk. Ryft converts the gathered elements to the requested data type before uploading them. With
/// [shape adjustment](crate::ParameterizedOptions::with_shape_adjustment), each process reads just the overlapping
/// region of its local shards and fills the remaining elements in the destination data type.
///
/// # Saving Arrays
///
/// An independent save needs a local copy of every slice of each array. If all arrays fit the transfer size and
/// downloads have no memory limit or request for pinned memory, Ryft uses [`Array::copy_to_host`] for one whole array
/// at a time. Otherwise, it streams the slices in bounded transfers, as it does on a shared save. Streaming requires
/// [one value per slice](Sharding::holds_one_value_per_slice).
///
/// On a shared save, each [participant](MultiprocessingOptions::with_participants) reports which slices it can read.
/// Every non-empty slice needs at least one copy among those processes. For a [locally assigned
/// array](Array::is_locally_assigned), only the primary supplies its value.
///
/// Ryft visits parameters in order and assigns each slice to the eligible process with the fewest bytes assigned so
/// far. With [replica splitting](Self::with_replica_split_threshold), several processes can share a large slice. Ryft
/// splits along the first dimension with more than one element so each process downloads just one contiguous range of
/// its replica. These partial reads require dense row-major device storage. Each resulting rectangle (a tile) has one
/// writer. Unselected replicas contribute no bytes.
///
/// Consider a matrix split by columns. With [`ArrayFormat::shard_writer`] and [shared
/// writes](crate::FileSystem::supports_shared_writes), each writer can write its columns directly into every row of a
/// safetensors file or plain Zarr chunk. Object stores, compressed chunks and indexed Zarr shards need one writer per
/// storage object. Each writer can still write directly if its tiles cover whole objects in write order. Otherwise,
/// writers stage their tiles for that matrix on shared storage and read them as a single row-major [`ArrayCheckpoint`].
/// This needs space for one temporary copy of the matrix. The writers check that they agree on the layout before
/// staging and that all writes have finished before the primary removes the temporary files and publishes the save.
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

    /// Minimum size in bytes of a replicated tile that can be divided among several processes.
    replica_split_threshold: Option<usize>,

    /// Whether to request pinned host memory for device downloads.
    pinned_staging: bool,
}

impl XlaArrayHandler {
    /// Creates a handler that restores arrays on `mesh`. It clones the `session` handle, sharing the same client,
    /// compilation cache and effect scope. Arrays whose type has no sharding are replicated across the mesh by default.
    #[inline]
    pub fn new(session: &Session, mesh: DeviceMesh) -> Self {
        Self {
            session: session.clone(),
            mesh,
            shardings: Arc::new(|_, _, _| Ok(None)),
            chunk_byte_size: 64 * 1024 * 1024,
            replica_split_threshold: None,
            pinned_staging: false,
        }
    }

    /// Uses `shardings` to choose a runtime [`Sharding`] from each parameter's [`ParameterPath`] and requested type.
    /// For example, you can split large projection matrices across devices and replicate the biases. Clones of the
    /// handler share the callback and may call it concurrently. Use a `move` closure to capture an owned sharding.
    ///
    /// Return [`None`] to let XLA use the type's sharding or replicate an unsharded array. A selected sharding must
    /// match any sharding in the type after [removing auto axes](Sharding::without_auto_axes) from the selection.
    /// A conflict fails the restore.
    #[inline]
    pub fn with_shardings<F>(mut self, shardings: F) -> Self
    where
        F: 'static + Send + Sync + Fn(&ParameterPath, &ArrayType) -> Option<Sharding>,
    {
        self.shardings = Arc::new(move |path, _, r#type| Ok(shardings(path, r#type)));
        self
    }

    /// Reuses the partitions recorded in the entry's [`ParameterizedMetadata`]. The destination mesh must have the
    /// same axes in the same order, with matching names, sizes and types. The physical devices can change.
    ///
    /// Pass the metadata from the checkpoint you intend to load. The handler matches each array by its stored name,
    /// so a [name mapping](crate::ParameterizedOptions::with_names) can change its path in the destination structure.
    /// Calling [`Self::with_shardings`] replaces this selection.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for duplicate names or a missing or incompatible placement. For
    /// example, if the destination has a different number of devices, use [`Self::with_shardings`] to choose a new
    /// placement. Loading an array absent from the supplied metadata fails with [`CheckpointError::InvalidArray`].
    pub fn with_saved_shardings(mut self, metadata: &ParameterizedMetadata) -> Result<Self, CheckpointError> {
        let mut shardings = HashMap::with_capacity(metadata.parameters().len());
        for parameter in metadata.parameters() {
            let path = parameter.path();
            let sharding = parameter.placement().ok_or_else(|| CheckpointError::InvalidArgument {
                message: format!("parameter `{path}` has no saved sharding, specify a new placement"),
            })?;

            if sharding.mesh() != self.mesh.logical_mesh()
                || sharding.dimensions().len() != parameter.shape().len()
                || !sharding.holds_one_value_per_slice()
            {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("the saved sharding for `{path}` is incompatible, choose a new placement"),
                });
            }

            if shardings.insert(path.to_string(), sharding.clone()).is_some() {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("multiple saved parameters have the name `{path}`"),
                });
            }
        }

        self.shardings = Arc::new(move |_, name, _| {
            let sharding = shardings.get(name).ok_or_else(|| CheckpointError::InvalidArray {
                name: name.to_string(),
                message: "the supplied metadata has no sharding for this array".to_string(),
            })?;
            Ok(Some(sharding.clone()))
        });

        Ok(self)
    }

    /// Limits each transfer during a save or restore to `chunk_byte_size` bytes (64 MiB by default). The transfer fails
    /// if one element in either the stored or requested data type exceeds the limit. For example, restoring `F64` as
    /// `F32` with a limit of 24 bytes transfers at most three elements at a time.
    ///
    /// A shard larger than the limit in either representation requires dense row-major device storage and a backend
    /// that supports partial transfers in the requested direction. [`MemoryLimits`] can further reduce the transfer
    /// size. The same conversion under a 24-byte shared budget transfers at most two elements, since each needs eight
    /// bytes of input and four bytes of output. Smaller chunks still leave device buffers shared until the worker
    /// releases its clone.
    #[inline]
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: usize) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Lets participating processes split the work of saving a replicated tile of at least `replica_split_threshold`
    /// bytes. With `Some(0)`, even a tile with two elements can have two writers. With [`None`] (the default), one
    /// process downloads the whole tile. Each byte still has exactly one writer.
    #[inline]
    pub fn with_replica_split_threshold(mut self, replica_split_threshold: Option<usize>) -> Self {
        self.replica_split_threshold = replica_split_threshold;
        self
    }

    /// Requests pinned host memory for [staging](Self::stage_for_save) and device downloads. Disabled by default.
    ///
    /// Pinning can avoid a copy through a runtime buffer. A save reuses the same allocation for successive chunks of a
    /// tile. If the device cannot register the allocation for direct memory access, the transfer uses ordinary host
    /// memory. Pinning leaves the [memory limits](MemoryLimits) unchanged.
    #[inline]
    pub fn with_pinned_staging(mut self, pinned_staging: bool) -> Self {
        self.pinned_staging = pinned_staging;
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

    /// Returns the maximum number of bytes per transfer during saves and restores.
    #[inline]
    pub fn chunk_byte_size(&self) -> usize {
        self.chunk_byte_size
    }

    /// Returns the minimum size of a replicated tile to split, or [`None`] to keep each tile intact.
    #[inline]
    pub fn replica_split_threshold(&self) -> Option<usize> {
        self.replica_split_threshold
    }

    /// Returns whether the handler requests pinned host memory when saving.
    #[inline]
    pub fn pinned_staging(&self) -> bool {
        self.pinned_staging
    }

    /// Copies high-priority parameters to host memory before an asynchronous save. Pass a clone of the training state,
    /// then move the returned structure into [`Context::save_async`](crate::Context::save_async). The caller waits for
    /// each selected copy. Replacing that parameter drops the clone of its device buffers immediately, so the next
    /// training step can donate them if no other aliases remain. For a managed save, use
    /// [`Checkpointer::save_staged_async`](crate::Checkpointer::save_staged_async) to copy only
    /// assigned tiles on accepted steps and keep the host buffers charged to the write budget.
    ///
    /// Larger scores go first. Ties follow parameter order and a zero score skips staging. Each parameter keeps its
    /// sharding. Its local shards, including replicas, must fit in one [chunk](Self::chunk_byte_size) and in the
    /// remaining write and transfer limits. Staging happens before the save assigns writers, so it copies even local
    /// replicas that the save may skip.
    ///
    /// Pass [`Context::memory_limits`](crate::Context::memory_limits) to share reservations with active saves or loads.
    /// Once this call returns, the staged arrays belong to the caller and the save has its own temporary buffers.
    ///
    /// Devices without a suitable host memory space keep their parameters on the device for ordinary readback.
    /// [Pinned staging](Self::with_pinned_staging) tries pinned memory before ordinary host memory.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::ParameterConversion`] if XLA cannot copy a selected parameter.
    pub fn stage_for_save<S: Parameterized<Array>>(
        &self,
        mut state: S,
        limits: &MemoryLimits,
        mut priority: impl FnMut(&ParameterPath, &Array) -> usize,
    ) -> Result<S, CheckpointError> {
        let context = CheckpointOperationContext::from(limits.clone());
        let mut remaining = Budget::Download.limit(&context);
        let mut selected = state
            .named_parameters_mut()
            .filter_map(|(path, array)| {
                let score = priority(&path, array);
                (score > 0 && array.r#type().memory() == Memory::Device).then_some((score, path, array))
            })
            .collect::<Vec<_>>();

        selected.sort_by_key(|(score, _, _)| Reverse(*score));

        for (_, path, array) in selected {
            let bytes = array.addressable_shards().try_fold(0usize, |bytes, shard| {
                let length = array_byte_count(array.data_type(), shard.shape().as_slice())?;
                bytes.checked_add(usize::try_from(length).ok()?)
            });
            let Some(bytes) = bytes.filter(|&size| size > 0 && size <= remaining.min(self.chunk_byte_size)) else {
                continue;
            };

            // A change of storage does not inherit pending cross-host sends. Surface any failure before replacing
            // the source, just as a save would when checking the original array.
            array.block_until_ready().map_err(|error| CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: error.to_string(),
            })?;

            // Reserve the local payload until the copy finishes and the caller's structure owns the staged array.
            let _reservation = Budget::Download.reserve(&context, bytes)?;

            for pinned in [true, false] {
                if pinned && !self.pinned_staging {
                    continue;
                }

                match array.to_placement(array.session(), Memory::Host { pinned }).and_then(|staged| {
                    staged.block_until_ready()?;
                    Ok(staged)
                }) {
                    Ok(staged) => {
                        *array = staged;
                        remaining -= bytes;
                        break;
                    }
                    Err(XlaError::Array(error)) if matches!(*error, ArrayError::UnsupportedMemory { .. }) => {}
                    Err(error) => {
                        return Err(CheckpointError::ParameterConversion {
                            path: path.to_string(),
                            message: error.to_string(),
                        });
                    }
                }
            }
        }

        Ok(state)
    }

    /// Returns the upload size in elements, shrinking only uploads that already require partial transfers. Even for a
    /// row-major type, the plugin may store a shard with padding or lack support for raw transfers.
    fn upload_capacity(
        &self,
        r#type: &ArrayType,
        sharding: Option<&Sharding>,
        fixed: usize,
        suggested: usize,
    ) -> Result<usize, XlaError> {
        if suggested >= fixed || !r#type.has_contiguous_row_major_layout() {
            return Ok(fixed);
        }

        let shape = r#type.static_shape().unwrap();
        let Some(sharding) = sharding.or(r#type.sharding()) else {
            return Ok(if shape.element_count()? <= fixed { fixed } else { suggested });
        };

        // An uneven partition can have both whole and partial uploads. The same limit applies to all shards.
        let layout = ShardLayout::new(&shape, &self.mesh, sharding)?;
        let mut capacity = suggested;
        for shard in layout.descriptors() {
            let count = shard.shape().element_count()?;
            if count <= fixed {
                capacity = capacity.max(count);
            }
        }

        Ok(capacity)
    }
}

impl Debug for XlaArrayHandler {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("XlaArrayHandler")
            .field("mesh", &self.mesh)
            .field("chunk_byte_size", &self.chunk_byte_size)
            .field("replica_split_threshold", &self.replica_split_threshold)
            .field("pinned_staging", &self.pinned_staging)
            .finish_non_exhaustive()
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
    fn placement(&self, array: &Array) -> Option<Sharding> {
        Some(array.sharding().clone())
    }

    #[inline]
    fn serialize<'o>(
        &self,
        path: &ParameterPath,
        array: &'o Array,
        context: &CheckpointOperationContext,
    ) -> Result<Cow<'o, HostArray>, CheckpointError> {
        let length = array.size_in_bytes().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;

        // Hold the download budget until the device copy finishes and the caller takes the host array.
        let _reservation = Budget::Download.reserve(context, length)?;

        array.copy_to_host().map(Cow::Owned).map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })
    }

    fn deserialize(&self, path: &ParameterPath, array: HostArray) -> Result<Array, CheckpointError> {
        let host_type = array.r#type();
        let sharding = (self.shardings)(path, &path.to_string(), &host_type)?;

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
        multiprocessing.validate_barrier()?;
        if (multiprocessing.primary_process().is_none() || multiprocessing.process_count() == 1)
            && !self.pinned_staging
            && Budget::Download.limit(directory.context()) == usize::MAX
            && parameters
                .iter()
                .all(|(_, array)| array.size_in_bytes().is_ok_and(|size| size <= self.chunk_byte_size))
        {
            return Ok(false);
        }
        save(directory, format, parameters, self, multiprocessing)?;
        Ok(true)
    }

    fn load_parameter(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn ArrayCheckpoint,
        name: &str,
        r#type: ArrayType,
        fill: Option<&HostArray>,
        context: &CheckpointOperationContext,
    ) -> Result<Array, CheckpointError> {
        let descriptor = resolve_array(checkpoint, name, path, &r#type, true, fill)?;
        let fill = fill.filter(|_| r#type.static_dimensions().as_deref() != Some(descriptor.shape()));
        let sharding = (self.shardings)(path, name, &r#type)?;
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

        // Conversion keeps both representations in memory. With shape adjustment, a flag per element identifies
        // which converted values to replace with the destination fill.
        let mut working_width = target_width.max(1) + conversion_bytes_per_element(stored, target, fill);

        let conversion = |error: XlaError| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        };

        let mut restore = if let Some(broadcast) = context.broadcast() {
            let target = self.session.target().map_err(conversion)?;
            if target.process_index() != broadcast.processes().process_index() {
                return Err(CheckpointError::InvalidArgument {
                    message: "checkpoint and XLA process indices differ".into(),
                });
            }

            let exchange_on_host = target.platform_name().eq_ignore_ascii_case("cpu")
                && target.devices().iter().all(|device| device.device().process_index() == target.process_index());

            Some(
                broadcast
                    .array_restore(&self.mesh, &r#type, sharding.as_ref(), exchange_on_host, context)
                    .map_err(conversion)?,
            )
        } else {
            None
        };

        if let Some(restore) = &restore {
            working_width = working_width.max(restore.working_width());
        }

        let scratch = checkpoint.read_scratch_bytes(name);
        let read_limit = Budget::Read.limit(context).saturating_sub(scratch);
        let limit = Budget::Upload.limit(context).min(read_limit);
        let fixed = (self.chunk_byte_size / width).min(limit / working_width);
        let suggested = Budget::Upload.transfer_limit(context, working_width) / working_width;
        let capacity = self.upload_capacity(&r#type, sharding.as_ref(), fixed, suggested).map_err(conversion)?;
        let elements = r#type
            .element_count()
            .map_err(|error| CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: error.to_string(),
            })?
            .unwrap();
        if capacity == 0 && elements != 0 {
            return Err(CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: format!("restoring `{stored}` as `{target}` requires {working_width} bytes of host memory"),
            });
        }

        let capacity = match &mut restore {
            Some(restore) => restore.prepare(path, descriptor, fill, capacity)?,
            None => capacity,
        };

        // Hold space for one chunk until XLA finishes all uploads, including copies to multiple local devices.
        let reservation =
            Budget::Upload.reserve_with_read_scratch(context, elements.min(capacity) * working_width, scratch)?;

        // XLA still requires a positive chunk size when the array has no elements.
        let limit = capacity.max(1) * target_width;
        let receivers = restore.as_ref().map(|restore| restore.receivers()).unwrap_or_default();
        let array = Array::from_host_chunk_reader_on_devices(
            &self.session,
            r#type.clone(),
            self.mesh.clone(),
            sharding,
            limit,
            |device| !receivers.contains(&device),
            |count, ranges| {
                let mut read = || read_elements(checkpoint, descriptor, &r#type, fill, count, ranges, context);
                match &mut restore {
                    Some(restore) => restore.read(count, read),
                    None => read(),
                }
                .map_err(XlaError::custom)
            },
        )
        .map_err(|error| {
            // A read can fail after earlier chunks reached the device. Keep the original storage path and error.
            error.downcast_custom::<CheckpointError>().cloned().unwrap_or_else(|| conversion(error))
        })?;

        match restore {
            Some(restore) => restore.finish(path, array, reservation),
            None => Ok(array),
        }
    }
}

/// A [`ProcessBarrier`] that coordinates the participants in a [`DistributedRuntime`]. [`ProcessBarrier::wait`]
/// waits for the whole runtime. A checkpoint [exchange](ProcessBarrier::exchange) waits only for the
/// [selected processes](MultiprocessingOptions::with_participants) and uses their original runtime indices.
///
/// Each participant publishes its contribution in the coordination service. Two participants read each other's
/// contributions directly. In larger groups the participant with the lowest index gathers the contributions once and
/// publishes them in order for the others. This keeps the number of requests linear in the group size. Each reader
/// still receives the full result. A single participant needs no coordination.
///
/// The last reader removes the entire exchange, including the reader count. A faster participant that reuses the same
/// key waits for that cleanup before publishing again.
///
/// Every participant must use each key the same number of times and in the same order. Different keys can run
/// concurrently. The timeout covers both key reuse and waiting for peers. It defaults to 24 hours. A zero timeout
/// checks only entries already present.
///
/// After a failure, stop the attempt. Once all its writers have stopped, one process can call
/// [`cleanup_attempt`](Self::cleanup_attempt) to remove any remaining entries. Restart with a fresh
/// [attempt identifier](MultiprocessingOptions::with_attempt_id).
pub struct XlaProcessBarrier {
    /// Runtime that supplies the process identities and the shared key-value store.
    runtime: DistributedRuntime,
}

impl XlaProcessBarrier {
    /// Creates a barrier for all processes of `runtime`.
    #[inline]
    pub fn new(runtime: DistributedRuntime) -> Self {
        Self { runtime }
    }

    /// Returns the index of this process.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.runtime.process_index()
    }

    /// Returns the total number of processes in the runtime, including those excluded from a checkpoint.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.runtime.process_count()
    }

    /// Removes leftover exchanges for all participant groups that used `attempt_id` on this runtime. An empty
    /// identifier includes calls to [`wait`](ProcessBarrier::wait) and exchanges with the default options.
    ///
    /// Call this only after every process has stopped using that identifier. Deleting an active exchange can
    /// strand a reader. Cleanup leaves checkpoint files and other attempts untouched.
    pub fn cleanup_attempt(&self, attempt_id: &str) -> Result<(), CheckpointError> {
        let directory = Self::attempt_directory(attempt_id);
        self.runtime
            .key_value_store()
            .client()
            .key_value_delete(&directory)
            .map_err(|error| CheckpointError::Barrier { key: directory, message: error.to_string() })
    }

    /// Keep arbitrary attempt identifiers, including the empty string, in distinct XLA path components.
    fn attempt_directory(attempt_id: &str) -> String {
        format!("ryft-checkpoints/barrier/a{}", hex::encode(attempt_id))
    }

    /// Only members of the same group can contribute to an exchange's reader count.
    fn exchange_directory(key: &str, processes: &MultiprocessingOptions) -> String {
        let mut digest = Sha256::new();
        digest.update((processes.participant_count() as u64).to_le_bytes());
        for index in processes.participants() {
            digest.update((index as u64).to_le_bytes());
        }
        digest.update(key);
        let attempt = Self::attempt_directory(processes.attempt_id());
        format!("{}/{}", attempt, hex::encode(digest.finalize()))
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
    #[inline]
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
        let processes = MultiprocessingOptions::new(self.process_index(), self.process_count())?;
        self.exchange(key, &processes, b"reached", timeout).map(|_| ())
    }

    fn exchange(
        &self,
        key: &str,
        processes: &MultiprocessingOptions,
        value: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<u8>>, CheckpointError> {
        let process_index = processes.process_index();
        if process_index != self.process_index() {
            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("process {process_index} does not match XLA process {}", self.process_index()),
            });
        }

        if processes.process_count() != self.process_count() {
            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!(
                    "process count {} does not match XLA process count {}",
                    processes.process_count(),
                    self.process_count(),
                ),
            });
        }

        if processes.participant_count() == 1 {
            return Ok(vec![value.to_vec()]);
        }

        let start = Instant::now();
        let timeout = timeout.unwrap_or(DEFAULT_BARRIER_TIMEOUT);

        let client = self.runtime.key_value_store().client();
        let directory = Self::exchange_directory(key, processes);
        let entry = format!("{directory}/{process_index}");
        let encoded = hex::encode(value);

        // XLA removes all children of a directory under one lock. Our previous entry stays present until every
        // reader has finished, so an exclusive insert cannot succeed while any old contribution is still visible.
        let mut delay = Duration::from_micros(100);
        loop {
            match client.key_value_set(&entry, &encoded) {
                Ok(()) => break,
                Err(PjrtError::AlreadyExists { .. }) => {
                    let remaining = timeout.saturating_sub(start.elapsed());
                    if remaining.is_zero() {
                        return Err(CheckpointError::Barrier {
                            key: key.to_string(),
                            message: "the previous exchange has not finished".to_string(),
                        });
                    }
                    std::thread::sleep(delay.min(remaining));
                    delay = (delay * 2).min(Duration::from_millis(10));
                }
                Err(error) => {
                    return Err(CheckpointError::Barrier { key: key.to_string(), message: error.to_string() });
                }
            }
        }

        // Use the same deadline for every lookup, including the wait for the gathered result.
        let read = |path: String| {
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                client.key_value_try_get(path)
            } else {
                client.blocking_key_value_get(path, remaining)
            }
        };

        // A pair already needs just one lookup each. For larger groups, gather in participant order so every reader
        // can recover the same indices even for a subset that excludes process zero.
        let count = processes.participant_count();
        let result = format!("{directory}/values");
        let gathered = if count == 2 || processes.participant_index() == 0 {
            // A comma cannot occur in hexadecimal. Adjacent separators preserve empty contributions.
            let mut gathered = String::new();
            for (position, peer) in processes.participants().enumerate() {
                if position > 0 {
                    gathered.push(',');
                }
                if peer == process_index {
                    gathered.push_str(&encoded);
                    continue;
                }

                let contribution = read(format!("{directory}/{peer}")).map_err(|error| CheckpointError::Barrier {
                    key: key.to_string(),
                    message: format!("process {peer} did not reach the barrier: {error}"),
                })?;
                gathered.push_str(&contribution);
            }

            if count > 2 {
                client
                    .key_value_set(result, &gathered)
                    .map_err(|error| CheckpointError::Barrier { key: key.to_string(), message: error.to_string() })?;
            }

            gathered
        } else {
            read(result).map_err(|error| CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("failed to read the gathered contributions: {error}"),
            })?
        };

        let mut values = Vec::with_capacity(count);
        for contribution in gathered.split(',') {
            values.push(hex::decode(contribution).map_err(|error| CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("invalid contribution at index {}: {}", values.len(), error),
            })?);
        }

        if values.len() != count {
            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("expected {} contributions, received {}", count, values.len()),
            });
        }

        // Acknowledge only after copying every value. Never retry an ambiguous RPC. A second increment could
        // count this reader twice, and a second deletion could remove a subsequent exchange.
        let readers = client
            .key_value_increment(format!("{directory}/readers"), 1)
            .map_err(|error| CheckpointError::Barrier { key: key.to_string(), message: error.to_string() })?;
        if readers == processes.participant_count() as i64 {
            client
                .key_value_delete(directory)
                .map_err(|error| CheckpointError::Barrier { key: key.to_string(), message: error.to_string() })?;
        }

        Ok(values)
    }
}

/// Chooses a runtime [`Sharding`] from the destination path, saved name and type. Returning [`None`] leaves placement
/// to [`Array::from_host_chunk_reader`].
type ShardingSelector =
    dyn Fn(&ParameterPath, &str, &ArrayType) -> Result<Option<Sharding>, CheckpointError> + Send + Sync;

#[cfg(test)]
pub(crate) mod tests {
    use std::net::TcpListener;
    use std::ops::Range;
    use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
    use std::{ptr, thread};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{DataType, Layout, MeshAxis, MeshAxisType, ShardingDimension, TiledLayout};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};
    use ryft_xla::Platform;

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use ryft_core::ConvertElementType;

    use crate::contexts::tests::test_context;
    use crate::formats::tests::TestFormat;
    use crate::statistics::StatisticsRecorder;
    use crate::{
        ArrayDescriptor, ArraySpecification, AsyncResponse, Cancellation, Checkpointer, CheckpointerOptions, Context,
        FixedIntervalPolicy, JsonHandler, LocalProcessBarrier, ParameterizedHandler, ParameterizedOptions, SaveOptions,
    };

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

    /// Runs both participants of a distributed CPU job on separate threads.
    pub(crate) fn with_two_processes(test: impl Fn(usize, &DistributedRuntime) + Sync) {
        with_processes(2, test);
    }

    /// Runs one distributed CPU runtime per process on a shared loopback address.
    pub(super) fn with_processes(count: usize, test: impl Fn(usize, &DistributedRuntime) + Sync) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("distributed XLA tests require a local loopback port");
        let address = listener.local_addr().unwrap().to_string();

        // Release the port so the distributed runtime can bind to the address we just selected.
        drop(listener);

        let plugin = load_cpu_plugin().unwrap();
        thread::scope(|scope| {
            for index in 0..count {
                let (plugin, address, test) = (&plugin, &address, &test);
                scope.spawn(move || {
                    let runtime = DistributedRuntime::initialize(plugin, address, count, index).unwrap();
                    test(index, &runtime);
                    runtime.shutdown().unwrap();
                });
            }
        });
    }

    #[test]
    fn test_xla_array_handler_new() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        assert!(ptr::eq(handler.session().client(), session.client()));
        assert_eq!(handler.mesh(), &mesh);
        assert_eq!(handler.chunk_byte_size(), 64 * 1024 * 1024);
        assert_eq!(
            format!("{handler:?}"),
            format!(
                "XlaArrayHandler {{ mesh: {mesh:?}, chunk_byte_size: 67108864, replica_split_threshold: None, \
                 pinned_staging: false, .. }}",
            ),
        );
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
    fn test_xla_array_handler_with_saved_shardings() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns = Sharding::along(mesh.logical_mesh().clone(), "x", Some(1), 2).unwrap();
        let matrix = HostArray::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let source = matrix.r#type().into_owned().with_sharding(columns.clone()).unwrap();
        let state =
            Array::from_host_buffer(&session, source, handler.mesh().clone(), None, matrix.storage_bytes()).unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("checkpoint");
        let context = Context::new(ParameterizedHandler::new(handler.clone(), Arc::new(TestFormat)));
        context.save(&path, &(state,), &SaveOptions::new()).unwrap();
        let metadata = context.state_metadata(&path).unwrap().into_metadata();
        assert_eq!(metadata.parameters()[0].placement(), Some(&columns));

        // The saved name is `$.0` even when this parameter becomes the root of the restored structure.
        let options = ParameterizedOptions::new().with_prefix("$.0");
        let saved = handler.clone().with_saved_shardings(&metadata).unwrap();
        let context =
            Context::new(ParameterizedHandler::new(saved, Arc::new(TestFormat)).with_options(options.clone()));
        let restored = context.load(&path, matrix.r#type().into_owned()).unwrap();
        assert_eq!(restored.sharding(), &columns);
        assert_eq!(restored.copy_to_host().unwrap(), matrix);
        let parameters = context.load_parameters(&path, "state").unwrap();
        let original = &parameters[&ParameterPath::root().tuple_index(0)];
        assert_eq!(original.sharding(), &columns);
        assert_eq!(original.copy_to_host().unwrap(), matrix);

        // The target has the same number of devices but a different logical axis. Choose row sharding explicitly.
        let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let rows = Sharding::along(mesh.logical_mesh().clone(), "data", Some(0), 2).unwrap();
        let other = XlaArrayHandler::new(&session, mesh);
        assert_eq!(
            other.clone().with_saved_shardings(&metadata).map(|_| ()),
            Err(CheckpointError::InvalidArgument {
                message: "the saved sharding for `$.0` is incompatible, choose a new placement".to_string(),
            }),
        );
        let context = Context::new(ParameterizedHandler::new(other, Arc::new(TestFormat)).with_options(options));
        let target = matrix.r#type().into_owned().with_sharding(rows.clone()).unwrap();
        let restored = context.load(&path, target).unwrap();
        assert_eq!(restored.sharding(), &rows);
        assert_eq!(restored.copy_to_host().unwrap(), matrix);

        // An ambiguous or absent placement must never silently turn into replication.
        let parameter = metadata.parameters()[0].clone();
        let duplicate = ParameterizedMetadata::new("test", vec![parameter.clone(), parameter.clone()]);
        assert_eq!(
            handler.clone().with_saved_shardings(&duplicate).map(|_| ()),
            Err(CheckpointError::InvalidArgument {
                message: "multiple saved parameters have the name `$.0`".to_string(),
            }),
        );
        let missing = ParameterizedMetadata::new("test", vec![parameter.with_placement(None)]);
        assert_eq!(
            handler.with_saved_shardings(&missing).map(|_| ()),
            Err(CheckpointError::InvalidArgument {
                message: "parameter `$.0` has no saved sharding, specify a new placement".to_string(),
            }),
        );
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
        let context = directory.context();
        assert_eq!(
            handler
                .load_parameter(&path, checkpoint.as_ref(), "vector", r#type.clone(), None, context)
                .map(|_| ()),
            Err(CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "restoring `i32` as `i32` requires at least 4 bytes per chunk".to_string(),
            }),
        );

        // Truncate the second element so the first upload succeeds. The next read must retain its path and message.
        directory.join("array_0").write(&1i32.to_le_bytes()).unwrap();
        let handler = handler.with_chunk_byte_size(4);
        assert_eq!(
            handler.load_parameter(&path, checkpoint.as_ref(), "vector", r#type, None, context).map(|_| ()),
            Err(checkpoint.read_bytes("vector", 4..8).unwrap_err()),
        );

        // The source alone fits, but a converted element would need space for the output as well.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_transfer_bytes(5));
        let target = ArrayType::new_static(DataType::U16, [2]);
        assert_eq!(
            handler.load_parameter(&path, checkpoint.as_ref(), "vector", target, None, &context).map(|_| ()),
            Err(CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "restoring `i32` as `u16` requires 6 bytes of host memory".to_string(),
            }),
        );
    }

    #[test]
    fn test_xla_array_handler_with_replica_split_threshold() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_replica_split_threshold(Some(0));
        assert_eq!(handler.replica_split_threshold(), Some(0));
        assert_eq!(handler.with_replica_split_threshold(None).replica_split_threshold(), None);
    }

    #[test]
    fn test_xla_array_handler_with_pinned_staging() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_pinned_staging(true);

        let host = HostArray::scalar(1i32).unwrap();
        let state = handler.deserialize(&ParameterPath::root(), host.clone()).unwrap();
        let staged = handler.stage_for_save(state, &MemoryLimits::new(), |_, _| 1).unwrap();
        assert_eq!(staged.r#type().memory(), Memory::Host { pinned: true });
        assert_eq!(staged.copy_to_host().unwrap(), host);
    }

    #[test]
    fn test_xla_array_handler_replica_split_threshold() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        assert_eq!(handler.replica_split_threshold(), None);
        assert_eq!(handler.with_replica_split_threshold(Some(1024)).replica_split_threshold(), Some(1024));
    }

    #[test]
    fn test_xla_array_handler_pinned_staging() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        assert!(!handler.pinned_staging());
        assert!(handler.with_pinned_staging(true).pinned_staging());
    }

    #[test]
    fn test_xla_array_handler_stage_for_save() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);

        // Only one vector fits in the transfer budget. Stage the second vector before the first and leave the
        // scalar on the device even though it would fit in the remaining space.
        let first = HostArray::vector(vec![1i32, 2]).unwrap();
        let second = HostArray::vector(vec![3i32, 4]).unwrap();
        let scalar = HostArray::scalar(5i32).unwrap();
        let state = (first.clone(), second.clone(), scalar.clone())
            .try_map_named_parameters(|path, array| handler.deserialize(path, array))
            .unwrap();
        let limits = MemoryLimits::new().with_transfer_bytes(12);
        let staged = handler
            .stage_for_save(state.clone(), &limits, |path, _| match path.to_string().as_str() {
                "$.0" => 1,
                "$.1" => 2,
                _ => 0,
            })
            .unwrap();
        assert_eq!(staged.0.r#type().memory(), Memory::Device);
        assert_eq!(staged.1.r#type().memory(), Memory::Host { pinned: false });
        assert_eq!(staged.2.r#type().memory(), Memory::Device);
        assert_eq!(staged.1.sharding(), state.1.sharding());

        let shared = Arc::downgrade(state.0.shards()[0].buffer().unwrap());
        let released = Arc::downgrade(state.1.shards()[0].buffer().unwrap());

        // Release the training state to check which device buffers the staged snapshot still owns.
        drop(state);
        assert_eq!(shared.strong_count(), 1);
        assert_eq!(released.strong_count(), 0);

        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat))).with_memory_limits(limits);
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("checkpoint");
        let mut save = context.save_async(&path, staged, SaveOptions::new()).unwrap();
        assert_eq!(save.result(Some(Duration::from_secs(10))), Ok(()));
        assert_eq!(shared.strong_count(), 0);

        let structure = (first.r#type().into_owned(), second.r#type().into_owned(), scalar.r#type().into_owned());
        let restored = context.load(&path, structure).unwrap();
        assert_eq!(restored.0.copy_to_host().unwrap(), first);
        assert_eq!(restored.1.copy_to_host().unwrap(), second);
        assert_eq!(restored.2.copy_to_host().unwrap(), scalar);
    }

    #[test]
    fn test_xla_array_handler_stage_for_save_after_decision() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let host = HostArray::vector(vec![1i32, 2]).unwrap();
        let state = handler.deserialize(&ParameterPath::root(), host.clone()).unwrap();
        let limits = MemoryLimits::new().with_transfer_bytes(8);
        let context = Context::new(ParameterizedHandler::new(handler.clone(), Arc::new(TestFormat)))
            .with_memory_limits(limits.clone());
        let temporary = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let mut writer = Checkpointer::new(temporary.path(), context, options).unwrap();

        // The transfer budget fits one copy. The worker must be able to reuse it once staging finishes.
        let mut copies = 0;
        let mut prepare = || {
            handler.stage_for_save(state.clone(), &limits, |_, _| {
                copies += 1;
                1
            })
        };
        assert_eq!(writer.save_async_with(1, SaveOptions::new(), &mut prepare), Ok(false));
        assert_eq!(writer.save_async_with(2, SaveOptions::new(), prepare), Ok(true));
        assert_eq!(copies, 1);

        let restored = writer.load(None, state.parameter_types().unwrap()).unwrap();
        assert_eq!(restored.sharding(), state.sharding());
        assert_eq!(restored.copy_to_host().unwrap(), host);
    }

    #[test]
    fn test_xla_array_handler_upload_capacity() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let vector = ArrayType::new_static(DataType::F32, [7]);

        // A smaller suggestion must never turn a whole upload into a partial one.
        assert_eq!(handler.upload_capacity(&vector, None, 7, 2).unwrap(), 7);
        assert_eq!(handler.upload_capacity(&vector, None, 6, 2).unwrap(), 2);

        // The uneven shards hold four and three elements. Protect the smaller one even when the larger must split.
        assert_eq!(handler.upload_capacity(&vector, Some(&columns), 4, 2).unwrap(), 4);
        let sharded = vector.with_sharding(columns).unwrap();
        assert_eq!(handler.upload_capacity(&sharded, None, 3, 2).unwrap(), 3);
        assert_eq!(handler.upload_capacity(&sharded, None, 2, 1).unwrap(), 1);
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
    fn test_xla_array_handler_save_shards() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let path = ParameterPath::root().field("step");
        let step = handler.deserialize(&path, HostArray::scalar(1i32).unwrap()).unwrap();
        let parameters = [(ParameterMetadata::new(path, DataType::I32, []), &step)];
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());

        // A single process can leave the whole scalar to the regular host serialization path.
        let local = MultiprocessingOptions::default();
        assert_eq!(handler.save_shards(&directory, &TestFormat, &parameters, &local), Ok(false));
        assert_eq!(directory.list(), Ok(Vec::new()));

        let options = MultiprocessingOptions::new(0, 2).unwrap();
        assert_eq!(
            handler.save_shards(&directory, &TestFormat, &parameters, &options),
            Err(CheckpointError::InvalidArgument {
                message: "2 processes that share a primary process need a barrier".to_string(),
            }),
        );

        let handler = handler.with_chunk_byte_size(3);
        assert_eq!(
            handler.save_shards(&directory, &TestFormat, &parameters, &local),
            Err(CheckpointError::ParameterConversion {
                path: "$.step".to_string(),
                message: "cannot store `i32` in 3-byte chunks".to_string(),
            }),
        );
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_xla_array_handler_save_shards_independent() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_shardings(move |_, _| Some(columns.clone()));
        let host = HostArray::matrix(3, 5, (0..15).map(f64::from).collect::<Vec<_>>()).unwrap();
        let state = handler.deserialize(&ParameterPath::root(), host.clone()).unwrap();
        let formats: &[Arc<dyn ArrayFormat>] = &[
            #[cfg(feature = "safetensors")]
            Arc::new(SafetensorsFormat),
            #[cfg(feature = "zarr")]
            Arc::new(ZarrFormat::new()),
        ];

        // The larger shard holds three elements per row. Each download fits two elements, and the restore has room
        // to convert just one element at a time because the input and output coexist.
        for format in formats {
            let temporary = tempfile::tempdir().unwrap();
            let path = temporary.path().join("checkpoint");
            let limits = MemoryLimits::new().with_write_bytes(16).with_read_bytes(12).with_transfer_bytes(16);
            let options = ParameterizedOptions::new().with_data_type_conversion(true);
            let (send, reports) = sync_channel(2);
            let context =
                Context::new(ParameterizedHandler::new(handler.clone(), format.clone()).with_options(options))
                    .with_memory_limits(limits)
                    .with_statistics_reporter(move |report| send.send(report.peak_reserved_bytes()).unwrap());
            assert_eq!(context.save(&path, &state, &SaveOptions::new()), Ok(()));
            assert_eq!(reports.try_recv(), Ok(16));
            assert!(!path.join("state/_shards").exists());

            let restored = context.load(&path, ArrayType::new_static(DataType::F32, [3, 5])).unwrap();
            assert_eq!(reports.try_recv(), Ok(12));
            assert_eq!(restored.copy_to_host().unwrap(), host.convert_element_type(DataType::F32).unwrap());
        }
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_xla_array_handler_save_shards_distributed() {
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
            let local = MultiprocessingOptions::default();
            let parameters = [(ParameterMetadata::new(ParameterPath::root(), DataType::U8, [3, 5]), &state.0)];
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_chunk_byte_size(6);
            let local_path = CheckpointPath::local(directory.path().join(format!("local-{index}")));
            let remote = state.0.shards().iter().find(|shard| !shard.is_addressable()).unwrap();
            assert_eq!(
                handler.save_shards(&local_path, &TestFormat, &parameters, &local),
                Err(CheckpointError::ParameterConversion {
                    path: "$".to_string(),
                    message: format!("no local copy of shard {}", remote.index()),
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
                        assert_eq!(reads, Vec::new());
                    }
                    #[cfg(not(feature = "safetensors"))]
                    assert_eq!(reads, Vec::new());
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
                    // Half the write budget holds a multipart upload. Safetensors uses the remaining six bytes to
                    // assemble each output range, which can include the end of one row and the start of the next.
                    let path = storage.join(format.name());
                    let limits = MemoryLimits::new().with_write_bytes(12).with_read_bytes(6).with_transfer_bytes(4);
                    let (send, reports) = sync_channel(1);
                    let context = context
                        .with_memory_limits(limits)
                        .with_statistics_reporter(move |report| send.send(report.peak_reserved_bytes()).unwrap());
                    assert_eq!(context.save(&path, &state, &SaveOptions::default()), Ok(()));
                    assert!(reports.try_recv().unwrap() <= 12);
                    if multiprocessing.is_primary() {
                        check(&path);
                    }
                }
            }

            // Each row occupies four bytes. The default puts one shard in each chunk and pads the last by one row. Five
            // bytes fit one row. Eight-byte chunks cross the shard boundary at byte 12, so all 20 bytes must pass
            // through staging.
            #[cfg(all(feature = "object-store", feature = "zarr"))]
            for (size, rows, staged) in [(None, 3, [0, 0]), (Some(5), 1, [0, 0]), (Some(8), 2, [12, 8])] {
                let path = storage.join(format!("rows-{rows}"));
                let format = Arc::new(ZarrFormat::new().with_chunk_byte_size(size));
                let (send, reports) = sync_channel(1);
                let context = Context::new(ParameterizedHandler::new(handler.clone(), format.clone()))
                    .with_multiprocessing_options(multiprocessing.clone())
                    .with_statistics_reporter(move |report| send.send(report.temporary_bytes_written()).unwrap());
                let values = (state.1.clone(), state.2.clone(), state.3.clone());
                assert_eq!(context.save(&path, &values, &SaveOptions::default()), Ok(()));
                assert_eq!(reports.try_recv(), Ok(staged[index]));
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
                    let state = CheckpointPath::local(&path).temporary_path().join("state");
                    assert_eq!(
                        error,
                        CheckpointError::InvalidArgument {
                            message: format!("processes disagree on the shards or storage layout for `{state}`"),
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
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())))
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(5);
            let (send, reports) = sync_channel(1);
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(ZarrFormat::new())))
                .with_multiprocessing_options(processes)
                .with_statistics_reporter(move |report| send.send(report.temporary_bytes_written()).unwrap());
            assert_eq!(context.save(&path, &array, &SaveOptions::default()), Ok(()));
            assert_eq!(reports.try_recv(), Ok(0));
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

        // Only the second process sees two different values for one slice. Its error must prevent the primary from
        // publishing the complete array it has already staged.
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
            let failure = CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "distributed saving requires a single value per slice".to_string(),
            };
            assert_eq!(run(1, varying, 2), Err(failure.clone()));
            let staging = CheckpointPath::local(&path).temporary_path().join("state/_shards");
            assert_eq!(
                primary.join().unwrap(),
                Err(CheckpointError::Barrier {
                    key: format!("prepared:{staging}"),
                    message: format!("process 1 failed: {failure}"),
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

            let context = path.context();
            let path = ParameterPath::root();
            let wrong_shape = ArrayType::new_static(DataType::F32, [3, 2]);
            assert_eq!(
                handler.load_parameter(&path, checkpoint.as_ref(), "matrix", wrong_shape, None, context).map(|_| ()),
                Err(CheckpointError::InvalidArray {
                    name: "matrix".to_string(),
                    message: "parameter `$` must have type `f32[3, 2]` but the stored array has type `f64[3, 7]`"
                        .to_string(),
                }),
            );
            assert_eq!(filesystem.take_reads(), Vec::new());

            let restored =
                handler.load_parameter(&path, checkpoint.as_ref(), "matrix", r#type.clone(), None, context).unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix.convert_element_type(DataType::F32).unwrap());

            // Reading full rows for each shard would duplicate columns. Reading the whole last Zarr chunk would include
            // padding. Either mistake increases the total beyond the matrix's logical size.
            let reads = filesystem.take_reads();
            assert!(reads.iter().all(|(_, range)| range.end - range.start <= 24));
            assert_eq!(
                reads.iter().map(|(_, range)| range.end - range.start).sum::<u64>(),
                matrix.storage_bytes().len() as u64,
            );
        };

        #[cfg(feature = "safetensors")]
        load_parameter(&SafetensorsFormat);
        #[cfg(feature = "zarr")]
        load_parameter(&ZarrFormat::new().with_chunk_byte_size(Some(112)));

        // Leave just enough room for the compressed chunk, its index and one element in both representations.
        #[cfg(feature = "zstd")]
        {
            let temporary = tempfile::tempdir().unwrap();
            let directory = CheckpointPath::from(temporary.path());
            let format =
                ZarrFormat::new().with_chunk_shape("matrix", [2, 2]).with_shard_shape("matrix", [4, 4]).with_zstd(1);
            let specification = ArraySpecification::new("matrix", matrix.r#type().into_owned());
            format.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&matrix))).unwrap();
            let scratch = format.open(&directory).unwrap().read_scratch_bytes("matrix");
            let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(scratch + 12));
            let checkpoint = format.open(&directory.with_context(&context)).unwrap();
            let restored = handler
                .load_parameter(&ParameterPath::root(), checkpoint.as_ref(), "matrix", r#type, None, &context)
                .unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix.convert_element_type(DataType::F32).unwrap());
        }

        // With matching types an upload can gather the tail of one row and the start of the next concurrently.
        #[cfg(all(feature = "safetensors", feature = "object-store"))]
        {
            let directory = test_object_store_root();
            let stored = matrix.r#type().into_owned();
            let specification = ArraySpecification::new("matrix", stored.clone());
            SafetensorsFormat.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&matrix))).unwrap();
            let checkpoint = SafetensorsFormat.open(&directory).unwrap();
            let target = stored.with_sharding(sharding.clone()).unwrap();
            let restored = handler
                .load_parameter(
                    &ParameterPath::root(),
                    checkpoint.as_ref(),
                    "matrix",
                    target,
                    None,
                    directory.context(),
                )
                .unwrap();
            assert_eq!(restored.sharding(), &sharding);
            assert_eq!(restored.copy_to_host().unwrap(), matrix);
        }
    }

    #[test]
    fn test_xla_array_handler_load_parameter_shape_adjustment() {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("checkpoint");
        let matrix = HostArray::matrix(3, 4, (1i32..=12).collect()).unwrap();
        let state = (matrix, HostArray::scalar(1u8).unwrap());
        test_context().save(&path, &state, &SaveOptions::new()).unwrap();

        // The second device gets one retained column and two columns of padding. Filling before conversion would
        // round the padding to zero. Each transfer fits one row of a shard, including the conversion flags.
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns = Sharding::along(mesh.logical_mesh().clone(), "x", Some(1), 2).unwrap();
        let target = ArrayType::new_static(DataType::F32, [2, 6]).with_sharding(columns.clone()).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let options = ParameterizedOptions::new()
            .with_prefix("$.0")
            .with_partial_load(true)
            .with_data_type_conversion(true)
            .with_shape_adjustment(HostArray::scalar(-0.5f32).unwrap());
        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)).with_options(options))
            .with_memory_limits(MemoryLimits::new().with_transfer_bytes(27));
        let restored = context.load(&path, target).unwrap();
        assert_eq!(restored.sharding(), &columns);
        let expected = vec![1f32, 2.0, 3.0, 4.0, -0.5, -0.5, 5.0, 6.0, 7.0, 8.0, -0.5, -0.5];
        assert_eq!(restored.copy_to_host().unwrap(), HostArray::matrix(2, 6, expected).unwrap());
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_xla_array_handler_load_parameter_empty_source() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let format = ZarrFormat::new().with_shard_shape("a", [4]);
        let empty = HostArray::vector(Vec::<u8>::new()).unwrap();
        let specification = ArraySpecification::new("a", empty.r#type().into_owned());
        format.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&empty))).unwrap();

        // All four bytes come from the fill value. The budget cannot accommodate even the shard index.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(4));
        let checkpoint = format.open(&directory.with_context(&context)).unwrap();
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let target = ArrayType::new_static(DataType::U8, [4]);
        let fill = HostArray::scalar(7u8).unwrap();
        let array = handler
            .load_parameter(&ParameterPath::root(), checkpoint.as_ref(), "a", target, Some(&fill), &context)
            .unwrap();
        assert_eq!(array.copy_to_host().unwrap(), HostArray::vector(vec![7u8; 4]).unwrap());
    }

    #[test]
    fn test_xla_array_handler_load_parameter_layout() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let matrix = HostArray::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        let specification = ArraySpecification::new("matrix", matrix.r#type().into_owned());
        TestFormat.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&matrix))).unwrap();
        let checkpoint = TestFormat.open(&directory).unwrap();
        let path = ParameterPath::root();

        // A partial upload cannot transpose a matrix into column-major device storage. With enough space to upload
        // the whole shard, PJRT can apply that layout.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let target = matrix.r#type().into_owned().with_layout(layout);
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_transfer_bytes(8));
        assert_eq!(
            handler
                .load_parameter(&path, checkpoint.as_ref(), "matrix", target.clone(), None, &context)
                .map(|_| ()),
            Err(CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "partial uploads require a dense row-major layout".to_string(),
            }),
        );

        let context = CheckpointOperationContext::from(MemoryLimits::new().with_transfer_bytes(16));
        let restored = handler.load_parameter(&path, checkpoint.as_ref(), "matrix", target, None, &context).unwrap();
        assert_eq!(restored.copy_to_host().unwrap(), matrix);
    }

    #[test]
    fn test_xla_array_handler_load_parameter_cancellation() {
        struct BlockingCheckpoint {
            array: ArrayDescriptor,
            started: SyncSender<()>,
            resume: Receiver<()>,
        }

        impl ArrayCheckpoint for BlockingCheckpoint {
            fn arrays(&self) -> &[ArrayDescriptor] {
                std::slice::from_ref(&self.array)
            }

            fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
                (self.array.name() == name).then_some(&self.array)
            }

            fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
                assert_eq!(name, "weights");
                assert_eq!(byte_range, 0..4);
                self.started.send(()).unwrap();
                self.resume.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(1i32.to_le_bytes().to_vec())
            }
        }

        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(4);
        let (started, wait) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        let array = ArrayDescriptor::new("weights", DataType::I32, [2], 0..8);
        let checkpoint = BlockingCheckpoint { array, started, resume };

        // Cancel during the first read. A second read would violate the range assertion in the checkpoint.
        let context = CheckpointOperationContext::default();
        let mut response = AsyncResponse::spawn("test", "weights", &context, move |context| {
            let target = checkpoint.array.array_type();
            handler.load_parameter(&ParameterPath::root(), &checkpoint, "weights", target, None, context)
        })
        .unwrap();
        wait.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(response.cancel(), Cancellation::Requested);
        release.send(()).unwrap();
        assert_eq!(response.result(Some(Duration::from_secs(10))).map(|_| ()), Err(CheckpointError::Canceled));
    }

    #[test]
    fn test_xla_process_barrier_cleanup_attempt() {
        with_two_processes(|index, runtime| {
            if index != 0 {
                return;
            }

            let barrier = XlaProcessBarrier::new(runtime.clone());
            let client = runtime.key_value_store().client();
            let processes = MultiprocessingOptions::new(index, 2).unwrap().with_attempt_id("run/1");
            let other = processes.clone().with_attempt_id("run/10");
            let key = "save/phase";
            let directory = XlaProcessBarrier::exchange_directory(key, &processes);
            let sibling = XlaProcessBarrier::exchange_directory(key, &other);

            // A timed-out reader leaves its announcement for slow peers and never acknowledges the exchange.
            for attempt in [&processes, &other] {
                assert!(matches!(
                    barrier.exchange(key, attempt, &[0xff], Some(Duration::ZERO)),
                    Err(CheckpointError::Barrier { .. }),
                ));
            }
            assert_eq!(client.key_value_try_get(format!("{directory}/0")), Ok("ff".to_string()));
            assert!(matches!(
                client.key_value_try_get(format!("{directory}/readers")),
                Err(PjrtError::NotFound { .. })
            ));
            assert_eq!(barrier.cleanup_attempt("run/1"), Ok(()));
            assert!(matches!(client.key_value_try_get(format!("{directory}/0")), Err(PjrtError::NotFound { .. })));
            assert_eq!(client.key_value_try_get(format!("{sibling}/0")), Ok("ff".to_string()));
            assert_eq!(barrier.cleanup_attempt("run/10"), Ok(()));
        });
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

    #[test]
    fn test_xla_process_barrier_exchange() {
        with_two_processes(|index, runtime| {
            let recorder = StatisticsRecorder::default();
            let first = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())))
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            assert_eq!(first.exchange("proposal", &[index as u8], &recorder), Ok(vec![vec![0], vec![1]]));
            assert_eq!(first.exchange("proposal", &[2, index as u8], &recorder), Ok(vec![vec![2, 0], vec![2, 1]]));

            // A new attempt can use the same logical key on the same runtime.
            let replacement = Arc::new(XlaProcessBarrier::new(runtime.clone()));
            let restarted = first.with_barrier(replacement.clone()).with_attempt_id("restart");
            assert_eq!(restarted.exchange("proposal", &[3, index as u8], &recorder), Ok(vec![vec![3, 0], vec![3, 1]]));

            // A writer waiting only for itself needs no announcement.
            let single = restarted.with_primary_process(Some(index)).unwrap().with_participants([index]).unwrap();
            assert_eq!(
                replacement.exchange("subset", &single, &[index as u8], Some(Duration::ZERO)),
                Ok(vec![vec![index as u8]]),
            );
            let directory = XlaProcessBarrier::exchange_directory("subset", &single);
            let client = runtime.key_value_store().client();
            assert!(matches!(
                client.key_value_try_get(format!("{directory}/{index}")),
                Err(PjrtError::NotFound { .. })
            ));

            let wrong_index = 1 - index;
            assert_eq!(
                replacement.exchange("invalid", &MultiprocessingOptions::new(wrong_index, 2).unwrap(), &[], None),
                Err(CheckpointError::Barrier {
                    key: "invalid".to_string(),
                    message: format!("process {wrong_index} does not match XLA process {index}"),
                }),
            );
            assert_eq!(
                replacement.exchange("invalid", &MultiprocessingOptions::new(index, 3).unwrap(), &[], None),
                Err(CheckpointError::Barrier {
                    key: "invalid".to_string(),
                    message: "process count 3 does not match XLA process count 2".to_string(),
                }),
            );
        });
    }

    #[test]
    fn test_xla_process_barrier_exchange_subset() {
        with_processes(4, |index, runtime| {
            let barrier = XlaProcessBarrier::new(runtime.clone());
            let timeout = Some(Duration::from_secs(10));
            if index == 0 {
                barrier.wait("finished", timeout).unwrap();
                return;
            }

            let processes = MultiprocessingOptions::new(index, 4)
                .unwrap()
                .with_primary_process(Some(3))
                .unwrap()
                .with_participants([1, 2, 3])
                .unwrap();

            // The first participant gathers even when another participant manages the checkpoint.
            for round in 0..8 {
                let expected = vec![vec![], vec![round, 0, 255], vec![]];
                let value = &expected[processes.participant_index()];
                assert_eq!(barrier.exchange("tiles", &processes, value, timeout), Ok(expected));
            }

            // Wait for cleanup, including the last reader of the subset, before inspecting the service.
            barrier.wait("finished", timeout).unwrap();
            if index == 1 {
                let directory = XlaProcessBarrier::exchange_directory("tiles", &processes);
                let client = runtime.key_value_store().client();
                for entry in ["1", "2", "3", "values", "readers"] {
                    assert!(matches!(
                        client.key_value_try_get(format!("{directory}/{entry}")),
                        Err(PjrtError::NotFound { .. }),
                    ));
                }
            }
        });
    }

    #[test]
    fn test_xla_process_barrier_exchange_gathered_values() {
        with_processes(3, |index, runtime| {
            if index != 2 {
                return;
            }

            let barrier = XlaProcessBarrier::new(runtime.clone());
            let client = runtime.key_value_store().client();
            let processes = MultiprocessingOptions::new(index, 3).unwrap();

            // A follower reads only the gathered result. No peer entries exist in this simulated round.
            let directory = XlaProcessBarrier::exchange_directory("ready", &processes);
            client.key_value_set(format!("{directory}/values"), "01,,ff").unwrap();
            assert_eq!(
                barrier.exchange("ready", &processes, &[255], Some(Duration::ZERO)),
                Ok(vec![vec![1], vec![], vec![255]]),
            );
            assert_eq!(client.key_value_try_get(format!("{directory}/readers")), Ok("1".to_string()));

            // A malformed result must never count toward reclamation.
            let invalid = XlaProcessBarrier::exchange_directory("invalid", &processes);
            client.key_value_set(format!("{invalid}/values"), "01,ff").unwrap();
            assert_eq!(
                barrier.exchange("invalid", &processes, &[255], Some(Duration::ZERO)),
                Err(CheckpointError::Barrier {
                    key: "invalid".to_string(),
                    message: "expected 3 contributions, received 2".to_string(),
                }),
            );
            assert!(matches!(client.key_value_try_get(format!("{invalid}/readers")), Err(PjrtError::NotFound { .. }),));
            assert_eq!(barrier.cleanup_attempt(""), Ok(()));
        });
    }

    #[test]
    fn test_xla_process_barrier_exchange_with_slow_reader() {
        with_two_processes(|index, runtime| {
            if index != 0 {
                return;
            }

            let barrier = XlaProcessBarrier::new(runtime.clone());
            let processes = MultiprocessingOptions::new(index, 2).unwrap();
            let directory = XlaProcessBarrier::exchange_directory("save", &processes);
            let client = runtime.key_value_store().client();

            // Process 1 has published its contribution but has not yet read process 0's contribution.
            client.key_value_set(format!("{directory}/1"), "00ff").unwrap();
            assert_eq!(
                barrier.exchange("save", &processes, &[1], Some(Duration::ZERO)),
                Ok(vec![vec![1], vec![0, 255]]),
            );
            assert_eq!(
                barrier.exchange("save", &processes, &[2], Some(Duration::ZERO)),
                Err(CheckpointError::Barrier {
                    key: "save".to_string(),
                    message: "the previous exchange has not finished".to_string(),
                }),
            );
            assert_eq!(client.key_value_try_get(format!("{directory}/0")), Ok("01".to_string()));
            assert_eq!(client.key_value_try_get(format!("{directory}/readers")), Ok("1".to_string()));
            assert_eq!(barrier.cleanup_attempt(""), Ok(()));
            assert!(matches!(
                client.key_value_try_get(format!("{directory}/readers")),
                Err(PjrtError::NotFound { .. })
            ));
        });
    }

    #[test]
    fn test_xla_process_barrier_exchange_reclaims_entries() {
        let root = tempfile::tempdir().unwrap();
        with_two_processes(|index, runtime| {
            let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes.clone());
            let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
            let mut checkpointer = Checkpointer::new(root.path(), context, options).unwrap();
            for step in [1, 3, 5, 7] {
                assert_eq!(checkpointer.save(step, &json!(step), &SaveOptions::new()), Ok(false));
            }

            // Independent exchanges can use distinct keys concurrently.
            let keys = ["save/1", "save/2", "save/3", "save/4"];
            thread::scope(|scope| {
                for key in keys {
                    let barrier = &barrier;
                    scope.spawn(move || barrier.wait(key, Some(Duration::from_secs(10))).unwrap());
                }
            });

            // The first reader can return before the last reader has removed the entries.
            barrier.wait("finished", Some(Duration::from_secs(10))).unwrap();
            let client = runtime.key_value_store().client();
            let directory = checkpointer.directory();
            let proposal = format!("propose:{directory}");
            let decision = format!("decision:{directory}");
            for key in keys.into_iter().chain([proposal.as_str(), decision.as_str()]) {
                let directory = XlaProcessBarrier::exchange_directory(key, &processes);
                for entry in ["0", "1", "readers"] {
                    assert!(matches!(
                        client.key_value_try_get(format!("{directory}/{entry}")),
                        Err(PjrtError::NotFound { .. })
                    ));
                }
            }
        });
    }
}
