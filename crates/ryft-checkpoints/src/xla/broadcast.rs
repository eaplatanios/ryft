//! Single-reader restore for [`Context::load_and_broadcast`] and [`Context::load_checkpointables_and_broadcast`].
//!
//! A [`CollectiveRestore`] coordinates one load. Its [`ArrayRestore`] tracks the slices of one parameter while
//! [`Array::from_host_chunk_reader_on_devices`] uploads local shards. On devices with a shared compilation topology,
//! the reader supplies the contents of a slice and a typed collective fills the replicas on other devices. Distributed
//! CPU clients exchange the bytes before upload because each client compiles only for local devices.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use ryft_core::{
    Array as HostArray, ArrayAddressing, ArrayType, ConstantOperation, Device, DeviceId, DeviceMesh, FileSystemError,
    FileSystemPath, LogicalMesh, MemoryReservation, MeshAxis, MeshAxisType, ParallelBroadcast, ParameterPath,
    Parameterized, ParameterizedFamily, ProgramError, ScalarOperand, ShardMapOptions, Sharding, TransferContext, Typed,
    UnreducedKind, shard_map,
};
use ryft_xla::{
    Array, ArrayError, CompilationOptions, CompiledFunction, Error as XlaError, ShardLayout, StagedFunction,
};

use crate::contexts::CheckpointTransferContext;
use crate::loading::derived_loads;
use crate::xla::XlaArrayHandler;
use crate::{
    ArrayDescriptor, AsyncResponse, CheckpointError, CheckpointOperation, CheckpointableLoader, CheckpointableLoads,
    Context, MultiprocessingOptions, ParameterizedHandler, STATE_CHECKPOINTABLE_NAME,
};

impl Context<ParameterizedHandler<XlaArrayHandler>> {
    /// Restores `state` like [`Self::load`], reading each replicated slice on just one participating process. All
    /// participants must call this function in the same order with the same checkpoint, requested parameters, mesh and
    /// shardings. Use a shared primary and a [barrier](MultiprocessingOptions::with_barrier). Do not overlap calls in
    /// the same attempt. A single participant loads independently.
    ///
    /// Each process opens the metadata. Each slice goes to the eligible reader with the fewest bytes assigned so far
    /// in this load, breaking ties in mesh order. For replicas across processes on accelerators, only the source
    /// device receives an upload. XLA broadcasts the complete shard and the restored array uses the output buffers
    /// directly. Distributed CPU clients lack a shared compilation topology, so they exchange chunks through the
    /// barrier before uploading them.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::load`], coordination and device transfers. A failed device collective may require
    /// restarting the distributed runtime. The barrier timeout does not interrupt a running device operation.
    #[inline]
    pub fn load_and_broadcast<P: Into<FileSystemPath>, S: Parameterized<ArrayType>>(
        &self,
        path: P,
        structure: S,
    ) -> Result<S::To<Array>, CheckpointError>
    where
        S::Family: ParameterizedFamily<Array>,
    {
        self.load_checkpointables_and_broadcast(path, self.state_loads(structure))
    }

    /// Runs [`Self::load_and_broadcast`] on a worker. Cancellation on one participant stops the group at the next
    /// agreement. Wait for [`AsyncResponse::result`] on all participants before reusing the attempt.
    ///
    /// # Errors
    ///
    /// Returns a worker startup error or reports the errors of [`Self::load_and_broadcast`] through the response.
    pub fn load_and_broadcast_async<P: Into<FileSystemPath>, S: 'static + Send + Parameterized<ArrayType>>(
        &self,
        path: P,
        structure: S,
    ) -> Result<AsyncResponse<S::To<Array>>, CheckpointError>
    where
        S::Family: ParameterizedFamily<Array>,
        S::To<Array>: 'static + Send,
    {
        self.load_checkpointables_and_broadcast_async(path, self.state_loads(structure))
    }

    /// Builds a request for the conventional `state` entry that returns the structure directly.
    pub(crate) fn state_loads<S: Parameterized<ArrayType>>(
        &self,
        structure: S,
    ) -> impl CheckpointableLoads<Output = S::To<Array>> + use<S>
    where
        S::Family: ParameterizedFamily<Array>,
    {
        let handler = self.handler().clone();
        derived_loads(&[STATE_CHECKPOINTABLE_NAME], move |directory| {
            handler.load(&directory.join(STATE_CHECKPOINTABLE_NAME), structure)
        })
    }
}

impl<H> Context<H> {
    /// Restores a tuple or derived struct like [`Self::load_checkpointables`], sharing reads across processes. Each
    /// participant opens the metadata for one generation. [`XlaArrayHandler`] balances reads of replicated slices
    /// across all requested entries. The primary reads each [`JsonHandler`](crate::JsonHandler) file and sends its
    /// bytes to the group. Every participant loads its own host arrays and stateful objects. For a local cursor,
    /// use [`StatefulHandler::per_process`](crate::StatefulHandler::per_process) with this process's settings.
    ///
    /// Use a shared primary and a [barrier](MultiprocessingOptions::with_barrier). All participants must request
    /// the same entries in the same order with matching handlers and array placements. A custom loader that delegates
    /// to collective handlers must call them in the same order on all participants. Finish one collective restore
    /// before starting another in the same attempt. A single participant loads independently.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::load_checkpointables`], coordination and device transfers. Restoring a mutable
    /// object can have effects that a later failure cannot undo.
    #[inline]
    pub fn load_checkpointables_and_broadcast<P: Into<FileSystemPath>, R: CheckpointableLoads>(
        &self,
        path: P,
        requests: R,
    ) -> Result<R::Output, CheckpointError> {
        self.measure(CheckpointOperation::Load, None, |context| {
            self.multiprocessing_options().broadcast(path.into().with_context(context), requests)
        })
    }

    /// Runs [`Self::load_checkpointables_and_broadcast`] on a worker. Wait for [`AsyncResponse::result`]
    /// on all participants before reusing the attempt. Cancellation stops the group at the next agreement.
    ///
    /// # Errors
    ///
    /// Returns a worker startup error or reports the errors of [`Self::load_checkpointables_and_broadcast`] through
    /// the response.
    pub fn load_checkpointables_and_broadcast_async<P: Into<FileSystemPath>, R: 'static + Send + CheckpointableLoads>(
        &self,
        path: P,
        requests: R,
    ) -> Result<AsyncResponse<R::Output>, CheckpointError>
    where
        R::Output: 'static + Send,
    {
        self.measure(CheckpointOperation::Load, None, |context| {
            let path = path.into().with_context(context);
            let processes = self.multiprocessing_options().clone();
            let response = AsyncResponse::spawn("ryft-checkpoint-broadcast", &path.to_string(), context, move |_| {
                processes.broadcast(path, requests)
            });

            // If startup failed, join the first agreement in place of the missing worker.
            if response.is_err() && self.multiprocessing_options().is_shared() {
                self.multiprocessing_options().agree("restore", response, context.recorder())
            } else {
                response
            }
        })
    }
}

impl MultiprocessingOptions {
    /// Shares reader assignments and failure reporting across all entries of one request. Only paths passed to the
    /// loaders carry the collective, so ordinary reads through the same handlers stay independent.
    pub(crate) fn broadcast<R: CheckpointableLoads>(
        &self,
        path: FileSystemPath,
        requests: R,
    ) -> Result<R::Output, CheckpointError> {
        if self.participant_count() == 1 {
            return requests.load_entries(&path);
        }

        if !self.is_shared() {
            return Err(CheckpointError::InvalidArgument {
                message: "collective restore requires a shared primary".into(),
            });
        }

        let broadcast = Arc::new(CollectiveRestore {
            processes: self.clone(),
            assigned: Mutex::default(),
            stopped: AtomicBool::new(false),
        });
        let context = path.context().with_broadcast(Some(broadcast.clone()));
        let result = requests.load_entries(&path.with_context(&context));

        // A local failure meets the next agreement of the other participants, even if their next step is a read.
        if broadcast.stopped.load(Ordering::Relaxed) {
            return result;
        }

        let result = result.and_then(|value| {
            context.begin_commit()?;
            Ok(value)
        });
        let value = self.agree("restore", result, context.recorder())?;

        broadcast.negotiate_capacity(&[], &context)?;

        Ok(value)
    }
}

/// The participant group, reader assignments and failure state of one collective load. Each load owns a separate
/// instance so that cancellation and errors cannot affect the next restore.
#[derive(Debug)]
pub(crate) struct CollectiveRestore {
    /// Participants and barrier for this attempt.
    processes: MultiprocessingOptions,

    /// Converted bytes assigned to each reader across all parameters visited so far.
    assigned: Mutex<HashMap<usize, u128>>,

    /// Whether an agreement has already stopped the whole group.
    stopped: AtomicBool,
}

impl CollectiveRestore {
    /// Returns the process settings used by this load. Each handler must belong to the same process.
    pub(crate) fn processes(&self) -> &MultiprocessingOptions {
        &self.processes
    }

    /// Checks a generation or entry boundary before opening payloads. A peer may be reporting an error, finishing
    /// a shorter request or starting another array, so all four paths use the same pair of agreements.
    pub(crate) fn check_request(&self, path: &FileSystemPath, request: &str) -> Result<(), CheckpointError> {
        let mut digest = Sha256::new();
        digest.update(path.to_string());
        digest.update([0]);
        digest.update(request);
        self.agree_to_continue(path.context())?;
        self.negotiate_capacity(&digest.finalize(), path.context())?;
        Ok(())
    }

    /// Reads a JSON file once on the primary. Exchange bounded chunks because the coordination service limits
    /// message sizes. A short chunk ends the transfer, including an empty chunk after an exact multiple.
    pub(crate) fn read_json(&self, path: &FileSystemPath) -> Result<Vec<u8>, CheckpointError> {
        const CHUNK_BYTES: usize = 1 << 20;

        self.check_request(path, "json")?;
        let primary = self.processes.is_primary();
        let mut bytes = if primary { path.read()? } else { Vec::new() };
        let mut offset = 0;
        loop {
            self.agree_to_continue(path.context())?;
            let chunk = &bytes[offset..bytes.len().min(offset + CHUNK_BYTES)];
            let mut values = self.processes.exchange("restore-json", chunk, path.context().recorder())?;
            let value = values.swap_remove(self.processes.primary_participant_index());
            let last = value.len() < CHUNK_BYTES;
            if !primary {
                if offset == 0 {
                    bytes = value;
                } else {
                    bytes.try_reserve(value.len()).map_err(|source| {
                        CheckpointError::FileSystem(FileSystemError::Allocation {
                            path: path.to_string(),
                            bytes: offset + value.len(),
                            source,
                        })
                    })?;
                    bytes.extend_from_slice(&value);
                }
            }

            if last {
                return Ok(bytes);
            }

            offset += CHUNK_BYTES;
        }
    }

    /// Groups participating devices by the first element of their slice. The resulting order matches
    /// [`Array::from_host_chunk_reader_on_devices`] even when local device order differs from global slice order.
    pub(super) fn array_restore<'o>(
        &'o self,
        mesh: &DeviceMesh,
        r#type: &ArrayType,
        sharding: Option<&Sharding>,
        exchange_on_host: bool,
        context: &'o TransferContext,
    ) -> Result<ArrayRestore<'o>, XlaError> {
        let sharding = sharding
            .or(r#type.sharding())
            .cloned()
            .unwrap_or_else(|| Sharding::replicated(mesh.logical_mesh().clone(), r#type.rank()));
        let shape = r#type.static_shape().unwrap();
        let layout = ShardLayout::new(&shape, mesh, &sharding)?;
        let mut groups = BTreeMap::new();
        let width = ArrayAddressing::element_byte_width_for_data_type(r#type.data_type());
        for shard in layout.descriptors() {
            let device = shard.device();
            if width == 0 || !self.processes.is_participant(device.process_index()) {
                continue;
            }

            // The host uploader synthesizes the identity on the other coordinates of a pending sum.
            if sharding.unreduced_kind() == UnreducedKind::Sum && !sharding.unreduced_axes().is_empty() {
                let coordinates = mesh.device_coordinates(shard.index()).unwrap();
                if sharding
                    .unreduced_axes()
                    .iter()
                    .any(|axis| coordinates[mesh.logical_mesh().axis_index(axis).unwrap()] != 0)
                {
                    continue;
                }
            }

            let count = shard.shape().element_count()?;
            if count == 0 {
                continue;
            }

            let start = shard.slice().iter().map(|range| range.start).collect::<Vec<_>>();
            let group = groups.entry(start).or_insert_with(|| ReplicaGroup { devices: Vec::new(), remaining: count });
            group.devices.push(device);
        }

        let mut digest = Sha256::new();
        digest.update(format!("{:?} {:?} {:?} {:?}", r#type, mesh, sharding, exchange_on_host));

        // Every participant visits the same slices, including those it does not hold. Keep the chosen source at
        // coordinate zero of the broadcast mesh and include it in the request checked before the first upload.
        let mut assigned = self.assigned.lock().unwrap();
        for group in groups.values_mut() {
            let (source, device) = group
                .devices
                .iter()
                .enumerate()
                .min_by_key(|(_, device)| assigned.get(&device.process_index()).copied().unwrap_or_default())
                .unwrap();
            *assigned.entry(device.process_index()).or_default() += group.remaining as u128 * width as u128;
            digest.update(device.id().to_le_bytes());
            group.devices.swap(0, source);
        }

        Ok(ArrayRestore {
            broadcast: self,
            exchange_on_host,
            next_group: 0,
            context,
            digest,
            groups: groups.into_values().collect(),
            capacity: 0,
            width,
        })
    }

    /// Replaces the buffers of the selected slices with the output buffers of their device broadcasts. Processes
    /// without a device in a group still join both agreements so a failure anywhere stops the launch.
    fn broadcast_slices<'o>(
        &self,
        path: &ParameterPath,
        array: Array,
        groups: impl Iterator<Item = &'o ReplicaGroup>,
        context: &TransferContext,
    ) -> Result<Array, CheckpointError> {
        let conversion = |error: XlaError| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        };
        let session = array.session();
        let index = self.processes.process_index();
        let mut buffers = HashMap::new();
        for group in groups {
            // Finish all uploads (or the preceding broadcast) before any process enters compilation.
            self.agree_to_continue(context)?;
            let prepared =
                group.is_local(index).then(|| group.prepare_broadcast(&array)).transpose().map_err(conversion)?;
            self.agree_to_continue(context)?;
            if let Some((compiled, input)) = prepared {
                let output = compiled.executable().execute(session, input).map_err(conversion)?;

                // Importing a buffer does not carry the execution fence of the array that produced it.
                output.block_until_ready().map_err(conversion)?;
                for shard in output.addressable_shards() {
                    buffers.insert(shard.device().id(), shard.buffer().unwrap().clone());
                }
            }
        }

        if buffers.is_empty() {
            return Ok(array);
        }

        // Keep the original buffers for unreplicated slices, empty shards and pending sum identities.
        for shard in array.addressable_shards() {
            buffers.entry(shard.device().id()).or_insert_with(|| shard.buffer().unwrap().clone());
        }

        Array::from_shared_addressable_buffers(
            session,
            array.r#type().into_owned(),
            array.mesh().clone(),
            Some(array.sharding().clone()),
            buffers.into_values().collect(),
        )
        .map_err(conversion)
    }

    /// Reports cancellation before any participant starts a parameter or enters a collective. A failed vote ends the
    /// load for every participant, so the enclosing load must skip its final agreement.
    fn agree_to_continue(&self, context: &TransferContext) -> Result<(), CheckpointError> {
        self.processes
            .agree("restore", context.validate_not_canceled().map_err(CheckpointError::from), context.recorder())
            .inspect_err(|_| self.stopped.store(true, Ordering::Relaxed))
    }

    /// Compares request digests. Array requests append a chunk capacity in elements and use the smallest one.
    /// An empty request marks the end of the traversal so a shorter request cannot strand a peer on its next array.
    fn negotiate_capacity(&self, request: &[u8], context: &TransferContext) -> Result<usize, CheckpointError> {
        let values = self.processes.exchange("restore-request", request, context.recorder())?;
        let mut capacity = usize::MAX;
        for value in values {
            if value.len() != request.len() || (!request.is_empty() && value[..32] != request[..32]) {
                self.stopped.store(true, Ordering::Relaxed);
                let message = if request.len() == 32 || value.len() == 32 {
                    "participants requested different checkpoint generations, entries or handlers"
                } else {
                    "participants requested different checkpoint parameters or placements"
                };
                return Err(CheckpointError::InvalidArgument { message: message.into() });
            }

            if value.len() > 32 {
                capacity = capacity.min(usize::from_le_bytes(value[32..].try_into().unwrap()));
            }
        }

        Ok(capacity)
    }
}

/// The devices holding one non-empty slice of a restored array, with the source first.
struct ReplicaGroup {
    /// The reader uploads to the first device. The others receive its value.
    devices: Vec<Device>,

    /// Number of elements still to upload on this process.
    remaining: usize,
}

impl ReplicaGroup {
    /// Returns whether the slice needs communication between processes.
    fn spans_processes(&self) -> bool {
        let reader = self.devices[0].process_index();
        self.devices.iter().any(|device| device.process_index() != reader)
    }

    /// Returns whether this process holds a copy of the slice.
    fn is_local(&self, process: usize) -> bool {
        self.devices.iter().any(|device| device.process_index() == process)
    }

    /// Compiles the broadcast and groups the uploaded buffers as a single shard with one value per device. The caller
    /// must coordinate preparation errors before launching the collective.
    fn prepare_broadcast(&self, array: &Array) -> Result<(CompiledFunction<ArrayType, ArrayType>, Array), XlaError> {
        let devices = &self.devices;
        let session = array.session();
        let axis = MeshAxis::new("replica", devices.len(), MeshAxisType::Manual)?;
        let logical = LogicalMesh::new(vec![axis])?;
        let mesh = DeviceMesh::new(logical.clone(), devices.to_vec())?;
        let shape = array.device_shard(devices[0].id()).unwrap().shape();
        let replicated = Sharding::replicated(logical.clone(), shape.rank());

        // The boundary must admit different buffers even for a scalar, which has no dimension to partition. An
        // unreduced axis gives each device its own input. The manual body selects coordinate zero without performing
        // arithmetic, so even signed zeros and NaN payloads survive the broadcast.
        let contributions = replicated.clone().with_unreduced_axes(["replica"])?;
        let r#type = array
            .r#type()
            .into_owned()
            .with_sharding(None)?
            .with_shape(shape)
            .with_sharding(contributions.clone())?;

        // Only coordinate zero contributes a value. Allocate scratch for the other local operands just for this
        // collective. Never substitute uninitialized memory for a missing source.
        let process = session.client().process_index()?;
        let mut buffers = Vec::new();
        for device in devices.iter().filter(|device| device.process_index() == process) {
            let shard = array.device_shard(device.id()).unwrap();
            if let Some(buffer) = shard.buffer() {
                buffers.push(buffer.clone());
            } else if *device == devices[0] {
                return Err(
                    ArrayError::MissingShardBuffer { shard_index: shard.index(), device_id: device.id() }.into()
                );
            } else {
                buffers.push(Arc::new(array.uninitialized_shard_buffer(device.id())?));
            }
        }

        let input = Array::from_shared_addressable_buffers(session, r#type.clone(), mesh.clone(), None, buffers)?;

        // XLA CPU rejects static collective-broadcast. A runtime source lowers to a gather and selection on CPU.
        let cpu = session.target()?.platform_name().eq_ignore_ascii_case("cpu");
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                shard_map(
                    |value| {
                        if cpu {
                            let source = value.scalar_operand(ConstantOperation::new(HostArray::scalar(0u64)?))?;
                            value.parallel_broadcast("replica", &source)
                        } else {
                            value.parallel_broadcast("replica", 0)
                        }
                    },
                    input,
                    logical,
                    contributions,
                    replicated,
                    // Manual variation checking cannot prove replication through a broadcast. Every device selects the
                    // same source, which satisfies the replicated output contract.
                    ShardMapOptions::new().with_check_manual_variation(false),
                )
                .map_err(ProgramError::from)
                .map_err(XlaError::from)
            },
            Vec::new(),
            r#type,
            // A receiver can donate its scratch space. The executor keeps any shared source buffers intact.
            CompilationOptions::new(mesh).with_donation_flags(true),
        )?;

        let compiled = session.compile_staged_function(staged)?;
        Ok((compiled, input))
    }
}

/// The upload cursor and replica groups for one parameter of a [`CollectiveRestore`]. [`Self::read`] advances the
/// cursor as XLA requests local chunks. [`Self::finish`] uses the same groups to broadcast completed device shards.
pub(super) struct ArrayRestore<'o> {
    /// Coordination state shared by all parameters of this restore.
    broadcast: &'o CollectiveRestore,

    /// Distributed CPU clients can compile only for local devices, so they exchange chunks before upload.
    exchange_on_host: bool,

    /// Index of the next slice in global element order.
    next_group: usize,

    /// Cancellation and statistics for the load.
    context: &'o TransferContext,

    /// Identifies this parameter and its destination placement within the current entry.
    digest: Sha256,

    /// All participating slices in global row-major order, including slices already uploaded.
    groups: Vec<ReplicaGroup>,

    /// Common upload size in elements after [`Self::prepare`].
    capacity: usize,

    /// Size of a converted element in bytes.
    width: usize,
}

impl ArrayRestore<'_> {
    /// Returns the devices that will receive their buffers from a collective instead of the host uploader.
    pub(super) fn receivers(&self) -> HashSet<DeviceId> {
        if self.exchange_on_host {
            return HashSet::new();
        }
        self.groups
            .iter()
            .filter(|group| group.spans_processes())
            .flat_map(|group| group.devices[1..].iter().map(Device::id))
            .collect()
    }

    /// Returns the host bytes required per element for a CPU exchange, or zero for ordinary uploads. The exchange holds
    /// the contribution, its hexadecimal encoding, the gathered string and the decoded value. Allow for the gathered
    /// string to double as it grows. Device broadcasts reuse the ordinary upload budget.
    pub(super) fn working_width(&self) -> usize {
        if self.exchange_on_host && self.groups.iter().any(ReplicaGroup::spans_processes) { 10 * self.width } else { 0 }
    }

    /// Checks parameter order and chooses a chunk size all participants can accommodate before reading any data.
    pub(super) fn prepare(
        &mut self,
        path: &ParameterPath,
        descriptor: &ArrayDescriptor,
        fill: Option<&HostArray>,
        capacity: usize,
    ) -> Result<usize, CheckpointError> {
        self.digest.update(format!("{path:?} {descriptor:?}"));
        if let Some(fill) = fill {
            self.digest.update(fill.storage_bytes());
        }

        let mut request = self.digest.finalize_reset().to_vec();

        // Leave space for hexadecimal encoding and the other contributions in a coordination service message.
        let capacity = if self.working_width() != 0 { capacity.min((1 << 20) / self.width) } else { capacity };
        request.extend_from_slice(&capacity.to_le_bytes());
        self.broadcast.agree_to_continue(self.context)?;
        self.capacity = self.broadcast.negotiate_capacity(&request, self.context)?;
        Ok(self.capacity)
    }

    /// Consumes the next chunk of one local slice. A read or upload failure is reported by the enclosing load.
    pub(super) fn read(
        &mut self,
        count: usize,
        read: impl FnOnce() -> Result<Vec<u8>, CheckpointError>,
    ) -> Result<Vec<u8>, CheckpointError> {
        self.context.validate_not_canceled()?;
        self.skip_remote()?;
        let Some(group) = self.groups.get_mut(self.next_group) else {
            return Err(CheckpointError::InvalidArgument { message: "unexpected local checkpoint upload".into() });
        };

        let processes = &self.broadcast.processes;
        let index = processes.process_index();
        let elements = group.remaining.min(self.capacity);
        if elements != count {
            return Err(CheckpointError::InvalidArgument {
                message: "checkpoint upload does not match the replica group".into(),
            });
        }

        let reader = group.devices[0].process_index();
        let mut bytes = if index == reader { read()? } else { Vec::new() };

        if self.exchange_on_host && group.spans_processes() {
            self.broadcast.agree_to_continue(self.context)?;
            let values = processes.exchange("restore-bytes", &bytes, self.context.recorder())?;
            if index != reader {
                let position = processes.participants().position(|peer| peer == reader).unwrap();
                bytes = values.into_iter().nth(position).unwrap();
            }
        }

        group.remaining -= elements;
        if group.remaining == 0 {
            self.next_group += 1;
        }

        Ok(bytes)
    }

    /// Finishes the CPU exchanges while their host buffers are still reserved. For device broadcasts, releases the
    /// reservation after the last upload and before launching the first collective. Processes without a device in
    /// the current group still join every agreement.
    pub(super) fn finish(
        mut self,
        path: &ParameterPath,
        array: Array,
        reservation: MemoryReservation,
    ) -> Result<Array, CheckpointError> {
        self.skip_remote()?;
        if self.next_group != self.groups.len() {
            return Err(CheckpointError::InvalidArgument { message: "missing local checkpoint upload".into() });
        }
        if self.exchange_on_host {
            return Ok(array);
        }

        // Other loads can reuse the host space while the device collective runs.
        drop(reservation);

        let groups = self.groups.iter().filter(|group| group.spans_processes());
        self.broadcast.broadcast_slices(path, array, groups, self.context)
    }

    /// Advances to the next local upload, joining CPU exchanges for slices that only peers need.
    fn skip_remote(&mut self) -> Result<(), CheckpointError> {
        let processes = &self.broadcast.processes;
        while let Some(group) = self.groups.get(self.next_group) {
            let index = processes.process_index();
            if group.devices[0].process_index() == index || (self.exchange_on_host && group.is_local(index)) {
                break;
            }

            if self.exchange_on_host && group.spans_processes() {
                for _ in 0..group.remaining.div_ceil(self.capacity) {
                    self.broadcast.agree_to_continue(self.context)?;
                    processes.exchange("restore-bytes", &[], self.context.recorder())?;
                }
            }
            self.next_group += 1;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;
    use std::thread;
    use std::time::Duration;

    #[cfg(feature = "safetensors")]
    use std::sync::Barrier;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{DataType, Layout, ShardingDimension, TiledLayout};
    use ryft_pjrt::{ClientOptions, CpuClientOptions};
    use ryft_xla::{DistributedRuntime, Platform, Session};

    #[cfg(feature = "safetensors")]
    use ryft_core::{MemoryBudget, MemoryLimits};

    use crate::contexts::tests::test_context;
    use crate::formats::tests::TestFormat;
    use crate::tests::RecordingFileSystem;
    use crate::xla::XlaProcessBarrier;
    use crate::xla::tests::with_two_processes;
    use crate::{
        Checkpointable, CheckpointableSaver, Checkpointables, HostArrayHandler, JsonHandler, LocalProcessBarrier,
        SaveOptions, StatefulCheckpointable, StatefulHandler,
    };

    #[cfg(feature = "safetensors")]
    use crate::xla::tests::with_processes;
    #[cfg(feature = "safetensors")]
    use crate::{Cancellation, ParameterizedOptions, ProcessBarrier, SafetensorsFormat};

    use super::*;

    /// Places all devices in one CPU client so XLA can compile a collective over the whole mesh.
    fn local_session(devices: usize) -> Session {
        let options = CpuClientOptions { device_count: Some(devices), ..Default::default() };
        Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap()
    }

    /// Selects the device path for tests of individual upload and broadcast steps.
    fn device_restore(processes: MultiprocessingOptions) -> CollectiveRestore {
        CollectiveRestore { processes, assigned: Mutex::default(), stopped: AtomicBool::new(false) }
    }

    /// Creates a distributed CPU loader with the barrier used by shared saves.
    fn distributed_loader(
        runtime: &DistributedRuntime,
        devices: usize,
    ) -> Context<ParameterizedHandler<XlaArrayHandler>> {
        let options = CpuClientOptions { device_count: Some(devices), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .distributed_runtime(runtime.clone())
            .build()
            .unwrap();
        let mesh = session
            .mesh([MeshAxis::new("x", devices * runtime.process_count(), MeshAxisType::Explicit).unwrap()])
            .unwrap();
        let processes = MultiprocessingOptions::new(runtime.process_index(), runtime.process_count())
            .unwrap()
            .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())))
            .with_barrier_timeout(Some(Duration::from_secs(10)));
        Context::new(ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(TestFormat)))
            .with_multiprocessing_options(processes)
    }

    /// Uses Safetensors so the tests can distinguish header reads from payload ranges.
    #[cfg(feature = "safetensors")]
    fn safetensors_loader(
        runtime: &DistributedRuntime,
        devices: usize,
    ) -> Context<ParameterizedHandler<XlaArrayHandler>> {
        let context = distributed_loader(runtime, devices);
        let handler = context.handler().clone().with_format(Arc::new(SafetensorsFormat));
        context.with_handler(handler)
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let state = (
            HostArray::vector((0u8..13).collect()).unwrap(),
            HostArray::scalar(255u8).unwrap(),
            HostArray::vector(Vec::<u8>::new()).unwrap(),
        );
        Context::default().save(&path, &state, &SaveOptions::default()).unwrap();
        let types = state.parameter_types().unwrap();
        with_two_processes(|index, runtime| {
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let context = safetensors_loader(runtime, 2);
            let independent = context.load(&path, types.clone()).unwrap();
            assert_eq!(independent.0.copy_to_host_bytes().unwrap(), (0u8..13).collect::<Vec<_>>());
            let independent_reads = filesystem.take_reads();

            let limit = if index == 0 { 80 } else { 40 };
            let context = context.with_memory_limits(MemoryLimits::new().with_read_bytes(limit));
            let (values, scalar, empty) = context.load_and_broadcast(&path, types.clone()).unwrap();
            assert_eq!(values.addressable_shards().count(), 2);
            for shard in values.addressable_shards() {
                assert_eq!(shard.copy_to_host_bytes().unwrap(), (0u8..13).collect::<Vec<_>>());
            }
            assert_eq!(scalar.copy_to_host_bytes().unwrap(), [255]);
            assert!(empty.copy_to_host_bytes().unwrap().is_empty());

            let reads = filesystem.take_reads();
            assert_eq!(&reads[..2], &independent_reads[..2]);
            let sizes = reads[2..].iter().map(|(_, range)| range.end - range.start).collect::<Vec<_>>();
            assert_eq!(sizes, if index == 0 { vec![4, 4, 4, 1] } else { vec![1] });
        });
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_subset() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let matrix = HostArray::matrix(2, 5, (0u8..10).collect()).unwrap();
        Context::default().save(&path, &matrix, &SaveOptions::default()).unwrap();
        with_processes(3, |index, runtime| {
            let mut context = safetensors_loader(runtime, 1);
            if index == 0 {
                return;
            }
            let processes = context
                .multiprocessing_options()
                .clone()
                .with_primary_process(Some(2))
                .unwrap()
                .with_participants([1, 2])
                .unwrap();
            context = context.with_multiprocessing_options(processes);
            let handler = context.handler().clone().with_options(
                ParameterizedOptions::default()
                    .with_data_type_conversion(true)
                    .with_shape_adjustment(HostArray::scalar(99u16).unwrap()),
            );
            let context = context.with_handler(handler);
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let result = context.load_and_broadcast(path, ArrayType::new_static(DataType::U16, [2, 6])).unwrap();
            assert_eq!(
                result.copy_to_host().unwrap().elements::<u16>().unwrap(),
                [0, 1, 2, 3, 4, 99, 5, 6, 7, 8, 9, 99]
            );
            assert_eq!(filesystem.take_reads().len() > 2, index == 1);
        });
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_sharded() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let matrix = HostArray::matrix(3, 5, (0u8..15).collect()).unwrap();
        Context::default().save(&path, &matrix, &SaveOptions::default()).unwrap();
        with_two_processes(|index, runtime| {
            let context = safetensors_loader(runtime, 2);
            let session = context.handler().parameter_handler().session();
            let axes = [
                MeshAxis::new("replica", 2, MeshAxisType::Explicit).unwrap(),
                MeshAxis::new("column", 2, MeshAxisType::Explicit).unwrap(),
            ];
            let mesh = session.mesh(axes).unwrap();
            let sharding = Sharding::new(
                mesh.logical_mesh().clone(),
                vec![ShardingDimension::replicated(), ShardingDimension::sharded(["column"])],
            )
            .unwrap();
            let handler = XlaArrayHandler::new(session, mesh).with_chunk_byte_size(4);
            let context = context.with_handler(ParameterizedHandler::new(handler, Arc::new(SafetensorsFormat)));
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let result = context
                .load_and_broadcast(&path, matrix.r#type().into_owned().with_sharding(sharding).unwrap())
                .unwrap();
            assert_eq!(result.copy_to_host().unwrap(), matrix);
            let reads = filesystem.take_reads();
            assert_eq!(
                reads[2..].iter().map(|(_, range)| range.end - range.start).sum::<u64>(),
                if index == 0 { 9 } else { 6 }
            );
        });
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_without_remote_replicas() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let values = HostArray::vector((0u8..5).collect()).unwrap();
        Context::default().save(&path, &values, &SaveOptions::default()).unwrap();
        with_two_processes(|index, runtime| {
            let context = safetensors_loader(runtime, 1).with_memory_limits(MemoryLimits::new().with_transfer_bytes(1));
            let mesh = context.handler().parameter_handler().mesh().logical_mesh();
            let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let target = values.r#type().into_owned().with_sharding(sharding).unwrap();
            let result = context.load_and_broadcast(&path, target).unwrap();
            let expected = if index == 0 { vec![0, 1, 2] } else { vec![3, 4] };
            assert_eq!(result.addressable_shards().next().unwrap().copy_to_host_bytes().unwrap(), expected);

            // The second device contributes the additive identity. It needs no exchange or checkpoint read.
            let sharding = Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap();
            let target = values.r#type().into_owned().with_sharding(sharding).unwrap();
            let filesystem = Arc::new(RecordingFileSystem::default());
            let checkpoint = FileSystemPath::new(filesystem.clone(), &path);
            let result = context.load_and_broadcast(checkpoint, target).unwrap();
            let expected = if index == 0 { vec![0, 1, 2, 3, 4] } else { vec![0; 5] };
            assert_eq!(result.addressable_shards().next().unwrap().copy_to_host_bytes().unwrap(), expected);
            assert_eq!(filesystem.take_reads().len(), if index == 0 { 7 } else { 2 });

            // A replicated value cannot fit the exchange buffers under this same limit.
            let result = context.load_and_broadcast(&path, values.r#type().into_owned());
            assert_eq!(
                result.unwrap_err(),
                CheckpointError::ParameterConversion {
                    path: "$".to_string(),
                    message: "restoring `u8` as `u8` requires 10 bytes of host memory".to_string(),
                },
            );
        });
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_disjoint_groups() {
        /// Checks the transfer budget even when the current process has already uploaded its last local slice.
        #[derive(Debug)]
        struct CheckedExchange(XlaProcessBarrier, TransferContext);

        impl ProcessBarrier for CheckedExchange {
            fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
                self.0.wait(key, timeout)
            }

            fn exchange(
                &self,
                key: &str,
                processes: &MultiprocessingOptions,
                value: &[u8],
                timeout: Option<Duration>,
            ) -> Result<Vec<Vec<u8>>, CheckpointError> {
                if key == "restore-bytes" {
                    assert_eq!(MemoryBudget::Upload.limit(&self.1), 0);
                }
                self.0.exchange(key, processes, value, timeout)
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let values = HostArray::vector((0u8..7).collect()).unwrap();
        Context::default().save(&path, &values, &SaveOptions::default()).unwrap();
        with_processes(4, |index, runtime| {
            // Two elements and their exchange buffers use the entire transfer budget.
            let limits = MemoryLimits::new().with_transfer_bytes(20);
            let budget = TransferContext::from(limits.clone());
            let context = safetensors_loader(runtime, 1).with_memory_limits(limits);
            let barrier = CheckedExchange(XlaProcessBarrier::new(runtime.clone()), budget.clone());
            let processes = context.multiprocessing_options().clone().with_barrier(Arc::new(barrier));
            let context = context.with_multiprocessing_options(processes);
            let session = context.handler().parameter_handler().session();
            let mesh = session
                .mesh([
                    MeshAxis::new("slice", 2, MeshAxisType::Explicit).unwrap(),
                    MeshAxis::new("replica", 2, MeshAxisType::Explicit).unwrap(),
                ])
                .unwrap();
            let sharding =
                Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["slice"])]).unwrap();
            let handler = XlaArrayHandler::new(session, mesh).with_chunk_byte_size(2);
            let context = context.with_handler(ParameterizedHandler::new(handler, Arc::new(SafetensorsFormat)));
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let result = context
                .load_and_broadcast(&path, values.r#type().into_owned().with_sharding(sharding).unwrap())
                .unwrap();
            let expected = if index < 2 { vec![0, 1, 2, 3] } else { vec![4, 5, 6] };
            assert_eq!(MemoryBudget::Upload.limit(&budget), 20);
            assert_eq!(result.addressable_shards().next().unwrap().copy_to_host_bytes().unwrap(), expected);
            let reads = filesystem.take_reads();
            assert_eq!(reads[2..].iter().map(|(_, range)| range.end - range.start).sum::<u64>(), [4, 0, 3, 0][index]);
        });
    }

    #[test]
    fn test_context_load_and_broadcast_read_failure() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let state = (HostArray::scalar(7u8).unwrap(), HostArray::scalar(11u8).unwrap());
        let format = Arc::new(TestFormat);
        Context::new(ParameterizedHandler::new(HostArrayHandler, format.clone()))
            .save(&path, &state, &SaveOptions::default())
            .unwrap();
        with_two_processes(|index, runtime| {
            let context = distributed_loader(runtime, 1);
            let filesystem = Arc::new(RecordingFileSystem::default().with_failed_allocation("array_1"));
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let result = context.load_and_broadcast(&path, state.parameter_types().unwrap());
            if index == 1 {
                assert!(matches!(
                    result,
                    Err(CheckpointError::FileSystem(FileSystemError::Allocation { path, bytes: usize::MAX, .. }))
                        if path.ends_with("array_1")
                ));
            } else {
                assert!(matches!(result, Err(CheckpointError::Barrier { key, message })
                        if key == "restore" && message.starts_with("process 1 failed: cannot allocate ")
                        && message.contains("array_1")));
            }
            let reads = filesystem.take_reads();
            assert_eq!(reads.len(), 1);
            assert!(reads[0].0.ends_with(format!("array_{index}")));
        });
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_errors() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let value = HostArray::scalar(13u8).unwrap();
        Context::default().save(&path, &value, &SaveOptions::default()).unwrap();
        with_two_processes(|index, runtime| {
            let context = safetensors_loader(runtime, 1);
            let valid = value.r#type().into_owned();
            let invalid = ArrayType::scalar(DataType::U16);
            let result = context.load_and_broadcast(&path, if index == 0 { valid.clone() } else { invalid.clone() });
            let mismatch = CheckpointError::InvalidArray {
                name: "$".to_string(),
                message: format!("parameter `$` must have type `{invalid}` but the stored array has type `{valid}`"),
            };
            if index == 0 {
                assert_eq!(
                    result.unwrap_err(),
                    CheckpointError::Barrier {
                        key: "restore".to_string(),
                        message: format!("process 1 failed: {mismatch}"),
                    }
                );
            } else {
                assert_eq!(result.unwrap_err(), mismatch);
            }

            let handler = context
                .handler()
                .clone()
                .with_options(ParameterizedOptions::default().with_data_type_conversion(true));
            let context = context.with_handler(handler);
            let result = context.load_and_broadcast(&path, if index == 0 { valid.clone() } else { invalid });
            let disagreement = CheckpointError::InvalidArgument {
                message: "participants requested different checkpoint parameters or placements".to_string(),
            };
            assert_eq!(result.unwrap_err(), disagreement);

            let handler =
                context.handler().clone().with_options(ParameterizedOptions::default().with_partial_load(true));
            let partial = context.clone().with_handler(handler);

            // Keep the same root path when one process finishes before the other.
            let result = if index == 0 {
                partial.load_and_broadcast(&path, valid.clone()).map(|_| ())
            } else {
                partial.load_and_broadcast(&path, Vec::<ArrayType>::new()).map(|_| ())
            };
            assert_eq!(result.unwrap_err(), disagreement);
            assert_eq!(context.load_and_broadcast(&path, valid).unwrap().copy_to_host_bytes().unwrap(), [13]);
        });
    }

    #[test]
    fn test_context_load_and_broadcast_single_participant() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let format = Arc::new(TestFormat);
        let value = HostArray::scalar(42u8).unwrap();
        Context::new(ParameterizedHandler::new(HostArrayHandler, format.clone()))
            .save(&path, &value, &SaveOptions::default())
            .unwrap();
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), format);
        let context = Context::new(handler);
        let result = context.load_and_broadcast(&path, ArrayType::scalar(DataType::U8)).unwrap();
        assert_eq!(result.copy_to_host().unwrap(), value);

        let processes = MultiprocessingOptions::new(0, 2).unwrap();
        for (primary, message) in [
            (Some(0), "2 processes that share a primary process need a barrier"),
            (None, "collective restore requires a shared primary"),
        ] {
            let processes = processes.clone().with_primary_process(primary).unwrap();
            let context = context.clone().with_multiprocessing_options(processes);
            let result = context.load_and_broadcast(&path, ArrayType::scalar(DataType::U8));
            assert_eq!(result.unwrap_err(), CheckpointError::InvalidArgument { message: message.to_string() });
        }
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_load_and_broadcast_async() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let value = HostArray::scalar(13u8).unwrap();
        Context::default().save(&path, &value, &SaveOptions::default()).unwrap();
        let started = Barrier::new(2);
        with_two_processes(|index, runtime| {
            let context = safetensors_loader(runtime, 1);
            let r#type = value.r#type().into_owned();

            // Delay the second process until cancellation is pending on the first.
            if index == 1 {
                started.wait();
            }
            let mut response = context.load_and_broadcast_async(&path, r#type.clone()).unwrap();
            if index == 0 {
                assert_eq!(response.cancel(), Cancellation::Requested);
                started.wait();
            }
            assert!(matches!(response.result(None), Err(CheckpointError::Canceled)));

            let mut retry = context.load_and_broadcast_async(&path, r#type).unwrap();
            assert_eq!(retry.result(None).unwrap().copy_to_host_bytes().unwrap(), [13]);
        });
    }

    #[test]
    fn test_context_load_checkpointables_and_broadcast() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("step");
        let writer = test_context();
        let model = HostArray::vector(vec![2u8, 3]).unwrap();
        let optimizer = HostArray::vector(vec![5u8, 7]).unwrap();
        let json = JsonHandler::default();
        let entries = Checkpointables::new().with("model", writer.handler(), &model).with("step", &json, &42).with(
            "optimizer",
            writer.handler(),
            &optimizer,
        );
        writer.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

        with_two_processes(|index, runtime| {
            let context = distributed_loader(runtime, 1);
            let processes = context.multiprocessing_options().clone().with_primary_process(Some(1)).unwrap();
            let context = context.with_multiprocessing_options(processes);
            let filesystem = Arc::new(RecordingFileSystem::default());
            let checkpoint = FileSystemPath::new(filesystem.clone(), &path);
            let requests = (
                ("model", context.handler(), model.r#type().into_owned()),
                ("step", &json, ()),
                ("optimizer", context.handler(), optimizer.r#type().into_owned()),
            );
            let (weights, step, moments) = context.load_checkpointables_and_broadcast(&checkpoint, requests).unwrap();
            assert_eq!(weights.copy_to_host_bytes().unwrap(), [2, 3]);
            assert_eq!(step, json!(42));
            assert_eq!(moments.copy_to_host_bytes().unwrap(), [5, 7]);

            // Equal slices go to different readers even across entry boundaries. Both processes read the checkpoint
            // record and two array indexes. Only the primary reads the JSON payload.
            let entry = if index == 0 { "model" } else { "optimizer" };
            assert_eq!(filesystem.take_reads(), [(path.join(entry).join("array_0"), 0..2)]);
            assert_eq!(filesystem.whole_read_count(), if index == 0 { 3 } else { 4 });
        });
    }

    #[test]
    fn test_context_load_checkpointables_and_broadcast_errors() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("step");
        let json = JsonHandler::default();
        let entries = Checkpointables::new().with("a", &json, &1).with("aa", &json, &2);
        Context::without_handler().save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

        with_two_processes(|index, runtime| {
            let context = distributed_loader(runtime, 1);
            let filesystem = Arc::new(RecordingFileSystem::default());
            let path = FileSystemPath::new(filesystem.clone(), &path);
            let disagreement = CheckpointError::InvalidArgument {
                message: "participants requested different checkpoint generations, entries or handlers".to_string(),
            };

            // The names would be identical if concatenated without preserving entry boundaries.
            let names = if index == 0 { ["a", "aa"] } else { ["aa", "a"] };
            let requests = ((names[0], &json, ()), (names[1], &json, ()));
            assert_eq!(context.load_checkpointables_and_broadcast(&path, requests), Err(disagreement.clone()));

            let result = if index == 0 {
                context.load_checkpointables_and_broadcast(&path, ())
            } else {
                context.load_checkpointables_and_broadcast(&path, (("a", &json, ()),)).map(|_| ())
            };
            assert_eq!(result, Err(disagreement.clone()));

            // A matching entry name alone cannot identify the JSON file.
            let handler = if index == 0 { json.clone() } else { JsonHandler::new("other").unwrap() };
            let requests = (("a", handler, ()),);
            assert_eq!(context.load_checkpointables_and_broadcast(&path, requests), Err(disagreement));

            // A missing second name on one process must stop the first reader before it opens either payload.
            let name = if index == 0 { "aa" } else { "missing" };
            let requests = (("a", &json, ()), (name, &json, ()));
            let missing = CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{path}` has no checkpointable named `missing`"),
            };
            let expected = if index == 0 {
                CheckpointError::Barrier { key: "restore".to_string(), message: format!("process 1 failed: {missing}") }
            } else {
                missing
            };
            assert_eq!(context.load_checkpointables_and_broadcast(&path, requests), Err(expected));
            assert_eq!(filesystem.whole_read_count(), 4);

            let requests = (("aa", &json, ()), ("a", &json, ()));
            assert_eq!(context.load_checkpointables_and_broadcast(&path, requests), Ok((json!(2), json!(1))));
        });
    }

    #[test]
    fn test_context_load_checkpointables_and_broadcast_json() {
        let directory = tempfile::tempdir().unwrap();
        let path = &directory.path().join("step");
        let other = &directory.path().join("other");
        let handler = JsonHandler::new("counter.json").unwrap();
        let writer = Context::new(handler.clone());
        // The quotes around the string complete the first 1 MiB message. The second entry needs a partial chunk.
        let exact = &"a".repeat((1 << 20) - 2);
        let longer = &format!("{exact}bc");
        let entries = Checkpointables::new().with("a", &handler, exact).with("b", &handler, longer);
        writer.save_checkpointables(path, &entries, &SaveOptions::new()).unwrap();
        writer.save_checkpointables(other, &entries, &SaveOptions::new()).unwrap();
        let requests = (("a", &handler, PhantomData::<String>), ("b", &handler, PhantomData::<String>));
        let (a, b) = writer.load_checkpointables_and_broadcast(path, requests).unwrap();
        assert_eq!((&a, &b), (exact, longer));

        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = Context::without_handler().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    // The generation is checked even for a request with no arrays or other payloads.
                    let selected = if index == 0 { path } else { other };
                    assert_eq!(
                        context.load_checkpointables_and_broadcast(selected, ()),
                        Err(CheckpointError::InvalidArgument {
                            message: "participants requested different checkpoint generations, entries or handlers"
                                .into(),
                        }),
                    );

                    // Only the primary sees the storage error. Its peer must stop before waiting for the first chunk.
                    let missing = (("a", JsonHandler::default(), ()),);
                    let error = context.load_checkpointables_and_broadcast(path, missing).unwrap_err();
                    let file = path.join("a/metadata").display().to_string();
                    if index == 0 {
                        assert!(matches!(error, CheckpointError::FileSystem(FileSystemError::Io { path, .. })
                            if path == file));
                    } else {
                        let prefix = format!("process 0 failed: failed to access `{file}`");
                        assert!(matches!(error, CheckpointError::Barrier { key, message }
                            if key == "restore" && message.starts_with(&prefix)));
                    }

                    let (a, b) = context.load_checkpointables_and_broadcast(path, requests).unwrap();
                    assert_eq!((&a, &b), (exact, longer));
                });
            }
        });
    }

    #[test]
    fn test_context_load_checkpointables_and_broadcast_async() {
        /// Each process stores its own JSON cursor, independently of the shared JSON counter.
        struct Cursor(Vec<u8>);

        impl StatefulCheckpointable for Cursor {
            fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                JsonHandler::default().save(directory, &self.0, &MultiprocessingOptions::default())
            }

            fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                self.0 = JsonHandler::default().load(directory, PhantomData)?;
                Ok(())
            }
        }

        /// A checkpoint that can move from host arrays to distributed XLA arrays.
        #[derive(Checkpointable)]
        #[checkpoint(crate = "crate")]
        struct State<P> {
            /// This process's position in the dataset.
            #[checkpoint(stateful, per_process)]
            loader: Cursor,

            /// The global sample count, decoded directly into the declared type.
            #[checkpoint(json)]
            samples: u128,

            /// Replicated weights.
            model: P,
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("step");
        with_two_processes(|index, runtime| {
            let context = distributed_loader(runtime, 1);
            let writer = test_context().with_multiprocessing_options(context.multiprocessing_options().clone());
            let state = State {
                loader: Cursor(vec![index as u8, 9]),
                samples: u128::MAX,
                model: HostArray::scalar(13u8).unwrap(),
            };
            writer.save_checkpointables(&path, &state.checkpointables(&writer), &SaveOptions::new()).unwrap();

            let mut cursor = Cursor(Vec::new());
            let other = StatefulHandler::PerProcess { process_index: 1 - index, process_count: 2 };
            let wrong = (("loader", other, &mut cursor),);
            assert_eq!(
                context.load_checkpointables_and_broadcast(&path, wrong),
                Err(CheckpointError::InvalidArgument {
                    message: "stateful handler does not match the process restoring the checkpoint".to_string(),
                }),
            );
            assert!(cursor.0.is_empty());

            // The peer that decodes the counter successfully must still stop before changing its local cursor.
            let local = StatefulHandler::per_process(context.multiprocessing_options());
            let json = JsonHandler::default();
            let loader = ("loader", local, &mut cursor);
            if index == 0 {
                let requests = (("samples", json, PhantomData::<String>), loader);
                let result = context.load_checkpointables_and_broadcast(&path, requests);
                let file = path.join("samples/metadata").display().to_string();
                assert!(matches!(result, Err(CheckpointError::InvalidFile { path, .. }) if path == file));
            } else {
                let requests = (("samples", json, PhantomData::<u128>), loader);
                let result = context.load_checkpointables_and_broadcast(&path, requests);
                assert!(matches!(result, Err(CheckpointError::Barrier { key, message })
                    if key == "restore" && message.starts_with("process 0 failed: ")));
            }
            assert!(cursor.0.is_empty());

            let requests =
                State::<Array>::checkpoint_loads(&context, Cursor(Vec::new()), state.model.r#type().into_owned());
            let mut response = context.load_checkpointables_and_broadcast_async(&path, requests).unwrap();
            let restored = response.result(None).unwrap();
            assert_eq!(restored.loader.0, state.loader.0);
            assert_eq!(restored.samples, u128::MAX);
            assert_eq!(restored.model.copy_to_host_bytes().unwrap(), [13]);
        });
    }

    #[test]
    fn test_collective_restore_broadcast_slices() {
        let session = local_session(4);
        let mesh = session
            .mesh([
                MeshAxis::new("column", 2, MeshAxisType::Explicit).unwrap(),
                MeshAxis::new("copy", 2, MeshAxisType::Manual).unwrap(),
            ])
            .unwrap();
        let devices = mesh.devices();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::sharded(["column"])],
        )
        .unwrap()
        .with_varying_manual_axes(["copy"])
        .unwrap();

        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(layout);
        let bits = [0x80000000u32, 0x7fc01234, 1, 0xff800000];
        let left = bits.into_iter().flat_map(u32::to_ne_bytes).collect::<Vec<_>>();
        let right = [3f32, 4.].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();

        let mut uploads = [left.clone(), right].into_iter();
        let input = Array::from_host_chunk_reader_on_devices(
            &session,
            r#type,
            mesh.clone(),
            Some(sharding),
            left.len(),
            |id| id != devices[0].id(),
            |_, _| Ok(uploads.next().unwrap()),
        )
        .unwrap();
        assert!(input.shards()[0].buffer().is_none());

        // The caller must supply the source even when the receiver has a buffer.
        let missing = ReplicaGroup { devices: vec![devices[0], devices[1]], remaining: 0 };
        assert!(matches!(
            missing.prepare_broadcast(&input),
            Err(XlaError::Array(error)) if matches!(*error, ArrayError::MissingShardBuffer { .. })
        ));

        // Only the wider slice participates. The other devices must keep their original allocations.
        let group = ReplicaGroup { devices: vec![devices[1], devices[0]], remaining: 0 };
        let restore = device_restore(MultiprocessingOptions::default());

        let context = TransferContext::default();
        let output = restore
            .broadcast_slices(&ParameterPath::root(), input.clone(), [&group].into_iter(), &context)
            .unwrap();
        assert_eq!(output.r#type(), input.r#type());
        assert_eq!(output.mesh(), &mesh);
        assert_eq!(output.sharding(), input.sharding());
        assert_eq!(output.shards()[0].copy_to_host_bytes().unwrap(), left);
        assert_eq!(output.shards()[1].copy_to_host_bytes().unwrap(), left);
        for index in [2, 3] {
            assert!(Arc::ptr_eq(input.shards()[index].buffer().unwrap(), output.shards()[index].buffer().unwrap()));
        }
    }

    #[test]
    fn test_collective_restore_broadcast_slices_scalar() {
        let session = local_session(2);
        let mesh = session.mesh([MeshAxis::new("copy", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let devices = mesh.devices().to_vec();
        let varying = Sharding::replicated(mesh.logical_mesh().clone(), 0).with_varying_manual_axes(["copy"]).unwrap();

        let input = Array::from_host_shards(
            &session,
            ArrayType::scalar(DataType::Boolean),
            mesh,
            Some(varying),
            [(devices[0].id(), &[1u8][..]), (devices[1].id(), &[0u8][..])],
        )
        .unwrap();

        let group = ReplicaGroup { devices, remaining: 0 };
        let restore = device_restore(MultiprocessingOptions::default());

        let context = TransferContext::default();
        let output = restore
            .broadcast_slices(&ParameterPath::root(), input.clone(), [&group].into_iter(), &context)
            .unwrap();
        assert_eq!(output.shards()[0].copy_to_host_bytes().unwrap(), [1]);
        assert_eq!(output.shards()[1].copy_to_host_bytes().unwrap(), [1]);

        assert!(context.cancel());
        assert!(matches!(
            restore.broadcast_slices(&ParameterPath::root(), input, [&group].into_iter(), &context),
            Err(CheckpointError::Canceled)
        ));
    }

    #[test]
    fn test_replica_group_prepare_broadcast() {
        let session = local_session(2);
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.logical_mesh().clone(), 1).with_varying_manual_axes(["x"]).unwrap();
        let mut devices = session.devices().unwrap();
        devices.reverse();
        let bytes = (0..=255).collect::<Vec<u8>>();

        let input = Array::from_host_shards(
            &session,
            ArrayType::new_static(DataType::U8, [256]),
            mesh,
            Some(varying),
            [(devices[0].id(), bytes.as_slice()), (devices[1].id(), &[0; 256][..])],
        )
        .unwrap();

        let group = ReplicaGroup { devices, remaining: 0 };
        let (compiled, input) = group.prepare_broadcast(&input).unwrap();
        let output = compiled.executable().execute(&session, input).unwrap();
        for shard in output.addressable_shards() {
            assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes);
        }
    }

    #[test]
    fn test_array_restore_read_on_receiver() {
        let restore = device_restore(MultiprocessingOptions::new(1, 2).unwrap());
        let context = TransferContext::default();
        let axis = MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap();
        let logical = LogicalMesh::new(vec![axis]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(0, 0), Device::new(1, 1)]).unwrap();
        let r#type = ArrayType::new_static(DataType::U16, [3]);
        let mut array = restore.array_restore(&mesh, &r#type, None, false, &context).unwrap();
        array.capacity = 2;
        assert_eq!(array.working_width(), 0);

        assert_eq!(array.receivers(), HashSet::from([1]));
        array.skip_remote().unwrap();
        assert_eq!(array.next_group, 1);
        assert!(matches!(array.read(2, || unreachable!()), Err(CheckpointError::InvalidArgument { .. })));

        // The next parameter goes to this process. Only its source device needs a host upload.
        let mut array = restore.array_restore(&mesh, &r#type, None, false, &context).unwrap();
        array.capacity = 2;
        assert_eq!(array.receivers(), HashSet::from([0]));
        assert_eq!(array.read(2, || Ok(vec![1; 4])), Ok(vec![1; 4]));
        assert!(context.cancel());
        assert_eq!(array.read(1, || unreachable!()), Err(CheckpointError::Canceled));
    }

    #[test]
    fn test_array_restore_skip_remote() {
        let restore = device_restore(MultiprocessingOptions::new(0, 2).unwrap());
        let context = TransferContext::default();
        let logical = LogicalMesh::new(vec![
            MeshAxis::new("row", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("copy", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let mesh = DeviceMesh::new(
            logical.clone(),
            vec![Device::new(0, 1), Device::new(1, 0), Device::new(2, 1), Device::new(3, 0)],
        )
        .unwrap();
        let sharding = Sharding::new(logical, vec![ShardingDimension::sharded(["row"])]).unwrap();
        let r#type = ArrayType::new_static(DataType::U8, [5]);
        let mut array = restore.array_restore(&mesh, &r#type, Some(&sharding), false, &context).unwrap();
        array.capacity = 3;

        // Process zero holds both slices but only uploads the shorter one. No callback consumes the first slice.
        assert_eq!(array.receivers(), HashSet::from([1, 2]));
        assert_eq!(array.read(2, || Ok(vec![3, 4])), Ok(vec![3, 4]));
        assert_eq!(array.next_group, 2);
    }

    #[test]
    fn test_collective_restore_array_restore() {
        let context = TransferContext::default();
        let axis = MeshAxis::new("x", 3, MeshAxisType::Explicit).unwrap();
        let logical = LogicalMesh::new(vec![axis]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(2, 1), Device::new(1, 0), Device::new(0, 0)]).unwrap();
        for _ in 0..2 {
            let restore = device_restore(MultiprocessingOptions::new(0, 2).unwrap());

            // Six bytes on process 1, then two and four on process 0. A tie goes to the first device again.
            for (data_type, size, source) in
                [(DataType::U16, 3, 2), (DataType::U8, 2, 1), (DataType::U8, 4, 1), (DataType::U8, 1, 2)]
            {
                let r#type = ArrayType::new_static(data_type, [size]);
                let array = restore.array_restore(&mesh, &r#type, None, false, &context).unwrap();
                assert_eq!(array.groups[0].devices[0].id(), source);
                assert_eq!(array.receivers().len(), 2);
                assert!(!array.receivers().contains(&source));
            }
        }
    }
}
