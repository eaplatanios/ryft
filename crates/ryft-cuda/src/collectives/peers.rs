//! Execution of a cuTile program with immutable inputs on two to eight local GPUs.
//!
//! Each rank owns its local inputs and the outputs it will receive. Each output element has one writer. All uploads
//! finish before any kernel launches, and no kernel consumes another kernel's result. By default, each rank can finish
//! before its peers start. [`CudaPeerKernel::submit_with_protocol`] orders launches with CUDA events and can copy
//! output windows between two ranks before publishing their results.
//!
//! A gathered input holds all shards in rank order. The upload writes the local shard in place. Ordinarily the launcher
//! copies the other shards on the launch stream before running the kernel. For
//! [per-shard launches](CompiledPeerKernel::uses_per_shard_launches), a second stream can copy the remote shards
//! while the kernel processes local rows.
//!
//! A [summed input](PeerBinding::SummedInput) reads each rank's contribution through a multicast mapping. Uploads
//! target the local [aliases]. All upload streams finish before the first consuming grid, and no kernel can write to
//! either alias. For a [multicast output](PeerBinding::MulticastOutput), each rank writes its own contiguous shard
//! through the multicast mapping. Only the host transfer reads a local alias, after every writing grid completes. A
//! group of more than two devices supports one unchunked gather, one summed input or one multicast output.
//!
//! A pair can [stage](ryft_kernels::PeerStaging) multiple inputs. Each parameter owns a separate copy and publication
//! flags, even when two parameters refer to the same immutable source. This lets the two windows use different chunk
//! sizes. Consumers use the staged copies only after acquiring all flags for all their windows. Otherwise they read the
//! original inputs directly. The launcher clears every incoming flag before either kernel starts, even on repeated
//! submissions.
//!
//! For a staged gather the upload marks all local chunks ready and the peer publishes the other shard during execution.
//! Each staged window belongs to one shard, so a missing publication sends the reader to the same window in the peer's
//! immutable input.
//!
//! [aliases]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html

use std::mem::size_of_val;
use std::ptr;

use ryft_core::{Array, ArrayAddressing, ArrayType, DeviceMesh};
use ryft_kernels::{KernelParameterAccess, PeerBinding, PeerKernel, PeerProtocol};

use crate::collectives::storage::{Multicast, Storage, validate_devices};
use crate::collectives::{
    Completion, CudaCollectiveGeneration, CudaCollectiveSchedule, CudaCollectiveSubmission, State,
};
use crate::drivers::{CudaDriver, CudaDriverApi, CudaKernelLoadError, CudaLoadedKernel, CudaUnloadError};
use crate::ffi::{CUctx_st, CUevent_st, CUstream_st, CollectiveApi, EVENT_DISABLE_TIMING, NOT_READY, VirtualMemoryApi};
use crate::kernels::cutile::{CompiledPeerKernel, PARAMETER_ALIGNMENT, PtxTensorMap};
use crate::launches::CudaLaunchParameters;
use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaKernelParameterBinding, CudaStream, CudaVersion, Error,
};

/// A compiled peer kernel, one primary context per device and reusable storage for one generation at a time.
///
/// Supply each rank's local inputs to [`Self::upload`] in declaration order. [`Self::submit`] launches the same program
/// on every rank. A [gathered input](PeerBinding::GatheredInput) shares storage with the first result on each device. A
/// [summed input](PeerBinding::SummedInput) or [multicast output](PeerBinding::MulticastOutput) requires hardware
/// multicast on every rank. A pair can also read inputs in place and write exclusively to outputs on the other device.
/// Neither an NCCL operation nor a device barrier is required.
///
/// Await the submission before reading any outputs. Cancellation drains all ranks and discards their results. Use
/// [`Self::shutdown`] to observe cleanup errors.
///
/// The following kernel exchanges vectors and subtracts the received values from the local input. Each rank supplies
/// one vector. The first result comes from the local computation and the second from the peer's store.
///
/// ```no_run
/// use ryft_core::{Array, ArrayType, DataType};
/// use ryft_cuda::collectives::CudaPeerKernel;
/// use ryft_cuda::kernels::cutile::{Compiler, Target};
/// use ryft_kernels::{KernelPending, KernelSchedule};
/// use ryft_macros::kernel;
///
/// #[kernel(crate = "ryft_kernels")]
/// fn exchange(
///     #[input(data_type = F32, rank = 1)] local: &Array,
///     #[input(peer = local)] remote: &Array,
///     #[output(data_type = F32, shape = [local.shape()[0]])] difference: &mut Array,
///     #[output(peer, data_type = F32, shape = [local.shape()[0]])] sent: &mut Array,
/// ) {
///     let values = local.load();
///     difference.store(values - remote.load());
///     sent.store(values);
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let definition = exchange::definition(&ArrayType::new_static(DataType::F32, [2]))?;
/// let compiled = Compiler::from_env().compile_peer(&definition, Target::new(10, 0)?, &KernelSchedule::default())?;
///
/// // SAFETY: The application owns two NVLink-connected B200s, trusts its compiler and excludes capture and resets.
/// let mut pair = unsafe { CudaPeerKernel::new([0, 1], compiled) }?;
/// let a = Array::vector(vec![2f32, 3.])?;
/// let b = Array::vector(vec![5f32, 1.])?;
/// let generation = pair.upload([&[a], &[b.clone()]])?;
///
/// pair.submit(generation)?.r#await()?;
/// assert_eq!(pair.download(generation, 0)?, [Array::vector(vec![-3f32, 2.])?, b]);
///
/// pair.shutdown()?;
/// # Ok(())
/// # }
/// ```
pub struct CudaPeerKernel {
    /// Absent after explicit teardown. A lost submission keeps all native owners alive until process exit.
    group: Option<Box<Group>>,

    /// Tracks uploads and publication for all ranks together.
    state: State,
}

impl CudaPeerKernel {
    /// Retains the CUDA primary contexts and loads the kernel on each device without issuing work. Device order fixes
    /// the logical rank of each participant and therefore the order of gathered shards.
    ///
    /// # Errors
    ///
    /// Requires 64-bit Linux, CUDA 13, one distinct ordinal per rank matching the kernel target, bidirectional peer
    /// access between every pair and virtual memory management. A summed input or multicast output also requires a
    /// shared multicast fabric. Returns driver, allocation and loading failures.
    ///
    /// # Safety
    ///
    /// The caller must supply a trusted cubin matching its declared ABI and devices on a common NVLink fabric. CUDA's
    /// peer access query alone cannot identify the fabric. Keep all contexts free of stream capture and device resets
    /// throughout the session. These requirements let applications use their own compiled artifacts and external CUDA
    /// installations without transferring context ownership to Ryft.
    pub unsafe fn new<const N: usize>(devices: [i32; N], kernel: CompiledPeerKernel) -> Result<Self, Error> {
        let ranks = kernel.definition().ranks();
        if N != ranks {
            return Err(Error::invalid_argument(format!("peer kernel expects {ranks} devices but got {N}")));
        }
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::unavailable("cuTile peer kernels require 64-bit Linux"));
        }

        let driver = CudaDriver::load(CudaVersion::CUDA_13_0)?;
        validate_devices(&driver, &devices, kernel.artifact().target_architecture())?;

        let mut group = Box::new(Group {
            cuda: driver.api().collective_api()?,
            memory: driver.api().virtual_memory_api()?,
            multicast: None,
            ranks: devices.into_iter().map(|device| Rank { device, ..Rank::default() }).collect(),
            driver,
            kernel,
        });

        if let Err(error) = group.initialize(&devices) {
            return match group.release() {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        Ok(Self { group: Some(group), state: State::Empty })
    }

    /// Replaces every rank's local inputs. Do not pass arrays for peer parameters.
    ///
    /// # Errors
    ///
    /// Checks all signatures before touching any rank. A failed transfer invalidates the session.
    pub fn upload<const N: usize>(&mut self, inputs: [&[Array]; N]) -> Result<CudaCollectiveGeneration, Error> {
        self.state.validate_idle()?;
        let group = self.group.as_ref().unwrap();
        group
            .kernel
            .definition()
            .validate_inputs(inputs)
            .map_err(|error| Error::invalid_argument(error.to_string()))?;

        self.state.upload(|| group.upload(&inputs))
    }

    /// Starts work on every device. The same generation can be submitted repeatedly. Each launch follows the copies for
    /// the shards it reads or both devices' flag resets for staged inputs. No kernel waits for its peer to launch.
    ///
    /// # Errors
    ///
    /// Rejects stale or foreign generations. After [`Error::Submission`] the session cannot be reused.
    pub fn submit(&mut self, generation: CudaCollectiveGeneration) -> Result<CudaCollectiveSubmission<'_>, Error> {
        self.submit_with_schedule(generation, CudaCollectiveSchedule::Overlapped)
    }

    /// Selects when to copy incoming shards for a kernel compiled with one launch per shard. The default
    /// [overlapped schedule](CudaCollectiveSchedule::Overlapped) starts local computation on every rank,
    /// then submits one incoming copy per rank in each round. Each remote launch waits for its own copy. The
    /// [serial schedule](CudaCollectiveSchedule::Serial) finishes all copies on a rank before its first launch.
    /// Other kernels retain their compiled execution order with either schedule.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::submit`].
    pub fn submit_with_schedule(
        &mut self,
        generation: CudaCollectiveGeneration,
        schedule: CudaCollectiveSchedule,
    ) -> Result<CudaCollectiveSubmission<'_>, Error> {
        let group = self.group.as_ref().unwrap();
        self.state.submit(generation, || {
            group.submit(schedule)?;
            Ok(group.as_ref())
        })
    }

    /// Runs the compiled kernel once per rank using a reusable [protocol](PeerProtocol). The protocol's mesh must list
    /// the CUDA ordinals passed to [`Self::new`] in rank order on process zero. Use the same kernel definition and peer
    /// bindings as for compilation. An equivalent deserialized kernel also qualifies.
    ///
    /// [Verification](ryft_kernels::PeerKernel::verify_protocol) resolves the counted signals and waits before any work
    /// is queued. An [unverified protocol](ryft_kernels::PeerKernel::unverified_protocol) relies on the caller's
    /// ordering proof. Both paths use CUDA events to order whole invocations. A rank with multiple shards copies
    /// and launches them on one stream. The body itself has no semaphore arguments.
    ///
    /// A pair can also [load](ryft_kernels::PeerStep::Load), [store](ryft_kernels::PeerStep::Store) or
    /// [multicast](ryft_kernels::PeerStep::MulticastStore) disjoint output windows after both launches. A
    /// [peer output](PeerBinding::Output) is readable on both devices and writable on its producer. A local output
    /// is accessible only on its own device. Each copy requires its source to be readable on the writer of its
    /// destination.
    ///
    /// # Errors
    ///
    /// In addition to the errors of [`Self::submit`], rejects a different device assignment, incompatible kernels,
    /// reductions, overlapping copies, inaccessible windows and transfers on a group larger than two or on hardware
    /// multicast outputs. A rejected protocol preserves the current upload.
    pub fn submit_with_protocol<const N: usize>(
        &mut self,
        generation: CudaCollectiveGeneration,
        protocol: &PeerProtocol<'_, N>,
    ) -> Result<CudaCollectiveSubmission<'_>, Error> {
        let group = self.group.as_ref().unwrap();
        let copies = Rank::output_copies(&group.ranks, group.kernel.definition(), protocol)?;

        self.state.submit(generation, || {
            group.submit_protocol(protocol, &copies)?;
            Ok(group.as_ref())
        })
    }

    /// Downloads the given rank's outputs. When present, the [gathered input](PeerBinding::GatheredInput) comes first,
    /// followed by the declared outputs in declaration order. A [multicast output](PeerBinding::MulticastOutput)
    /// contains all shards in rank order along the first axis on each device.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranks and unpublished generations. Propagates transfer and array validation failures.
    pub fn download(&self, generation: CudaCollectiveGeneration, rank: usize) -> Result<Vec<Array>, Error> {
        let group = self.group.as_ref().unwrap();
        self.state.validate_readback(generation, rank, group.ranks.len())?;
        group.download(rank)
    }

    /// Unloads all modules and releases the mappings, streams and contexts.
    ///
    /// # Errors
    ///
    /// Reports cleanup failures. Unknown completion retains all ranks' resources until process exit.
    pub fn shutdown(mut self) -> Result<(), Error> {
        self.close()
    }

    /// Releases or retains all ranks together because a peer read can outlive the source rank's kernel.
    fn close(&mut self) -> Result<(), Error> {
        let Some(group) = self.group.take() else { return Ok(()) };
        if let Err(error) = self.state.validate_idle() {
            std::mem::forget(group);
            return Err(error);
        }

        group.release()
    }
}

impl Drop for CudaPeerKernel {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            error.record_cleanup_error();
        }
    }
}

/// Ranks sharing a single program and its parameter bindings.
struct Group {
    /// Keeps the driver library loaded and restores the caller's context after operations on any rank.
    driver: CudaDriver,

    /// Additional driver functions for primary contexts, streams and device storage.
    cuda: CollectiveApi,

    /// Clears mapped flags without a host transfer or a lookup on the submission path.
    memory: VirtualMemoryApi,

    /// Shared view and its local mappings for a summed input or multicast output.
    multicast: Option<Multicast>,

    /// Device resources in the order used for uploads, peer bindings and downloads.
    ranks: Vec<Rank>,

    /// Compiled program and parameter bindings shared by all launches.
    kernel: CompiledPeerKernel,
}

impl Group {
    /// Loads all modules before mapping inputs. For explicit PTX, upload any tensor maps only after validating
    /// the alignment of every rank's addresses.
    fn initialize(&mut self, devices: &[i32]) -> Result<(), Error> {
        let definition = self.kernel.definition();
        let parameters = definition.definition().operation().parameters();
        let types = self.kernel.compiled().parameter_types();
        let sizes = types
            .iter()
            .map(|array| {
                ArrayAddressing::new(array.clone())
                    .map(|layout| layout.storage_byte_len())
                    .map_err(|error| Error::invalid_argument(error.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let gather = definition.gathered_input();
        let staged = definition.staged_inputs();
        let shard_bytes = gather.map_or(0, |(_, source)| sizes[source]);
        if let Some((parameter, _)) = gather
            && shard_bytes.checked_mul(devices.len()) != Some(sizes[parameter])
        {
            return Err(Error::invalid_argument("each rank must supply an equal byte range of the gathered input"));
        }

        let sum = definition.summed_input();
        let output = definition.multicast_output();
        let multicast = if let Some((parameter, array)) = output {
            let bytes = ArrayAddressing::new(array.clone())
                .map_err(|error| Error::invalid_argument(error.to_string()))?
                .storage_byte_len();
            if sizes[parameter].checked_mul(devices.len()) != Some(bytes) {
                return Err(Error::invalid_argument(
                    "each rank must write an equal byte range of the multicast output",
                ));
            }
            Some((bytes, KernelParameterAccess::WriteOnly))
        } else {
            sum.map(|(_, source)| (sizes[source], KernelParameterAccess::ReadOnly))
        };

        let api = self.driver.api();
        self.driver.with_saved_context(|| {
            for rank in &mut self.ranks {
                // SAFETY: Only successful acquisitions transfer a handle to the group. All primary contexts stay
                // retained until all streams, events, modules and mappings have been released.
                unsafe {
                    let mut context = ptr::null_mut();
                    api.validate_status((self.cuda.retain())(&mut context, rank.device), "cuDevicePrimaryCtxRetain")?;
                    if context.is_null() {
                        return Err(Error::internal("cuDevicePrimaryCtxRetain returned a null context"));
                    }

                    rank.context = context;
                    rank.select(&self.driver)?;

                    rank.stream = Rank::create_stream(&self.driver, &self.cuda)?;

                    let mut event = ptr::null_mut();
                    api.validate_status((api.event_create())(&mut event, EVENT_DISABLE_TIMING), "cuEventCreate")?;
                    if event.is_null() {
                        return Err(Error::internal("cuEventCreate returned a null event"));
                    }

                    rank.completed = event;

                    // A rank has one fixed program, stream and primary context. The group owns the module until every
                    // rank finishes, so it needs neither cache lookups nor eviction events.
                    let context = self.driver.context_for_stream(rank.stream)?;
                    let capability = self.driver.device_compute_capability(rank.device)?;
                    let artifact = self.kernel.artifact();
                    artifact.validate_device_compatibility(rank.device, capability)?;
                    let module = self.driver.load_kernel(context, artifact).map_err(|error| match error {
                        CudaKernelLoadError::NoModule(error) | CudaKernelLoadError::Uncertain(error) => error,
                    })?;
                    rank.module = Some(module);
                }
            }

            if let Some((bytes, access)) = multicast {
                self.multicast = Some(Multicast::new(&self.driver, &self.memory, devices, bytes, access, |rank| {
                    self.ranks[rank].select(&self.driver)
                })?);
            }

            let mut shared = vec![false; parameters.len()];
            for &binding in definition.peers() {
                let position = match binding {
                    PeerBinding::Input { source, .. } | PeerBinding::StagedInput { source, .. } => source,
                    PeerBinding::Output { parameter } => parameter,
                    PeerBinding::GatheredInput { .. }
                    | PeerBinding::SummedInput { .. }
                    | PeerBinding::MulticastOutput { .. } => continue,
                };
                shared[position] = true;
            }

            for (index, rank) in self.ranks.iter_mut().enumerate() {
                rank.select(&self.driver)?;

                if let Some((parameter, _)) = gather {
                    // The upload supplies the owner's shard in place. Only a staged gather needs the peer to write the
                    // other half. For a stream copy all peers have read-only access.
                    let bytes = sizes[parameter];
                    let storage = if staged.is_empty() {
                        Storage::new(&self.driver, devices, index, bytes, KernelParameterAccess::ReadOnly)?
                    } else {
                        Storage::bidirectional(&self.driver, devices, index, bytes)?
                    };
                    rank.gather = rank.share(storage);
                    rank.outputs.push((types[parameter].clone(), rank.gather, bytes));
                }

                for layout in staged {
                    let bytes = layout.shards() * layout.flag_bytes();
                    let flags = rank.share(Storage::bidirectional(&self.driver, devices, index, bytes)?);
                    let input = if layout.is_gathered() {
                        // Each rank receives just the peer's half. The upload initializes its own half.
                        StagedInput {
                            copy: rank.gather,
                            destination: rank.gather + ((1 - index) * shard_bytes) as u64,
                            flags,
                            signals: flags + ((1 - index) * layout.flag_bytes()) as u64,
                        }
                    } else {
                        let bytes = layout.data_bytes();
                        let storage =
                            Storage::new(&self.driver, devices, index, bytes, KernelParameterAccess::WriteOnly)?;
                        let copy = rank.share(storage);
                        StagedInput { copy, destination: copy, flags, signals: flags }
                    };
                    rank.staged.push(input);
                }

                for (position, &bytes) in sizes.iter().enumerate() {
                    if let Some((parameter, array)) = output
                        && position == parameter
                    {
                        // Each launch gets exactly its own shard. Only readback uses the full local mapping.
                        let storage = self.multicast.as_ref().unwrap();
                        rank.addresses.push(storage.address() + (index * bytes) as u64);
                        rank.outputs.push((array.clone(), storage.local(index), devices.len() * bytes));
                        continue;
                    }

                    let access = parameters[position].access();
                    if access == KernelParameterAccess::ReadOnly
                        && definition.peers().binary_search_by_key(&position, PeerBinding::parameter).is_ok()
                    {
                        // A sum is the only multicast input. Pair bindings and gathers are resolved after all ranks own
                        // their storage.
                        rank.addresses.push(self.multicast.as_ref().map_or(0, Multicast::address));
                        continue;
                    }

                    let address = if gather.is_some_and(|(_, source)| position == source) {
                        rank.gather + (index * bytes) as u64
                    } else if sum.is_some_and(|(_, source)| position == source) {
                        self.multicast.as_ref().unwrap().local(index)
                    } else if shared[position] {
                        rank.share(Storage::new(&self.driver, devices, index, bytes, access)?)
                    } else {
                        rank.allocate(&self.driver, &self.cuda, bytes)?
                    };

                    rank.addresses.push(address);

                    if access == KernelParameterAccess::WriteOnly {
                        rank.outputs.push((types[position].clone(), address, bytes));
                    }
                }
            }

            // A stream gather reads each source in place. Multicast addresses are already final.
            if let Some((parameter, source)) = gather.filter(|_| staged.is_empty()) {
                Rank::bind_gather(&mut self.ranks, parameter, source, shard_bytes);
            }

            if let [first, second] = self.ranks.as_mut_slice() {
                // Readback keeps the receiver's original output addresses even when the other kernel writes.
                for &binding in definition.peers() {
                    match binding {
                        PeerBinding::Input { parameter, source }
                        | PeerBinding::StagedInput { parameter, source, .. } => {
                            first.addresses[parameter] = second.addresses[source];
                            second.addresses[parameter] = first.addresses[source];
                        }
                        PeerBinding::Output { parameter } => {
                            std::mem::swap(&mut first.addresses[parameter], &mut second.addresses[parameter]);
                        }
                        PeerBinding::GatheredInput { parameter, chunk_elements: Some(_), .. } => {
                            first.addresses[parameter] = second.gather;
                            second.addresses[parameter] = first.gather;
                        }
                        PeerBinding::GatheredInput { chunk_elements: None, .. }
                        | PeerBinding::SummedInput { .. }
                        | PeerBinding::MulticastOutput { .. } => (),
                    }
                }

                first.bind_staging(second);
                second.bind_staging(first);
            }

            // Each staged input adds two data pointers followed by two flag pointers. A shard can contain as little as
            // one 32-bit flag, so only those last two pointers can have weaker alignment.
            for rank in &self.ranks {
                for (position, address) in rank.addresses.iter().enumerate() {
                    let flag = position >= parameters.len() && (position - parameters.len()) % 4 >= 2;
                    let alignment = if flag { 4 } else { PARAMETER_ALIGNMENT };
                    if !address.is_multiple_of(alignment) {
                        return Err(Error::internal("CUDA returned a misaligned peer kernel allocation"));
                    }
                }
            }

            if self.kernel.uses_per_shard_launches() {
                for (index, rank) in self.ranks.iter_mut().enumerate() {
                    rank.select(&self.driver)?;
                    rank.prepare_shards(&self.driver, &self.cuda, index, types, self.kernel.tensor_maps())?;
                }
            }

            Ok(())
        })
    }

    /// Finishes every host copy before a non-blocking stream can read any input.
    fn upload(&self, inputs: &[&[Array]]) -> Result<(), Error> {
        let api = self.driver.api();
        self.driver.with_saved_context(|| {
            for (index, (rank, &arrays)) in self.ranks.iter().zip(inputs).enumerate() {
                rank.select(&self.driver)?;
                for (position, array) in self.kernel.definition().local_inputs().zip(arrays) {
                    let bytes = array.storage_bytes();

                    // SAFETY: All signatures and storage lengths were checked before any transfer. Each destination
                    // belongs to this rank. The synchronous driver call consumes the host storage before returning.
                    api.validate_status(
                        unsafe { (self.cuda.upload())(rank.addresses[position], bytes.as_ptr().cast(), bytes.len()) },
                        "cuMemcpyHtoD",
                    )?;
                }

                if let [layout] = self.kernel.definition().staged_inputs()
                    && layout.is_gathered()
                {
                    // Mark every local chunk ready for this generation. The byte fill makes each `i32` positive. Only
                    // the peer's half is reset when the same inputs are submitted again.
                    let flags = rank.staged[0].flags + (index * layout.flag_bytes()) as u64;

                    // SAFETY: The owner's half is writable and idle. The upload stream completes before any launch.
                    api.validate_status(
                        unsafe { (self.memory.fill())(flags, 1, layout.flag_bytes(), ptr::null_mut()) },
                        "cuMemsetD8Async",
                    )?;
                }

                // SAFETY: Host uploads use the current context's default stream. Synchronizing it also separates local
                // writes from later multicast reads of the same physical allocations.
                api.validate_status(
                    unsafe { (self.cuda.stream_synchronize())(ptr::null_mut()) },
                    "cuStreamSynchronize",
                )?;
            }
            Ok(())
        })
    }

    /// Binds the compiled kernel arguments on each device. If a copy, reset, wait or launch fails, the caller retains
    /// all ranks because any stream may already have outstanding work.
    fn submit(&self, schedule: CudaCollectiveSchedule) -> Result<(), Error> {
        self.driver.with_saved_context(|| {
            self.reset_flags()?;
            self.launch(&self.ranks, schedule)
        })
    }

    /// A wait captures the producer's latest event record when enqueued. Each body runs after its prerequisites have
    /// recorded completion. The submission publishes all ranks together, so its completion check also satisfies every
    /// terminal wait in [`PeerProtocol::after`].
    fn submit_protocol<const N: usize>(
        &self,
        protocol: &PeerProtocol<'_, N>,
        copies: &[OutputCopy],
    ) -> Result<(), Error> {
        self.driver.with_saved_context(|| {
            self.reset_flags()?;
            for &index in protocol.order() {
                self.launch_serial(&self.ranks[index], protocol.before()[index])?;
            }

            // The first copy follows both launches. For each subsequent copy, stream order covers earlier
            // writes on the same device and the peer's last record covers every write on the other device.
            for copy in copies {
                let rank = &self.ranks[copy.writer];
                rank.select(&self.driver)?;
                self.wait(rank, &self.ranks[1 - copy.writer])?;
                self.copy_bytes(copy.destination, copy.source, copy.bytes, rank.stream)?;
                self.record(rank, rank.stream)?;
            }

            Ok(())
        })
    }

    /// Waits on a retained event with the consumer's context current.
    fn wait(&self, rank: &Rank, producer: &Rank) -> Result<(), Error> {
        // SAFETY: CUDA permits cross-context waits. The group retains both contexts, streams and events until
        // every submitted operation has completed.
        self.driver.api().validate_status(
            unsafe { (self.cuda.stream_wait())(rank.stream, producer.completed, 0) },
            "cuStreamWaitEvent",
        )
    }

    /// Records one event per rank after clearing every staged input on its stream. Both records precede either wait, so
    /// neither stream can wait for work that depends on the other wait.
    /// Each [wait](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html) captures the latest record at
    /// enqueue time. Both waits precede the first reuse of an event to record kernel completion.
    fn reset_flags(&self) -> Result<(), Error> {
        let staged = self.kernel.definition().staged_inputs();
        if staged.is_empty() {
            return Ok(());
        }

        let api = self.driver.api();
        for rank in &self.ranks {
            rank.select(&self.driver)?;
            // SAFETY: Both previous kernels are idle. Each private stream clears only its own writable mapping. Both
            // ranks retain these addresses and events until all work on both streams completes.
            unsafe {
                for (input, layout) in rank.staged.iter().zip(staged) {
                    api.validate_status(
                        (self.memory.fill())(input.signals, 0, layout.flag_bytes(), rank.stream),
                        "cuMemsetD8Async",
                    )?;
                }
                api.validate_status((api.event_record())(rank.completed, rank.stream), "cuEventRecord")?;
            }
        }

        for (index, rank) in self.ranks.iter().enumerate() {
            rank.select(&self.driver)?;
            self.wait(rank, &self.ranks[1 - index])?;
        }
        Ok(())
    }

    /// Start all independent local launches first. Then give every rank one incoming shard before scheduling the
    /// next round. Each copy reads an immutable input, so no rank needs to wait for a peer's launch.
    fn launch(&self, ranks: &[Rank], schedule: CudaCollectiveSchedule) -> Result<(), Error> {
        if schedule == CudaCollectiveSchedule::Overlapped && self.kernel.uses_per_shard_launches() {
            for rank in ranks {
                rank.select(&self.driver)?;
                self.compute(rank, rank.shards.as_ref().unwrap().local)?;
            }

            for (rank, index, last) in Rank::transfer_rounds(ranks) {
                rank.select(&self.driver)?;
                let stream = rank.shards.as_ref().unwrap().stream;
                self.copy(rank, index, stream)?;

                // A wait captures the latest event record at submission time. The next round can reuse the event
                // without changing this dependency. The final record on the compute stream covers both streams.
                self.record(rank, stream)?;

                self.wait(rank, rank)?;
                self.compute(rank, rank.transfers[index].0)?;

                if last {
                    self.record(rank, rank.stream)?;
                }
            }
        } else {
            for rank in ranks {
                self.launch_serial(rank, 0)?;
            }
        }

        Ok(())
    }

    /// Launches every copy and kernel on one rank's compute stream after any required producers.
    fn launch_serial(&self, rank: &Rank, producers: u8) -> Result<(), Error> {
        rank.select(&self.driver)?;
        for (index, producer) in self.ranks.iter().enumerate() {
            if producers & (1 << index) != 0 {
                self.wait(rank, producer)?;
            }
        }

        for index in 0..rank.transfers.len() {
            self.copy(rank, index, rank.stream)?;
        }

        if let Some(shards) = &rank.shards {
            self.compute(rank, shards.local)?;
            for &(shard, ..) in &rank.transfers {
                self.compute(rank, shard)?;
            }
        } else {
            self.compute(rank, 0)?;
        }

        self.record(rank, rank.stream)
    }

    /// Copies a remote shard into its logical slot on the rank's copy or compute stream.
    fn copy(&self, rank: &Rank, index: usize, stream: *mut CUstream_st) -> Result<(), Error> {
        let (_, destination, source, bytes) = rank.transfers[index];
        self.copy_bytes(destination, source, bytes, stream)
    }

    /// Copies disjoint ranges on the stream with write access to the destination.
    fn copy_bytes(&self, destination: u64, source: u64, bytes: usize, stream: *mut CUstream_st) -> Result<(), Error> {
        let api = self.driver.api();
        // SAFETY: Gather slots and checked output windows lie within retained, accessible mappings. Uploads have
        // completed. Stream order or event waits order the copy with respect to all reads and writes of its ranges.
        api.validate_status(
            unsafe { (api.memory_copy_async())(destination, source, bytes, stream) },
            "cuMemcpyDtoDAsync",
        )
    }

    /// Records a copy dependency or final completion in the selected rank's context.
    fn record(&self, rank: &Rank, stream: *mut CUstream_st) -> Result<(), Error> {
        let api = self.driver.api();

        // SAFETY: The rank owns the stream and event until all queued work finishes.
        api.validate_status(unsafe { (api.event_record())(rank.completed, stream) }, "cuEventRecord")
    }

    /// Bind the original arrays and, for a partitioned grid, the first logical index of this launch.
    fn compute(&self, rank: &Rank, shard: usize) -> Result<(), Error> {
        let mut arguments = Vec::with_capacity(self.kernel.artifact().abi().parameters().len());
        for binding in self.kernel.compiled().arguments() {
            arguments.push(match *binding {
                CudaKernelParameterBinding::Array(index) => {
                    // SAFETY: All ranks retain their checked addresses until every event completes.
                    unsafe { CudaDevicePointer::from_c_api(rank.addresses[index] as *mut _)? }.into()
                }
                CudaKernelParameterBinding::Scalar(value) => CudaKernelArgument::Scalar(value),
            });
        }

        if let Some(programs) = self.kernel.programs_per_shard() {
            // Lowering verifies the entire flattened grid fits in a signed 32-bit index.
            arguments.push(((programs as usize * shard) as i32).into());
        }

        // SAFETY: Each stream is private and lives in the selected, retained context.
        let stream = unsafe { CudaStream::from_c_api(rank.stream.cast())? };
        let artifact = self.kernel.artifact();
        let launch = CudaKernelLaunch::new(stream, arguments);
        launch.validate(artifact)?;
        let mut parameters = CudaLaunchParameters::new(artifact, &launch)?;
        if parameters.scratch_bytes() != 0 || parameters.section_count() != 1 {
            return Err(Error::internal("peer kernel arguments require an input snapshot"));
        }

        // SAFETY: The rank owns its module and stream. Each output element has one writer rank, staging resets precede
        // the launches and the validated frame needs no scratch. The final event covers all launches on this stream.
        // Even on partial submission, the group retains every module and allocation.
        let module = rank.module.as_ref().unwrap();
        unsafe { self.driver.submit(module, artifact.launch_dimensions(), rank.stream, &mut parameters, 0) }
            .map(|_| ())
            .map_err(|error| error.into_error(self.driver.api()))
    }

    /// Copies the selected rank's local outputs after the submission has published all results.
    fn download(&self, index: usize) -> Result<Vec<Array>, Error> {
        let rank = &self.ranks[index];
        self.driver.with_saved_context(|| {
            rank.select(&self.driver)?;

            let mut outputs = Vec::with_capacity(rank.outputs.len());
            for &(ref array, address, bytes) in &rank.outputs {
                let mut data = vec![0; bytes];

                // SAFETY: Each local mapping spans the full result. Every writer has completed before this copy starts,
                // including all writes through a multicast alias.
                self.driver.api().validate_status(
                    unsafe { (self.cuda.download())(data.as_mut_ptr().cast(), address, bytes) },
                    "cuMemcpyDtoH",
                )?;
                outputs.push(Array::new(array.clone(), data).map_err(|error| Error::internal(error.to_string()))?);
            }

            Ok(outputs)
        })
    }

    /// Unloads code while all contexts are retained. No launch is outstanding during cleanup.
    fn release(mut self) -> Result<(), Error> {
        let mut errors = Vec::new();
        self.driver.with_saved_context(|| {
            if let Some(multicast) = self.multicast.take()
                && let Err(error) =
                    multicast.release(&self.driver, &self.memory, |rank| self.ranks[rank].select(&self.driver))
            {
                errors.push(error);
            }

            for rank in &mut self.ranks {
                rank.release(&self.driver, &self.cuda, &mut errors);
            }

            // Keep all contexts alive until the last unmap. A rank that failed to initialize may have no context.
            for rank in &self.ranks {
                if !rank.context.is_null() {
                    // SAFETY: Each non-null slot holds exactly one primary context reference from initialization.
                    let status = unsafe { (self.cuda.release())(rank.device) };
                    if let Err(error) = self.driver.api().validate_status(status, "cuDevicePrimaryCtxRelease") {
                        errors.push(error);
                    }
                }
            }

            Error::combine(errors).map_or(Ok(()), Err)
        })
    }
}

impl Completion for Group {
    fn is_ready(&self) -> Result<bool, Error> {
        let api = self.driver.api();
        let mut ready = true;

        for rank in &self.ranks {
            // SAFETY: Each event remains live through completion and allows queries from any context.
            match unsafe { (api.event_query())(rank.completed) } {
                NOT_READY => ready = false,
                status => api.validate_status(status, "cuEventQuery")?,
            }
        }

        Ok(ready)
    }
}

/// A validated transfer between outputs whose addresses stay mapped for the duration of the submission.
#[derive(Debug, PartialEq, Eq)]
struct OutputCopy {
    /// Rank with write access to the destination and read access to the source.
    writer: usize,

    /// First byte of the source window.
    source: u64,

    /// First byte of the destination window.
    destination: u64,

    /// Common window size.
    bytes: usize,
}

/// Owns one device's resources as they are acquired. The address table includes both local allocations and borrowed
/// peer addresses. Only the local allocations in `private` and `shared` belong to this rank.
#[derive(Default)]
struct Rank {
    /// CUDA device ordinal used to retain and release the primary context.
    device: i32,

    /// Primary context retained until all ranks have finished releasing their peer mappings.
    context: *mut CUctx_st,

    /// Non-blocking stream used for every launch on this rank.
    stream: *mut CUstream_st,

    /// Private module loaded once for this context and retained through group completion.
    module: Option<CudaLoadedKernel>,

    /// Signals completion of all work on this rank. A wait for flag resets or an incoming copy captures the earlier
    /// record before the last launch replaces it. The final record must complete before resubmission.
    completed: *mut CUevent_st,

    /// Device addresses of local allocations used only by this rank's kernel.
    private: Vec<u64>,

    /// Local allocations mapped for peer access, including any staged copies and flags.
    shared: Vec<Storage>,

    /// Base of the local gather in rank order. Zero when the kernel has no gather.
    gather: u64,

    /// Shard index, destination, immutable peer address and byte count for each incoming gather copy.
    transfers: Vec<(usize, u64, u64, usize)>,

    /// Copy stream and local shard index for partitioned launches.
    shards: Option<ShardLaunches>,

    /// Local allocations for each staged input in physical parameter order.
    staged: Vec<StagedInput>,

    /// Launch addresses in parameter order. Peer bindings replace the corresponding entries with remote addresses.
    addresses: Vec<u64>,

    /// Published types, local addresses and byte counts in readback order, including incoming writes.
    outputs: Vec<(ArrayType, u64, usize)>,
}

impl Rank {
    /// Checks the proof's physical placement against the primary contexts held by this group.
    fn validate_mesh(ranks: &[Self], mesh: &DeviceMesh) -> Result<(), Error> {
        if mesh.device_count() != ranks.len()
            || mesh
                .devices()
                .iter()
                .zip(ranks)
                .any(|(device, rank)| device.process_index() != 0 || i32::try_from(device.id()) != Ok(rank.device))
        {
            return Err(Error::invalid_argument(
                "peer mesh must list the group's CUDA ordinals on process zero in rank order",
            ));
        }

        Ok(())
    }

    /// Checks the protocol against the ranks' devices and the compiled `kernel`. Then resolves the checked windows to
    /// device addresses before queuing any work. Only the destination's original writer has write access. Its stream
    /// can read remote peer outputs as well as its own private outputs.
    fn output_copies<const N: usize>(
        ranks: &[Self],
        kernel: &PeerKernel,
        protocol: &PeerProtocol<'_, N>,
    ) -> Result<Vec<OutputCopy>, Error> {
        Self::validate_mesh(ranks, protocol.mesh())?;
        if protocol.kernel().peers() != kernel.peers() {
            return Err(Error::invalid_argument("CUDA peer protocol requires the same peer bindings"));
        }

        // Clones share the bodies and block mappings. Deserialization gives their programs fresh identities,
        // so compare semantic keys when the original identities are unavailable.
        let source = protocol.kernel().definition();
        let compiled = kernel.definition();
        if source.operation() != compiled.operation()
            || source.body().entry_region().content_identity() != compiled.body().entry_region().content_identity()
        {
            let source = source.semantic_key().map_err(|error| Error::invalid_argument(error.to_string()))?;
            let compiled = compiled.semantic_key().map_err(|error| Error::invalid_argument(error.to_string()))?;
            if source != compiled {
                return Err(Error::invalid_argument("CUDA peer protocol requires the same kernel definition"));
            }
        }

        let kernel = protocol.kernel();
        let shared = |parameter| kernel.peers().contains(&PeerBinding::Output { parameter });
        let mut copies = Vec::with_capacity(protocol.transfers().len());
        for transfer in protocol.transfers() {
            if transfer.reduction().is_some() {
                return Err(Error::invalid_argument("CUDA peer protocols do not support load reductions"));
            }

            if N != 2 || kernel.multicast_output().is_some() {
                return Err(Error::invalid_argument("CUDA output copies require a pair of ranks and unicast buffers"));
            }

            let source = transfer.source();
            let destination = transfer.destination();
            let owner = source.owners().trailing_zeros() as usize;
            let from = ranks[owner].outputs[source.slot()].1 + source.bytes().start as u64;
            let bytes = source.bytes().len();
            for (index, rank) in ranks.iter().enumerate() {
                if destination.owners() & (1 << index) == 0 {
                    continue;
                }

                let to = rank.outputs[destination.slot()].1 + destination.bytes().start as u64;

                if from == to {
                    continue;
                }

                if from.abs_diff(to) < bytes as u64 {
                    return Err(Error::invalid_argument("CUDA output copies require disjoint windows"));
                }

                let writer = if shared(destination.parameter()) { 1 - index } else { index };
                if owner != writer && !shared(source.parameter()) {
                    return Err(Error::invalid_argument("CUDA output copy cannot read a private output on the peer"));
                }

                copies.push(OutputCopy { writer, source: from, destination: to, bytes });
            }
        }

        Ok(copies)
    }

    /// Creates a stream independent of the legacy default stream in this rank's current context.
    fn create_stream(driver: &CudaDriver, cuda: &CollectiveApi) -> Result<*mut CUstream_st, Error> {
        const NON_BLOCKING: u32 = 1;

        let mut stream = ptr::null_mut();

        // SAFETY: The caller selected a retained primary context. The rank owns each successful result.
        driver
            .api()
            .validate_status(unsafe { (cuda.stream_create())(&mut stream, NON_BLOCKING) }, "cuStreamCreate")?;
        if stream.is_null() {
            return Err(Error::internal("cuStreamCreate returned a null stream"));
        }

        Ok(stream)
    }

    /// Allocates rank-private storage in the current context and records it for cleanup.
    fn allocate(&mut self, driver: &CudaDriver, cuda: &CollectiveApi, bytes: usize) -> Result<u64, Error> {
        let mut address = 0;

        // SAFETY: The rank owns the selected context. Each allocation has a checked, non-zero byte count.
        driver.api().validate_status(unsafe { (cuda.allocate())(&mut address, bytes) }, "cuMemAlloc")?;

        if address == 0 {
            return Err(Error::internal("cuMemAlloc returned a null address"));
        }

        self.private.push(address);

        Ok(address)
    }

    /// Prepare a copy stream and any explicitly requested native tensor maps. Tile IR uses the ordinary arrays.
    fn prepare_shards(
        &mut self,
        driver: &CudaDriver,
        cuda: &CollectiveApi,
        local: usize,
        types: &[ArrayType],
        tensor_maps: &[PtxTensorMap],
    ) -> Result<(), Error> {
        self.shards = Some(ShardLaunches { stream: Self::create_stream(driver, cuda)?, local });
        if tensor_maps.is_empty() {
            return Ok(());
        }

        let api = driver.api();
        let mut descriptors = vec![[0u8; 128]; tensor_maps.len()];
        let bytes = size_of_val(descriptors.as_slice());
        let maps = self.allocate(driver, cuda, bytes)?;
        if !maps.is_multiple_of(128) {
            return Err(Error::internal("CUDA returned a misaligned tensor map allocation"));
        }

        for (index, map) in tensor_maps.iter().enumerate() {
            let parameter = map.parameter();
            let [rows, columns] = types[parameter].static_dimensions().unwrap()[..] else { unreachable!() };

            // SAFETY: The binding validated the element type, matrix dimensions and row stride. The launcher
            // checked every base for alignment and retains the entire mapping through completion.
            descriptors[index] = unsafe {
                api.encode_tensor_map(
                    self.addresses[parameter],
                    types[parameter].data_type(),
                    [rows, columns],
                    map.tile_shape(),
                )
            }?;

            self.addresses.push(maps + (index * 128) as u64);
        }

        // SAFETY: The transfer covers exactly the allocation above. The driver consumes the host bytes before
        // returning. Synchronize the default stream before either non-blocking stream can read the maps.
        api.validate_status(unsafe { (cuda.upload())(maps, descriptors.as_ptr().cast(), bytes) }, "cuMemcpyHtoD")?;

        // SAFETY: This rank's context owns the default stream used for the upload.
        api.validate_status(unsafe { (cuda.stream_synchronize())(ptr::null_mut()) }, "cuStreamSynchronize")
    }

    /// Binds the retained primary context inside a scope that restores the previous binding.
    fn select(&self, driver: &CudaDriver) -> Result<(), Error> {
        // SAFETY: The primary context remains retained until this rank releases all other resources.
        driver
            .api()
            .validate_status(unsafe { (driver.api().context_set_current())(self.context) }, "cuCtxSetCurrent")
    }

    /// Retains a mapping for cleanup and returns its common address for the launch arguments.
    fn share(&mut self, storage: Storage) -> u64 {
        let address = storage.address();
        self.shared.push(storage);
        address
    }

    /// Binds each local gather and routes all remote shards to their slots in logical rank order. The upload supplies
    /// the local slot, which remains the source for every peer until all launches finish.
    fn bind_gather(ranks: &mut [Self], parameter: usize, source: usize, bytes: usize) {
        let shards = ranks.iter().map(|rank| rank.addresses[source]).collect::<Vec<_>>();
        for (index, rank) in ranks.iter_mut().enumerate() {
            rank.addresses[parameter] = rank.gather;
            for (peer, &address) in shards.iter().enumerate() {
                if peer != index {
                    rank.transfers.push((peer, rank.gather + (peer * bytes) as u64, address, bytes));
                }
            }
        }
    }

    /// Yields the receiving rank, transfer index and whether this is its last copy. Each round starts one read
    /// from every source in a full group. A delayed subset still needs all the remote shards of the original group.
    fn transfer_rounds(ranks: &[Self]) -> impl Iterator<Item = (&Self, usize, bool)> {
        let count = ranks.first().map_or(0, |rank| rank.transfers.len());
        (0..count).flat_map(move |round| {
            ranks.iter().map(move |rank| {
                // The local shard is absent from the sorted transfer list. Starting at its index therefore selects
                // the next rank, wrapping back to rank zero for the last receiver.
                let local = rank.shards.as_ref().unwrap().local;
                (rank, (local + round) % count, round + 1 == count)
            })
        })
    }

    /// Appends one group of four pointers per staged input. Each kernel reads its local copy and publishes into the
    /// other rank's incoming shard.
    fn bind_staging(&mut self, peer: &Self) {
        for (local, remote) in self.staged.iter().zip(&peer.staged) {
            self.addresses.extend([local.copy, remote.destination, local.flags, remote.signals]);
        }
    }

    /// Attempts each independent cleanup, including resources acquired before an initialization failure.
    fn release(&mut self, driver: &CudaDriver, cuda: &CollectiveApi, errors: &mut Vec<Error>) {
        if self.context.is_null() {
            return;
        }

        if let Err(error) = self.select(driver) {
            errors.push(error);
            return;
        }

        let api = driver.api();

        // SAFETY: No launch remains outstanding. This rank's context is current and it owns the module.
        if let Some(module) = self.module.take()
            && let Err(CudaUnloadError::Uncertain(error) | CudaUnloadError::Unloaded(error)) =
                unsafe { driver.unload_kernel(&module) }
        {
            errors.push(error);
        }

        let mut record = |result: Result<(), Error>| {
            if let Err(error) = result {
                errors.push(error);
            }
        };

        for storage in &mut self.shared {
            record(storage.release(driver));
        }

        // SAFETY: These are the owned allocations and handles acquired before termination. No peer aliases are passed
        // to `cuMemFree`. All ranks are idle or no submission was ever attempted.
        unsafe {
            for &address in &self.private {
                record(api.validate_status((cuda.free())(address), "cuMemFree"));
            }

            if !self.completed.is_null() {
                record(api.validate_status((api.event_destroy())(self.completed), "cuEventDestroy"));
            }

            if !self.stream.is_null() {
                record(api.validate_status((cuda.stream_destroy())(self.stream), "cuStreamDestroy"));
            }

            if let Some(shards) = self.shards.take() {
                record(api.validate_status((cuda.stream_destroy())(shards.stream), "cuStreamDestroy"));
            }
        }
    }
}

/// Per-rank state for executing the local range while the other shards are in flight.
struct ShardLaunches {
    /// Non-blocking stream used exclusively for incoming copies.
    stream: *mut CUstream_st,

    /// Rank of the shard uploaded in place.
    local: usize,
}

/// Local device addresses for a single staged parameter. [`Rank::shared`] owns the mappings.
struct StagedInput {
    /// Entire local array available after a successful acquire.
    copy: u64,

    /// Start of the shard the peer writes in `copy`.
    destination: u64,

    /// Base of the publication map for the local array.
    flags: u64,

    /// Start of the flags the peer sets during execution.
    signals: u64,
}

#[cfg(test)]
mod tests {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use std::time::{Duration, Instant};

    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, Device, LogicalMesh, MeshAxis, MeshAxisType};
    use ryft_kernels::PeerStep::{Load, LoadReduce, MulticastStore, Run, Signal, Store, Wait};
    use ryft_kernels::{PeerReduction, PeerSignal, PeerStep, PeerWindow};
    use ryft_macros::kernel;

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use ryft_core::{ArrayElement, Typed, bf16};
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use ryft_kernels::{KernelPending, KernelSchedule};

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use crate::kernels::cutile::{Compiler, Options, Target};

    use super::*;

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    /// Delays every peer launch until rank zero completes. This also forces direct reads for unpublished chunks.
    fn submit_with_delayed_peer(session: &mut CudaPeerKernel, generation: CudaCollectiveGeneration) {
        let group = session.group.as_deref().unwrap();
        let submission = session.state.submit(generation, || {
            group.driver.with_saved_context(|| {
                group.reset_flags()?;
                group.launch(&group.ranks[..1], CudaCollectiveSchedule::Overlapped)?;
                let started = Instant::now();
                while !group.is_ready()? {
                    assert!(started.elapsed() < Duration::from_secs(30), "first rank waited for a peer launch");
                    std::thread::yield_now();
                }
                group.launch(&group.ranks[1..], CudaCollectiveSchedule::Overlapped)
            })?;
            Ok(group)
        });
        assert_eq!(submission.unwrap().r#await(), Ok(()));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_gpu() {
        /// Subtracts a peer input that follows the output in the physical signature. Swapping the inputs must reverse
        /// the sign of every non-zero result.
        #[kernel(crate = "ryft_kernels")]
        fn difference(
            #[input(data_type = F32, rank = 1)] local: &Array,
            #[output(data_type = F32, shape = [local.shape()[0]])] output: &mut Array,
            #[input(peer = local)] remote: &Array,
            #[output(peer, data_type = F32, shape = [local.shape()[0]])] sent: &mut Array,
        ) {
            let values = local.load();
            output.store(values - remote.load());
            sent.store(values);
        }

        let definition = difference::definition(&ArrayType::new_static(DataType::F32, [128])).unwrap();
        let compiled = Compiler::from_env()
            .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
            .unwrap();
        let source = serde_json::to_vec(&definition).unwrap();
        let definition = serde_json::from_slice(&source).unwrap();
        let restored =
            CompiledPeerKernel::from_manifest(&definition, compiled.manifest(), compiled.artifact().bytes().to_vec())
                .unwrap();

        let first = [Array::vector((0..128).map(|i| i as f32).collect::<Vec<_>>()).unwrap()];
        let second = [Array::vector(vec![7f32; 128]).unwrap()];
        let expected = definition.interpret([&first, &second], 1).unwrap();
        assert_eq!(expected[0][1], second[0]);
        assert_eq!(expected[1][1], first[0]);
        assert_eq!(expected[0][0].elements::<f32>().unwrap(), (0..128).map(|i| i as f32 - 7.0).collect::<Vec<_>>());

        // Restoring the kernel and reversing the physical devices must preserve the logical rank order.
        for (devices, binary) in [([0, 1], compiled), ([1, 0], restored)] {
            // SAFETY: Both cubins come from the same trusted local compilation. The test owns the NVLink pair.
            let mut pair = unsafe { CudaPeerKernel::new(devices, binary) }.unwrap();
            let generation = pair.upload([&first, &second]).unwrap();

            // A rejected upload must leave both ranks' previous inputs intact.
            assert!(matches!(
                pair.upload([&second, &[]]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "invalid number of inputs; expected 1 but got 0",
            ));
            assert_eq!(pair.submit(generation).unwrap().r#await(), Ok(()));
            for (rank, outputs) in expected.iter().enumerate() {
                assert_eq!(&pair.download(generation, rank).unwrap(), outputs);
            }

            assert_eq!(pair.submit(generation).unwrap().cancel(), Ok(()));
            assert!(matches!(
                pair.download(generation, 0),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA collective outputs have not been published for these inputs",
            ));

            let replacement = pair.upload([&second, &first]).unwrap();
            assert!(matches!(
                pair.submit(generation),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA collective inputs do not match the current upload",
            ));
            assert_eq!(pair.submit(replacement).unwrap().r#await(), Ok(()));
            for (rank, outputs) in expected.iter().rev().enumerate() {
                assert_eq!(&pair.download(replacement, rank).unwrap(), outputs);
            }

            // Rank one writes first. Rank zero acquires that write before its launch and publishes its own
            // write back to rank one. A rejected protocol must leave the same generation usable.
            let axis = MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap();
            let mesh = DeviceMesh::new(
                LogicalMesh::new(vec![axis]).unwrap(),
                devices.map(|id| Device::new(id as usize, 0)).into(),
            )
            .unwrap();
            let wait = Wait { semaphore: 0, count: 1 };
            let publish = Signal(&[PeerSignal::Single { rank: 1, semaphore: 0, count: 1 }]);
            let right = [Run, Signal(&[PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }]), wait];

            let inputs =
                PeerKernel::new(definition.definition().clone(), vec![PeerBinding::Input { parameter: 2, source: 0 }])
                    .unwrap();
            let protocol = inputs.verify_protocol(&mesh, [&[Run], &[Run]]).unwrap();
            assert!(matches!(
                pair.submit_with_protocol(replacement, &protocol),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA peer protocol requires the same peer bindings",
            ));

            let private =
                Store { rank: 1, source: PeerWindow::new(1, 0), destination: PeerWindow::new(1, 4), elements: 4 };
            let protocol = definition.verify_protocol(&mesh, [&[wait, Run, private, publish], &right]).unwrap();
            assert!(matches!(
                pair.submit_with_protocol(replacement, &protocol),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA output copy cannot read a private output on the peer",
            ));

            let window = |offset| PeerWindow::new(3, offset);
            let overlap = Store { rank: 0, source: window(1), destination: window(2), elements: 4 };
            let protocol = definition.verify_protocol(&mesh, [&[wait, Run, overlap, publish], &right]).unwrap();
            assert!(matches!(
                pair.submit_with_protocol(replacement, &protocol),
                Err(Error::InvalidArgument { message, .. }) if message == "CUDA output copies require disjoint windows",
            ));

            // Each copy consumes the previous destination, alternating the two devices' writer streams.
            let left = [
                wait,
                Run,
                Store { rank: 1, source: window(1), destination: window(10), elements: 4 },
                Load { rank: 1, source: window(10), destination: window(20), elements: 4 },
                MulticastStore { source: window(20), destination: window(30), elements: 4 },
                publish,
            ];
            let steps = [left.as_slice(), right.as_slice()];
            let verified = definition.verify_protocol(&mesh, steps).unwrap();
            let results = verified.interpret([&second, &first], 1).unwrap();

            // SAFETY: Both protocols use the exact step sequences, mesh and kernel verified above.
            let unchecked = unsafe { definition.unverified_protocol(&mesh, steps) }.unwrap();
            for protocol in [&verified, &unchecked] {
                assert_eq!(pair.submit_with_protocol(replacement, protocol).unwrap().r#await(), Ok(()));
                for (rank, outputs) in results.iter().enumerate() {
                    assert_eq!(&pair.download(replacement, rank).unwrap(), outputs);
                }
            }

            assert_eq!(pair.shutdown(), Ok(()));
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_staged_gpu() {
        /// A stale flag could expose data from a canceled launch, including in the middle of a row.
        #[kernel(crate = "ryft_kernels", grid(row = 2, column = COLUMNS))]
        fn copy<const COLUMNS: usize, const CHUNK: usize>(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = CHUNK, block = [2, 4], index = [row, column])] remote: &Array,
            #[output(data_type = F32, shape = [4, local.shape()[1]], block = [2, 4], index = [row, column])]
            result: &mut Array,
        ) {
            result.store(remote.load());
        }

        // One tile spans both rows in full. Two column tiles each read disjoint portions of two rows.
        for columns in [4, 8] {
            let local = ArrayType::new_static(DataType::F32, [4, columns]);
            let definition =
                if columns == 4 { copy::definition::<1, 4>(&local) } else { copy::definition::<2, 2>(&local) }.unwrap();
            let elements = 4 * columns;
            let compiled = Compiler::from_env()
                .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
                .unwrap();
            let restored = CompiledPeerKernel::from_manifest(
                &definition,
                compiled.manifest(),
                compiled.artifact().bytes().to_vec(),
            )
            .unwrap();
            let left = [Array::matrix(4, columns, (0..elements).map(|value| value as f32).collect()).unwrap()];
            let right =
                [Array::matrix(4, columns, (elements..2 * elements).map(|value| value as f32).collect()).unwrap()];

            for (devices, binary) in [([0, 1], compiled), ([1, 0], restored)] {
                // SAFETY: Both cubins come from the same trusted local compilation. The test owns the NVLink pair.
                let mut session = unsafe { CudaPeerKernel::new(devices, binary) }.unwrap();
                let generation = session.upload([&left, &right]).unwrap();
                assert_eq!(session.submit(generation).unwrap().r#await(), Ok(()));
                assert_eq!(session.download(generation, 0).unwrap(), right);
                assert_eq!(session.download(generation, 1).unwrap(), left);
                assert_eq!(session.submit(generation).unwrap().cancel(), Ok(()));

                // The first kernel sees a fresh input but no producer for the local copy. It must finish using direct
                // reads. Delaying the second kernel also makes every chunk of its own copy available before it starts.
                let replacement = session.upload([&right, &left]).unwrap();
                submit_with_delayed_peer(&mut session, replacement);
                assert_eq!(session.download(replacement, 0).unwrap(), left);
                assert_eq!(session.download(replacement, 1).unwrap(), right);
                assert_eq!(session.shutdown(), Ok(()));
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_multiple_staged_gpu() {
        // The first and third windows share a source but have independent chunks. A whole row of the smaller input is
        // read twice, and both row programs reuse the first two rows of the larger input.
        #[kernel(crate = "ryft_kernels", grid(row = 2, column = 2))]
        fn combine(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 2, block = [2, 4], index = [row, column])] tile: &Array,
            #[input(data_type = F32, rank = 2)] bias: &Array,
            #[input(peer = bias, chunk_elements = 4, block = [2, 4], index = [row, 0])] offset: &Array,
            #[input(peer = local, chunk_elements = 4, block = [2, 4], index = [0, column])] top: &Array,
            #[output(data_type = F32, shape = [4, 8], block = [2, 4], index = [row, column])] result: &mut Array,
        ) {
            result.store(tile.load() - offset.load() + top.load());
        }

        let definition = combine::definition(
            &ArrayType::new_static(DataType::F32, [4, 8]),
            &ArrayType::new_static(DataType::F32, [4, 4]),
        )
        .unwrap();
        let compiled = Compiler::from_env()
            .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
            .unwrap();
        let restored =
            CompiledPeerKernel::from_manifest(&definition, compiled.manifest(), compiled.artifact().bytes().to_vec())
                .unwrap();

        let [left, right] = [0, 32].map(|seed| {
            [
                Array::matrix(4, 8, (0..32).map(|i| (seed + i) as f32).collect()).unwrap(),
                Array::matrix(4, 4, (0..16).map(|i| (3 * seed + i * 5) as f32).collect()).unwrap(),
            ]
        });

        // SAFETY: The test owns the NVLink pair and restores the trusted local compiler's cubin.
        let mut session = unsafe { CudaPeerKernel::new([1, 0], restored) }.unwrap();
        for inputs in [[&left[..], &right[..]], [&right[..], &left[..]]] {
            let expected = definition.interpret(inputs, 4).unwrap();
            let generation = session.upload(inputs).unwrap();
            submit_with_delayed_peer(&mut session, generation);
            for (rank, outputs) in expected.iter().enumerate() {
                assert_eq!(&session.download(generation, rank).unwrap(), outputs);
            }

            assert_eq!(session.submit(generation).unwrap().r#await(), Ok(()));
            for (rank, outputs) in expected.iter().enumerate() {
                assert_eq!(&session.download(generation, rank).unwrap(), outputs);
            }
            assert_eq!(session.submit(generation).unwrap().cancel(), Ok(()));
        }
        assert_eq!(session.shutdown(), Ok(()));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_gathered_gpu() {
        // Three flags per shard put the second producer's signal address off a 16-byte boundary. The direct peer
        // binding reads the same source, so it must use the peer's own shard even when the array base differs.
        #[kernel(crate = "ryft_kernels", grid(row = 6))]
        fn gather(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(gather = local, chunk_elements = 4, block = [1, 4], index = [row, 0])] rows: &Array,
            #[input(peer = local, block = [1, 4], index = [0, 0])] remote: &Array,
            #[output(peer, data_type = F32, shape = [6, 4], block = [1, 4], index = [row, 0])] result: &mut Array,
        ) {
            result.store(rows.load() - remote.load());
        }

        let staged = gather::definition(&ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
        let mut bindings = staged.peers().to_vec();
        bindings[0] = PeerBinding::GatheredInput { parameter: 1, source: 0, chunk_elements: None };
        let streamed = PeerKernel::new(staged.definition().clone(), bindings).unwrap();
        let first = [Array::matrix(3, 4, (0..12).map(|i| i as f32).collect()).unwrap()];
        let second = [Array::matrix(3, 4, (12..24).map(|i| i as f32).collect()).unwrap()];

        for definition in [staged, streamed] {
            let compiled = Compiler::from_env()
                .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
                .unwrap();

            // SAFETY: The test owns the NVLink pair and trusts the local compiler.
            let mut session = unsafe { CudaPeerKernel::new([1, 0], compiled) }.unwrap();
            for inputs in [[&first[..], &second[..]], [&second[..], &first[..]]] {
                let expected = definition.interpret(inputs, 6).unwrap();
                let generation = session.upload(inputs).unwrap();
                submit_with_delayed_peer(&mut session, generation);
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }

                assert_eq!(session.submit(generation).unwrap().r#await(), Ok(()));
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }
            }
            assert_eq!(session.shutdown(), Ok(()));
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires eight NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_group_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = N))]
        fn gather<const N: usize>(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(gather = local, ranks = N, block = [1, 4], index = [row, 0])] rows: &Array,
            #[output(data_type = F32, shape = [N, 4], block = [1, 4], index = [row, 0])] result: &mut Array,
        ) {
            result.store(rows.load() + local.load());
        }

        /// Restores the program and exercises every logical rank with a changed generation and reversed ordinals.
        fn check<const N: usize>(devices: [i32; N], per_shard: bool) {
            let definition = gather::definition::<N>(&ArrayType::new_static(DataType::F32, [1, 4])).unwrap();
            let compiled = Compiler::from_env()
                .compile_peer_with_options(
                    &definition,
                    Target::new(10, 0).unwrap(),
                    &Options::new().with_per_shard_launches(per_shard),
                    &KernelSchedule::default(),
                )
                .unwrap();
            let source = serde_json::to_vec(&definition).unwrap();
            let definition = serde_json::from_slice(&source).unwrap();
            let restored = CompiledPeerKernel::from_manifest(
                &definition,
                compiled.manifest(),
                compiled.artifact().bytes().to_vec(),
            )
            .unwrap();

            // SAFETY: The test owns the NVLink group and trusts the local compiler. A short device list must fail
            // before the driver acquires a context.
            let short = unsafe { CudaPeerKernel::new([1, 0], compiled) };
            assert!(matches!(short, Err(Error::InvalidArgument { message, .. })
                if message == format!("peer kernel expects {N} devices but got 2")));

            // SAFETY: The restored cubin came from the same local compilation on this group of devices.
            let mut session = unsafe { CudaPeerKernel::new(devices, restored) }.unwrap();
            let mut previous = None;
            for seed in [0, 32] {
                let shards: [[Array; 1]; N] = std::array::from_fn(|rank| {
                    let values = (0..4).map(|column| (seed + rank * 4 + column) as f32).collect();
                    [Array::matrix(1, 4, values).unwrap()]
                });
                let inputs = shards.each_ref().map(|shard| &shard[..]);
                let expected = definition.interpret(inputs, N).unwrap();
                let generation = session.upload(inputs).unwrap();
                if let Some(stale) = previous.replace(generation) {
                    assert!(matches!(session.submit(stale), Err(Error::InvalidArgument { message, .. })
                        if message == "CUDA collective inputs do not match the current upload"));
                }

                // Validate every rank before allowing any transfer to replace the current generation.
                let mut invalid = inputs;
                invalid.reverse();
                assert!(matches!(session.upload([invalid[0], invalid[1]]), Err(Error::InvalidArgument { message, .. })
                    if message == format!("peer kernel expects {N} ranks but got 2")));
                invalid[N - 1] = &[];
                assert!(matches!(session.upload(invalid), Err(Error::InvalidArgument { message, .. })
                    if message == "invalid number of inputs; expected 1 but got 0"));
                submit_with_delayed_peer(&mut session, generation);
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }
                assert!(matches!(session.download(generation, N), Err(Error::InvalidArgument { message, .. })
                    if message == format!("CUDA collective rank {N} is outside 0..{N}")));

                assert_eq!(session.submit(generation).unwrap().cancel(), Ok(()));
                assert!(matches!(session.download(generation, N - 1), Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA collective outputs have not been published for these inputs"));
                assert_eq!(session.submit(generation).unwrap().r#await(), Ok(()));
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }
            }
            assert_eq!(session.shutdown(), Ok(()));
        }

        for per_shard in [false, true] {
            check([3, 2, 1, 0], per_shard);
            check([7, 6, 5, 4, 3, 2, 1, 0], per_shard);
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires eight NVSwitch-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_summed_input_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = 8))]
        fn reduce<T: ArrayElement, const N: usize>(
            #[input(data_type = T, rank = 2, block = [4, 64], index = [row, 0])] local: &Array,
            #[input(sum = local, ranks = N, block = [4, 64], index = [row, 0])] total: &Array,
            #[output(data_type = T, shape = [32, 64], block = [4, 64], index = [row, 0])] result: &mut Array,
        ) {
            result.store(total.load() - local.load());
        }

        fn check<T: ArrayElement, const N: usize>(devices: [i32; N], value: impl Fn(u32) -> T) {
            let input = ArrayType::new_static(T::data_type(), [32, 64]);
            let peer = reduce::definition::<T, N>(&input).unwrap();
            let kernel = Compiler::from_env()
                .compile_peer(&peer, Target::new(10, 0).unwrap(), &KernelSchedule::new())
                .unwrap();
            let kernel =
                CompiledPeerKernel::from_manifest(&peer, kernel.manifest(), kernel.artifact().bytes().to_vec())
                    .unwrap();
            // SAFETY: The test owns the NVSwitch group and uses a trusted kernel built for these devices.
            let mut session = unsafe { CudaPeerKernel::new(devices, kernel) }.unwrap();
            for seed in [0, 137] {
                let arrays: [[Array; 1]; N] = std::array::from_fn(|rank| {
                    let start = (rank as u32 * 4096 + seed) ^ 0x7fff_fc00;
                    let values = (0..2048).map(|index| value(start.wrapping_add(index))).collect();
                    [Array::matrix(32, 64, values).unwrap()]
                });
                let inputs = arrays.each_ref().map(|array| &array[..]);
                let expected = peer.interpret(inputs, 8).unwrap();
                let generation = session.upload(inputs).unwrap();
                session.submit(generation).unwrap().r#await().unwrap();
                for (rank, output) in expected.iter().enumerate() {
                    assert_eq!(session.download(generation, rank).unwrap(), *output);
                }
            }
            session.shutdown().unwrap();
        }

        check([0, 1], |value| value as i32);
        check([3, 2, 1, 0], |value| value);
        check([7, 6, 5, 4, 3, 2, 1, 0], |value| value as i32);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires eight NVSwitch-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_multicast_output_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = 8))]
        fn distribute<T: ArrayElement, const N: usize>(
            #[input(data_type = T, rank = 2, block = [4, 64], index = [row, 0])] local: &Array,
            #[output(multicast, ranks = N, data_type = T, shape = [32, 64], block = [4, 64], index = [row, 0])]
            shared: &mut Array,
            #[output(data_type = T, shape = [32, 64], block = [4, 64], index = [row, 0])] copy: &mut Array,
        ) {
            let values = local.load();
            shared.store(values + values);
            copy.store(values);
        }

        /// Keep an ordinary result beside the combined output to check both shapes and their order.
        fn check<T: ArrayElement, const N: usize>(devices: [i32; N], value: impl Fn(u32) -> T) {
            let input = ArrayType::new_static(T::data_type(), [32, 64]);
            let peer = distribute::definition::<T, N>(&input).unwrap();
            let compiled = Compiler::from_env()
                .compile_peer(&peer, Target::new(10, 0).unwrap(), &KernelSchedule::new())
                .unwrap();
            let restored =
                CompiledPeerKernel::from_manifest(&peer, compiled.manifest(), compiled.artifact().bytes().to_vec())
                    .unwrap();

            // SAFETY: The test owns the NVSwitch group and restores a trusted local compilation.
            let mut session = unsafe { CudaPeerKernel::new(devices, restored) }.unwrap();
            for seed in [1, 65_537] {
                let arrays: [[Array; 1]; N] = std::array::from_fn(|rank| {
                    let start = seed + rank as u32 * 2048;
                    let values = (start..start + 2048).map(&value).collect();
                    [Array::matrix(32, 64, values).unwrap()]
                });
                let inputs = arrays.each_ref().map(|array| &array[..]);
                let expected = peer.interpret(inputs, 8).unwrap();
                let generation = session.upload(inputs).unwrap();

                // A writer can finish while other writers have yet to start. Publication still covers all ranks.
                submit_with_delayed_peer(&mut session, generation);
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }

                assert_eq!(session.submit(generation).unwrap().cancel(), Ok(()));
                assert!(matches!(session.download(generation, N - 1), Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA collective outputs have not been published for these inputs"));
            }
            assert_eq!(session.shutdown(), Ok(()));
        }

        check([1, 0], |value| -(value as i32));
        check([5, 2, 7], |value| value);
        check([7, 6, 5, 4, 3, 2, 1, 0], |value| -(value as i32));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_staged_matrix_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = grouped(6, GROUP), column = 2))]
        fn product<const GROUP: usize, const UNROLL: usize>(
            #[input(data_type = BF16, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 2048, block = [16, 256], index = [row, 0])] remote: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[output(data_type = F32, shape = [96, 32], block = [16, 16], index = [row, column])] out: &mut Array,
        ) {
            let left = remote.tiles([16, 64]).pad(0.0);
            let right = weights.tiles([64, 16]).pad(0.0);
            let mut total = zeros::<f32>([16, 16]);
            #[unroll(UNROLL)]
            for step in 0..3 {
                total += left.load([0, step]).dot::<f32>(right.load([step, column]));
            }
            out.store(total);
        }

        // In even columns, the second dot rounds away 1/8 before the two large terms cancel. Passing the first dot into
        // the second as its initial accumulator can retain that 1/8. Odd columns retain it either way and identify the
        // source rank and row.
        let mut weights = vec![bf16::ZERO; 256 * 32];
        for column in 0..32 {
            if column % 2 == 0 {
                weights[column] = bf16::from_f32(268435456.0);
                weights[64 * 32 + column] = -weights[column];
            }
            weights[127 * 32 + column] = bf16::from_f32(0.125);
            // The short final group must include the third tile and skip the fourth.
            weights[191 * 32 + column] = bf16::from_f32(if column < 16 { 0.25 } else { 0.5 });
            weights[255 * 32 + column] = bf16::from_f32(16.0);
        }
        let weights = Array::matrix(256, 32, weights).unwrap();
        let inputs = [0.5f32, -0.25].map(|scale| {
            let data = (0..96 * 256).map(|i| bf16::from_f32(scale * (i / 256 + 1) as f32)).collect();
            [Array::matrix(96, 256, data).unwrap(), weights.clone()]
        });
        let left = ArrayType::new_static(DataType::BF16, [96, 256]);
        let right = ArrayType::new_static(DataType::BF16, [256, 32]);
        let ordinary = product::definition::<1, 1>(&left, &right).unwrap();
        let expected = ordinary.interpret([&inputs[0], &inputs[1]], 12).unwrap();
        let grouped = product::definition::<3, 2>(&left, &right).unwrap();
        let tuned = Options::default().with_occupancy(Some(2)).unwrap().with_pointer_loads([1]).with_tma_stores(false);
        let compiler = Compiler::from_env();
        for (staged, options) in [(ordinary, Options::default()), (grouped, tuned)] {
            let binding = PeerBinding::Input { parameter: 1, source: 0 };
            let direct = PeerKernel::new(staged.definition().clone(), vec![binding]).unwrap();
            for kernel in [direct, staged] {
                let compiled = compiler
                    .compile_peer_with_options(
                        &kernel,
                        Target::new(10, 0).unwrap(),
                        &options,
                        &KernelSchedule::default(),
                    )
                    .unwrap();
                // SAFETY: The test owns the NVLink pair and trusts the local compiler.
                let mut session = unsafe { CudaPeerKernel::new([0, 1], compiled) }.unwrap();
                let generation = session.upload([&inputs[0], &inputs[1]]).unwrap();
                session.submit(generation).unwrap().r#await().unwrap();
                for (rank, outputs) in expected.iter().enumerate() {
                    assert_eq!(&session.download(generation, rank).unwrap(), outputs);
                }
                session.shutdown().unwrap();
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_with_schedule_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = grouped(4, 2), column = 3))]
        fn multiply<const K: usize>(
            #[input(data_type = BF16, rank = 2)] local: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(gather = local, block = [128, K], index = [row, 0])] gathered: &Array,
            #[output(data_type = F32, shape = [512, 384], block = [128, 128], index = [row, column])]
            output: &mut Array,
        ) {
            let rows = gathered.tiles([128, 128]).pad(0.0);
            let columns = right.tiles([128, 128]).pad(0.0);
            let mut total = zeros::<f32>([128, 128]);
            for step in 0..K / 128 {
                total += rows.load([0, step]).dot::<f32>(columns.load([step, column]));
            }
            output.store(total);
        }

        fn check<const K: usize>(workers: Option<usize>) {
            let left = ArrayType::new_static(DataType::BF16, [256, K]);
            let right = ArrayType::new_static(DataType::BF16, [K, 384]);
            let peer = multiply::definition::<K>(&left, &right).unwrap();
            let compiler = Compiler::from_env();
            let target = Target::new(10, 0).unwrap();
            let mut pipeline = KernelSchedule::new();
            if let Some(count) = workers {
                pipeline = pipeline.with_persistent_workers(count.try_into().unwrap());
            }
            let reference = compiler.compile_peer(&peer, target, &KernelSchedule::new()).unwrap();
            let product = compiler
                .compile_peer_with_options(&peer, target, &Options::new().with_per_shard_launches(true), &pipeline)
                .unwrap();
            assert!(!reference.uses_per_shard_launches());
            assert!(product.uses_per_shard_launches());
            let blocks = workers.unwrap_or(6).min(6) as u32;
            assert_eq!(product.artifact().launch_dimensions().grid(), [blocks, 1, 1]);
            // SAFETY: The test owns both NVLink devices and trusts the local toolkit. The two sessions have separate
            // storage. Reverse the device order so that rank zero runs on device one.
            let mut ordinary = unsafe { CudaPeerKernel::new([1, 0], reference) }.unwrap();
            // SAFETY: The same devices and toolkit remain under test control.
            let mut session = unsafe { CudaPeerKernel::new([1, 0], product) }.unwrap();
            for seed in [1u32, 12345] {
                // Vary the signs, significands and exponents to expose any change in contraction order.
                let inputs = [0, 1].map(|rank| {
                    let mut state = seed + rank;
                    let mut next = || {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        let bits = ((state >> 16) as u16 & 0x807f) | ((105 + state % 44) as u16) << 7;
                        bf16::from_bits(bits)
                    };
                    [
                        Array::matrix(256, K, (0..256 * K).map(|_| next()).collect()).unwrap(),
                        Array::matrix(K, 384, (0..K * 384).map(|_| next()).collect()).unwrap(),
                    ]
                });
                let shards = inputs.each_ref().map(|rank| &rank[..]);
                let control = ordinary.upload(shards).unwrap();
                ordinary.submit(control).unwrap().r#await().unwrap();
                let generation = session.upload(shards).unwrap();
                for schedule in [None, Some(CudaCollectiveSchedule::Serial), Some(CudaCollectiveSchedule::Overlapped)] {
                    if let Some(schedule) = schedule {
                        assert_eq!(session.submit_with_schedule(generation, schedule).unwrap().r#await(), Ok(()));
                    } else {
                        submit_with_delayed_peer(&mut session, generation);
                    }
                    for rank in 0..2 {
                        let actual = session.download(generation, rank).unwrap();
                        let expected = ordinary.download(control, rank).unwrap();
                        assert_eq!(actual.len(), 2);
                        for (output, reference) in actual.iter().zip(&expected) {
                            assert_eq!(output.r#type(), reference.r#type());
                            assert!(output.storage_bytes() == reference.storage_bytes());
                        }
                    }
                    assert_eq!(session.submit(generation).unwrap().cancel(), Ok(()));
                    assert!(matches!(
                        session.download(generation, 0),
                        Err(Error::InvalidArgument { message, .. })
                            if message == "CUDA collective outputs have not been published for these inputs",
                    ));
                }
            }
            session.shutdown().unwrap();
            ordinary.shutdown().unwrap();
        }

        check::<128>(None);
        check::<640>(None);
        // Four workers split six tiles unevenly. Each output starts with a fresh accumulator.
        check::<128>(Some(1));
        check::<640>(Some(4));
    }

    #[test]
    fn test_rank_validate_mesh() {
        let ranks = [7, 1].map(|device| Rank { device, ..Rank::default() });
        let mesh = |ids: [usize; 2], process| {
            let axis = MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap();
            DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), ids.map(|id| Device::new(id, process)).into())
                .unwrap()
        };

        assert_eq!(Rank::validate_mesh(&ranks, &mesh([7, 1], 0)), Ok(()));
        for other in [mesh([1, 7], 0), mesh([7, 1], 1), mesh([7, usize::MAX], 0)] {
            assert!(matches!(
                Rank::validate_mesh(&ranks, &other),
                Err(Error::InvalidArgument { message, .. })
                    if message == "peer mesh must list the group's CUDA ordinals on process zero in rank order",
            ));
        }
    }

    #[test]
    fn test_rank_output_copies() {
        /// Writes one private output and one output on the peer.
        #[kernel(crate = "ryft_kernels")]
        fn exchange(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(data_type = I32, shape = [local.shape()[0]])] output: &mut Array,
            #[input(peer = local)] remote: &Array,
            #[output(peer, data_type = I32, shape = [local.shape()[0]])] sent: &mut Array,
        ) {
            let values = local.load();
            output.store(values + remote.load());
            sent.store(values);
        }

        // Each rank holds the private output and then the peer output, 0x1000 bytes apart.
        let vector = ArrayType::new_static(DataType::I32, [128]);
        let ranks = [(7, 0x1000), (1, 0x3000), (5, 0x5000)].map(|(device, base)| Rank {
            device,
            outputs: vec![(vector.clone(), base, 512), (vector.clone(), base + 0x1000, 512)],
            ..Rank::default()
        });
        let mesh = |count: usize| {
            let axis = MeshAxis::new("device", count, MeshAxisType::Manual).unwrap();
            let devices = ranks[..count].iter().map(|rank| Device::new(rank.device as usize, 0)).collect();
            DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices).unwrap()
        };
        let (pair_mesh, trio_mesh) = (mesh(2), mesh(3));

        // Rank one writes first. Rank zero acquires that write, runs, transfers and publishes back to rank one.
        let wait = Wait { semaphore: 0, count: 1 };
        let publish = Signal(&[PeerSignal::Single { rank: 1, semaphore: 0, count: 1 }]);
        let right = [Run, Signal(&[PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }]), wait];
        let left = |transfers: &[PeerStep<'static>]| [&[wait, Run][..], transfers, &[publish][..]].concat();
        let window = |offset| PeerWindow::new(3, offset);
        let private = Store { rank: 1, source: PeerWindow::new(1, 0), destination: PeerWindow::new(1, 4), elements: 4 };

        let pair = exchange::definition(&vector).unwrap();
        let restored: PeerKernel = serde_json::from_slice(&serde_json::to_vec(&pair).unwrap()).unwrap();
        let steps = left(&[
            Store { rank: 1, source: window(1), destination: window(10), elements: 4 },
            Load { rank: 1, source: window(10), destination: window(20), elements: 4 },
            MulticastStore { source: window(20), destination: window(30), elements: 4 },
        ]);

        // Each destination is written by the other rank, including both destinations of the multicast store. An
        // equivalent deserialized kernel resolves the same copies.
        for kernel in [&pair, &restored] {
            let protocol = kernel.verify_protocol(&pair_mesh, [&steps[..], &right[..]]).unwrap();
            assert_eq!(
                Rank::output_copies(&ranks[..2], &pair, &protocol),
                Ok(vec![
                    OutputCopy { writer: 0, source: 0x2004, destination: 0x4028, bytes: 16 },
                    OutputCopy { writer: 1, source: 0x4028, destination: 0x2050, bytes: 16 },
                    OutputCopy { writer: 1, source: 0x2050, destination: 0x2078, bytes: 16 },
                    OutputCopy { writer: 0, source: 0x2050, destination: 0x4078, bytes: 16 },
                ]),
            );
        }

        let body = pair.definition().clone();
        let inputs = PeerKernel::new(body.clone(), vec![PeerBinding::Input { parameter: 2, source: 0 }]).unwrap();
        let multicast = PeerKernel::new(body.clone(), vec![PeerBinding::MulticastOutput { parameter: 3 }]).unwrap();
        let shorter = exchange::definition(&ArrayType::new_static(DataType::I32, [64])).unwrap();
        let sum = LoadReduce { source: window(1), destination: window(10), elements: 4, reduction: PeerReduction::Sum };
        let overlap = Store { rank: 0, source: window(1), destination: window(2), elements: 4 };
        for (compiled, kernel, transfers, expected) in [
            (&pair, &inputs, vec![], "CUDA peer protocol requires the same peer bindings"),
            (&pair, &shorter, vec![], "CUDA peer protocol requires the same kernel definition"),
            (&pair, &pair, vec![sum], "CUDA peer protocols do not support load reductions"),
            (&multicast, &multicast, vec![private], "CUDA output copies require a pair of ranks and unicast buffers"),
            (&pair, &pair, vec![private], "CUDA output copy cannot read a private output on the peer"),
            (&pair, &pair, vec![overlap], "CUDA output copies require disjoint windows"),
        ] {
            let protocol = kernel.verify_protocol(&pair_mesh, [&left(&transfers)[..], &right[..]]).unwrap();
            assert!(matches!(
                Rank::output_copies(&ranks[..2], compiled, &protocol),
                Err(Error::InvalidArgument { message, .. }) if message == expected,
            ));
        }

        // A summed input is the binding that lets the same body run on three ranks.
        let trio = PeerKernel::new_with_ranks(body, vec![PeerBinding::SummedInput { parameter: 2, source: 0 }], 3);
        let trio = trio.unwrap();
        let protocol = trio.verify_protocol(&trio_mesh, [&left(&[private])[..], &right[..], &[Run][..]]).unwrap();
        assert!(matches!(
            Rank::output_copies(&ranks, &trio, &protocol),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA output copies require a pair of ranks and unicast buffers",
        ));
    }

    #[test]
    fn test_rank_bind_gather() {
        // Each owner's immutable shard starts at a different offset in its own gather. Only the other two slots may be
        // overwritten, regardless of physical device order or allocation address.
        let mut ranks = [(7, 0x3000, 0x3000), (1, 0x1000, 0x1010), (5, 0x2000, 0x2020)]
            .map(|(device, gather, source)| Rank { device, gather, addresses: vec![0, source], ..Rank::default() });
        Rank::bind_gather(&mut ranks, 0, 1, 16);
        assert_eq!(ranks[0].addresses, [0x3000, 0x3000]);
        assert_eq!(ranks[1].addresses, [0x1000, 0x1010]);
        assert_eq!(ranks[2].addresses, [0x2000, 0x2020]);
        assert_eq!(ranks[0].transfers, [(1, 0x3010, 0x1010, 16), (2, 0x3020, 0x2020, 16)]);
        assert_eq!(ranks[1].transfers, [(0, 0x1000, 0x3000, 16), (2, 0x1020, 0x2020, 16)]);
        assert_eq!(ranks[2].transfers, [(0, 0x2000, 0x3000, 16), (1, 0x2010, 0x1010, 16)]);
    }

    #[test]
    fn test_rank_transfer_rounds() {
        // Logical ranks, rather than device ordinals or positions in a partial submission, determine the sources.
        for count in 2..=8 {
            let mut ranks = (0..count)
                .map(|local| Rank {
                    device: (count - local - 1) as i32,
                    addresses: vec![0, (local + 1) as u64 * 16],
                    shards: Some(ShardLaunches { stream: ptr::null_mut(), local }),
                    ..Rank::default()
                })
                .collect::<Vec<_>>();
            Rank::bind_gather(&mut ranks, 0, 1, 16);

            for receivers in [&ranks[..], &ranks[..1], &ranks[1..]] {
                let mut transfers = Rank::transfer_rounds(receivers);
                for distance in 1..count {
                    for receiver in receivers {
                        let (rank, index, last) = transfers.next().unwrap();
                        let local = receiver.shards.as_ref().unwrap().local;
                        assert_eq!(rank.device, receiver.device);
                        assert_eq!(rank.transfers[index].0, (local + distance) % count);
                        assert_eq!(last, distance == count - 1);
                    }
                }
                assert!(transfers.next().is_none());
            }
        }
    }

    #[test]
    fn test_rank_bind_staging() {
        let [mut local, peer] = [0x1000, 0x2000].map(|base| Rank {
            addresses: vec![base],
            staged: [0x100, 0x200]
                .map(|offset| {
                    let copy = base + offset;
                    let flags = copy + 0x80;
                    StagedInput { copy, destination: copy, flags, signals: flags }
                })
                .into(),
            ..Rank::default()
        });
        local.bind_staging(&peer);
        assert_eq!(local.addresses, [0x1000, 0x1100, 0x2100, 0x1180, 0x2180, 0x1200, 0x2200, 0x1280, 0x2280]);
    }
}
