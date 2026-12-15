//! Execution of a cuTile program with immutable inputs on two local GPUs.
//!
//! Each rank owns its local inputs and the outputs it will receive. A peer parameter uses a virtual address on the
//! other rank. Only one kernel can write each output. Both uploads finish before either kernel launches, and neither
//! kernel consumes a result of the other, so either one can finish before the other starts.
//!
//! For a [staged input](ryft_kernels::PeerStaging) each device also owns a copy and one flag per chunk. The receiver
//! can read the copy only after acquiring all flags for its window. Until then it reads the original input directly.
//! The launcher clears both sets of flags before each pair of kernels, even on repeated submissions.

use std::ptr;

use ryft_core::{Array, ArrayAddressing};
use ryft_kernels::{KernelParameterAccess, PeerBinding};

use crate::collectives::storage::{Storage, validate_pair};
use crate::collectives::{Completion, CudaCollectiveGeneration, CudaCollectiveSubmission, State};
use crate::drivers::CudaDriver;
use crate::ffi::{CUctx_st, CUevent_st, CUstream_st, CollectiveApi, EVENT_DISABLE_TIMING, NOT_READY, VirtualMemoryApi};
use crate::kernels::cutile::{CompiledPeerKernel, PEER_PARAMETER_ALIGNMENT};
use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaKernelLauncher, CudaKernelParameterBinding,
    CudaStream, CudaVersion, Error,
};

/// A compiled peer kernel, two primary contexts and reusable storage for one input generation at a time.
///
/// Supply both devices' local inputs to [`Self::upload`] in declaration order. [`Self::submit`] launches the same
/// program on both ranks. Each program can read inputs in place and write exclusively to outputs on the
/// other device. No gather buffer, NCCL operation or device barrier is required.
///
/// Await the submission before reading either set of outputs. Cancellation drains both ranks and discards both results.
/// Use [`Self::shutdown`] to observe cleanup errors.
///
/// The following kernel exchanges vectors and subtracts the received values from the local input. Each rank
/// supplies one vector. The first result comes from the local computation and the second from the peer's store.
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
    pair: Option<Box<Pair>>,

    /// Tracks uploads and publication for both ranks together.
    state: State,
}

impl CudaPeerKernel {
    /// Retains two CUDA primary contexts and loads the kernel on both devices without issuing any work.
    ///
    /// # Errors
    ///
    /// Requires 64-bit Linux, CUDA 13, distinct ordinals matching the kernel target, bidirectional peer access and
    /// virtual memory management. Returns driver, allocation and module loading failures.
    ///
    /// # Safety
    ///
    /// The caller must supply a trusted cubin matching its declared ABI and a pair of NVLink-connected devices. CUDA's
    /// peer access query alone cannot identify the fabric. Keep both contexts free of stream capture and device resets
    /// throughout the session. These requirements let applications use their own compiled artifacts and external CUDA
    /// installations without transferring context ownership to Ryft.
    pub unsafe fn new(devices: [i32; 2], kernel: CompiledPeerKernel) -> Result<Self, Error> {
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::unavailable("cuTile peer kernels require 64-bit Linux"));
        }

        let driver = CudaDriver::load(CudaVersion::CUDA_13_0)?;
        validate_pair(&driver, devices, kernel.artifact().target_architecture())?;

        let mut pair = Box::new(Pair {
            cuda: driver.api().collective_api()?,
            memory: driver.api().virtual_memory_api()?,
            launcher: CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?,
            ranks: devices.map(|device| Rank { device, ..Rank::default() }),
            driver,
            kernel,
        });
        if let Err(error) = pair.initialize() {
            return match pair.release() {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        Ok(Self { pair: Some(pair), state: State::Empty })
    }

    /// Replaces both sets of local inputs. Do not pass arrays for peer parameters.
    ///
    /// # Errors
    ///
    /// Checks both signatures before touching either rank. A failed transfer invalidates the session.
    pub fn upload(&mut self, inputs: [&[Array]; 2]) -> Result<CudaCollectiveGeneration, Error> {
        self.state.validate_idle()?;
        let pair = self.pair.as_ref().unwrap();
        pair.kernel
            .definition()
            .validate_inputs(inputs)
            .map_err(|error| Error::invalid_argument(error.to_string()))?;

        self.state.upload(|| pair.upload(inputs))
    }

    /// Starts a launch on both devices. The same generation can be submitted repeatedly. For staged inputs,
    /// each launch depends on both devices finishing their flag resets. No kernel waits for its peer to launch.
    ///
    /// # Errors
    ///
    /// Rejects stale or foreign generations. After [`Error::Submission`] the session cannot be reused.
    pub fn submit(&mut self, generation: CudaCollectiveGeneration) -> Result<CudaCollectiveSubmission<'_>, Error> {
        let pair = self.pair.as_ref().unwrap();
        self.state.submit(generation, || {
            pair.submit()?;
            Ok(pair.as_ref())
        })
    }

    /// Downloads the given rank's outputs in declaration order.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranks and unpublished generations. Propagates transfer and array validation failures.
    pub fn download(&self, generation: CudaCollectiveGeneration, rank: usize) -> Result<Vec<Array>, Error> {
        self.state.validate_readback(generation, rank)?;
        self.pair.as_ref().unwrap().download(rank)
    }

    /// Unloads both modules and releases the mappings, streams and contexts.
    ///
    /// # Errors
    ///
    /// Reports cleanup failures. Unknown completion retains both ranks' resources until process exit.
    pub fn shutdown(mut self) -> Result<(), Error> {
        self.close()
    }

    /// Releases or retains both ranks together because a peer read can outlive the source rank's kernel.
    fn close(&mut self) -> Result<(), Error> {
        let Some(pair) = self.pair.take() else { return Ok(()) };
        if let Err(error) = self.state.validate_idle() {
            std::mem::forget(pair);
            return Err(error);
        }

        pair.release()
    }
}

impl Drop for CudaPeerKernel {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            error.record_cleanup_error();
        }
    }
}

/// Two ranks sharing a single program and its parameter bindings.
struct Pair {
    /// Keeps the driver library loaded and restores the caller's context after operations on either rank.
    driver: CudaDriver,

    /// Additional driver functions for primary contexts, streams and device storage.
    cuda: CollectiveApi,

    /// Clears mapped flags without a host transfer or a lookup on the submission path.
    memory: VirtualMemoryApi,

    /// Keeps a copy of the kernel module loaded in each context across submissions.
    launcher: CudaKernelLauncher,

    /// Device resources in the order used for uploads, peer bindings and downloads.
    ranks: [Rank; 2],

    /// Compiled program and parameter bindings shared by both launches.
    kernel: CompiledPeerKernel,
}

impl Pair {
    /// Loads both modules before mapping inputs. No work is enqueued until the complete pair is ready.
    fn initialize(&mut self) -> Result<(), Error> {
        let api = self.driver.api();
        self.driver.with_saved_context(|| {
            for rank in &mut self.ranks {
                // SAFETY: Only successful acquisitions transfer a handle to the pair. Both primary contexts
                // stay retained until all streams, events, modules and mappings have been released.
                unsafe {
                    let mut context = ptr::null_mut();
                    api.validate_status((self.cuda.retain())(&mut context, rank.device), "cuDevicePrimaryCtxRetain")?;
                    if context.is_null() {
                        return Err(Error::internal("cuDevicePrimaryCtxRetain returned a null context"));
                    }

                    rank.context = context;
                    rank.select(&self.driver)?;

                    const NON_BLOCKING: u32 = 1;
                    let mut stream = ptr::null_mut();
                    api.validate_status((self.cuda.stream_create())(&mut stream, NON_BLOCKING), "cuStreamCreate")?;
                    if stream.is_null() {
                        return Err(Error::internal("cuStreamCreate returned a null stream"));
                    }

                    rank.stream = stream;

                    let mut event = ptr::null_mut();
                    api.validate_status((api.event_create())(&mut event, EVENT_DISABLE_TIMING), "cuEventCreate")?;
                    if event.is_null() {
                        return Err(Error::internal("cuEventCreate returned a null event"));
                    }

                    rank.completed = event;

                    self.launcher.preload(self.kernel.artifact(), CudaStream::from_c_api(rank.stream.cast())?)?;
                }
            }

            let definition = self.kernel.definition();
            let parameters = definition.definition().operation().parameters();
            let mut shared = vec![false; parameters.len()];
            for &binding in definition.peers() {
                let position = match binding {
                    PeerBinding::Input { source, .. } | PeerBinding::StagedInput { source, .. } => source,
                    PeerBinding::Output { parameter } => parameter,
                };
                shared[position] = true;
            }

            let mut copies = [0; 2];
            for (index, copy) in copies.iter_mut().enumerate() {
                let peer = self.ranks[1 - index].device;
                let rank = &mut self.ranks[index];
                rank.select(&self.driver)?;
                let devices = [rank.device, peer];

                for (position, array) in self.kernel.compiled().parameter_types().iter().enumerate() {
                    let access = parameters[position].access();
                    if access == KernelParameterAccess::ReadOnly
                        && definition.peers().binary_search_by_key(&position, PeerBinding::parameter).is_ok()
                    {
                        rank.addresses.push(0);
                        continue;
                    }

                    let bytes = ArrayAddressing::new(array.clone())
                        .map_err(|error| Error::invalid_argument(error.to_string()))?
                        .storage_byte_len();

                    let address = if shared[position] {
                        rank.share(Storage::new(&self.driver, devices, bytes, access)?)
                    } else {
                        let mut address = 0;

                        // SAFETY: The compiler admitted a nonempty, densely stored array on this device.
                        api.validate_status(unsafe { (self.cuda.allocate())(&mut address, bytes) }, "cuMemAlloc")?;
                        if address == 0 {
                            return Err(Error::internal("cuMemAlloc returned a null address"));
                        }
                        rank.private.push(address);
                        address
                    };

                    rank.addresses.push(address);

                    if access == KernelParameterAccess::WriteOnly {
                        rank.outputs.push((address, bytes));
                    }
                }

                if let Some(staging) = definition.staging() {
                    *copy = rank.share(Storage::new(
                        &self.driver,
                        devices,
                        staging.data_bytes(),
                        KernelParameterAccess::WriteOnly,
                    )?);
                    rank.flags = rank.share(Storage::flags(&self.driver, devices, staging.flag_bytes())?);
                }
            }

            // Resolve the launch arguments only once both ranks own their storage. Readback keeps the
            // receiver's original output addresses even when a remote kernel has the sole right to write.
            let [first, second] = &mut self.ranks;
            for &binding in definition.peers() {
                match binding {
                    PeerBinding::Input { parameter, source } | PeerBinding::StagedInput { parameter, source, .. } => {
                        first.addresses[parameter] = second.addresses[source];
                        second.addresses[parameter] = first.addresses[source];
                    }
                    PeerBinding::Output { parameter } => {
                        std::mem::swap(&mut first.addresses[parameter], &mut second.addresses[parameter]);
                    }
                }
            }

            if definition.staging().is_some() {
                first.addresses.extend([copies[0], copies[1], first.flags, second.flags]);
                second.addresses.extend([copies[1], copies[0], second.flags, first.flags]);
            }

            // The compiler assumes aligned bases for every parameter, including the extra staging arguments.
            for &address in first.addresses.iter().chain(&second.addresses) {
                if !address.is_multiple_of(PEER_PARAMETER_ALIGNMENT) {
                    return Err(Error::internal("CUDA returned a misaligned peer kernel allocation"));
                }
            }

            Ok(())
        })
    }

    /// Finishes both sets of staged host copies before a nonblocking stream can read either set of inputs.
    fn upload(&self, inputs: [&[Array]; 2]) -> Result<(), Error> {
        let api = self.driver.api();
        self.driver.with_saved_context(|| {
            for (rank, arrays) in self.ranks.iter().zip(inputs) {
                rank.select(&self.driver)?;
                for (position, array) in self.kernel.definition().local_inputs().zip(arrays) {
                    let bytes = array.storage_bytes();

                    // SAFETY: Both signatures and storage lengths were checked before any transfer. Each destination
                    // belongs to this rank. The synchronous driver call consumes the host storage before returning.
                    api.validate_status(
                        unsafe { (self.cuda.upload())(rank.addresses[position], bytes.as_ptr().cast(), bytes.len()) },
                        "cuMemcpyHtoD",
                    )?;
                }

                // SAFETY: Host uploads use the current context's default stream.
                api.validate_status(
                    unsafe { (self.cuda.stream_synchronize())(ptr::null_mut()) },
                    "cuStreamSynchronize",
                )?;
            }
            Ok(())
        })
    }

    /// Binds the compiled kernel arguments on each device. If any reset, wait or launch fails, the caller retains
    /// both ranks because either stream may already have outstanding work.
    fn submit(&self) -> Result<(), Error> {
        self.driver.with_saved_context(|| {
            self.reset_flags()?;
            for rank in &self.ranks {
                self.launch(rank)?;
            }
            Ok(())
        })
    }

    /// Records both clears before either wait, so neither stream can wait for work that depends on the other wait.
    /// Each [wait](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html) captures the latest record
    /// at enqueue time. Both waits precede the first reuse of an event to record kernel completion.
    fn reset_flags(&self) -> Result<(), Error> {
        let Some(staging) = self.kernel.definition().staging() else { return Ok(()) };
        let api = self.driver.api();
        for rank in &self.ranks {
            rank.select(&self.driver)?;
            // SAFETY: Both previous kernels are idle. Each private stream clears only its own writable mapping.
            // Both ranks retain these addresses and events until all work on both streams completes.
            unsafe {
                api.validate_status(
                    (self.memory.fill())(rank.flags, 0, staging.flag_bytes(), rank.stream),
                    "cuMemsetD8Async",
                )?;
                api.validate_status((api.event_record())(rank.completed, rank.stream), "cuEventRecord")?;
            }
        }

        for (index, rank) in self.ranks.iter().enumerate() {
            rank.select(&self.driver)?;
            let peer = &self.ranks[1 - index];
            // SAFETY: The local stream orders its own clear. CUDA permits waiting on the other context's event.
            api.validate_status(
                unsafe { (self.cuda.stream_wait())(rank.stream, peer.completed, 0) },
                "cuStreamWaitEvent",
            )?;
        }
        Ok(())
    }

    /// Enqueues one kernel and records its completion after any local and remote reset dependencies.
    fn launch(&self, rank: &Rank) -> Result<(), Error> {
        rank.select(&self.driver)?;
        let api = self.driver.api();
        let mut arguments = Vec::with_capacity(self.kernel.compiled().arguments().len());
        for binding in self.kernel.compiled().arguments() {
            arguments.push(match *binding {
                CudaKernelParameterBinding::Array(index) => {
                    // SAFETY: Both ranks retain the checked addresses through both completion events.
                    unsafe { CudaDevicePointer::from_c_api(rank.addresses[index] as *mut _)? }.into()
                }
                CudaKernelParameterBinding::Scalar(value) => CudaKernelArgument::Scalar(value),
            });
        }

        // SAFETY: Both contexts and streams remain live. The trusted program and its canonical ABI come from
        // one compiled kernel. Inputs stay immutable and each output has one writer. Both resets precede the
        // launch and the staged copy has one writer per chunk with system release and acquire on its flag.
        unsafe {
            let stream = CudaStream::from_c_api(rank.stream.cast())?;
            self.launcher.launch(self.kernel.artifact(), &CudaKernelLaunch::new(stream, arguments))?;
            api.validate_status((api.event_record())(rank.completed, rank.stream), "cuEventRecord")
        }
    }

    /// Copies the selected rank's local outputs after the submission has published both results.
    fn download(&self, index: usize) -> Result<Vec<Array>, Error> {
        let rank = &self.ranks[index];
        self.driver.with_saved_context(|| {
            rank.select(&self.driver)?;

            let mut outputs = Vec::with_capacity(rank.outputs.len());
            let types = self.kernel.definition().definition().operation().parameter_output_types();
            for (array, &(address, bytes)) in types.zip(&rank.outputs) {
                let mut data = vec![0; bytes];

                // SAFETY: Each output has its own allocation of the exact size of the destination.
                self.driver.api().validate_status(
                    unsafe { (self.cuda.download())(data.as_mut_ptr().cast(), address, bytes) },
                    "cuMemcpyDtoH",
                )?;
                outputs.push(Array::new(array.clone(), data).map_err(|error| Error::internal(error.to_string()))?);
            }

            Ok(outputs)
        })
    }

    /// Unloads code while both contexts are retained. No launch is outstanding during cleanup.
    fn release(mut self) -> Result<(), Error> {
        // SAFETY: Initialization and shutdown both exclude graph capture. Let the launcher retry any failed
        // unload on drop while the contexts are still retained. Other resources can be released independently.
        let mut errors = Vec::new();
        if let Err(error) = unsafe { self.launcher.shutdown() } {
            errors.push(error);
        }

        drop(self.launcher);

        self.driver.with_saved_context(|| {
            for rank in &mut self.ranks {
                rank.release(&self.driver, &self.cuda, &mut errors);
            }

            // Keep both contexts alive until the last unmap. A rank that failed to initialize may have no context.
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

impl Completion for Pair {
    fn is_ready(&self) -> Result<bool, Error> {
        let api = self.driver.api();
        let mut ready = true;

        for rank in &self.ranks {
            // SAFETY: Events are queried only after both records succeeded and allow queries from any context.
            match unsafe { (api.event_query())(rank.completed) } {
                NOT_READY => ready = false,
                status => api.validate_status(status, "cuEventQuery")?,
            }
        }

        Ok(ready)
    }
}

/// Owns one device's resources as they are acquired. The address table includes both local allocations and borrowed
/// peer addresses. Only the local allocations in `private` and `shared` belong to this rank.
#[derive(Default)]
struct Rank {
    /// CUDA device ordinal used to retain and release the primary context.
    device: i32,

    /// Primary context retained until both ranks have finished releasing their peer mappings.
    context: *mut CUctx_st,

    /// Nonblocking stream used for every launch on this rank.
    stream: *mut CUstream_st,

    /// Event recorded after a flag reset and then after launch. Both launch records must complete before reuse.
    completed: *mut CUevent_st,

    /// Device addresses of local allocations used only by this rank's kernel.
    private: Vec<u64>,

    /// Local allocations mapped for peer access, including any staged copies and flags.
    shared: Vec<Storage>,

    /// Address of the flag array in shared storage or zero when the program uses direct reads only.
    flags: u64,

    /// Launch addresses in parameter order. Peer bindings replace the corresponding entries with remote addresses.
    addresses: Vec<u64>,

    /// Local output addresses and physical byte counts in readback order, including incoming peer writes.
    outputs: Vec<(u64, usize)>,
}

impl Rank {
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
        let mut record = |result: Result<(), Error>| {
            if let Err(error) = result {
                errors.push(error);
            }
        };

        for storage in &mut self.shared {
            record(storage.release(driver));
        }

        // SAFETY: These are the owned allocations and handles acquired before termination. No peer aliases are passed
        // to `cuMemFree`. Both ranks are idle or no submission was ever attempted.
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
        }
    }
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod tests {
    use std::time::{Duration, Instant};

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, bf16};
    use ryft_kernels::{KernelPending, KernelSchedule, PeerKernel};
    use ryft_macros::kernel;

    use crate::kernels::cutile::{Compiler, Options, Target};

    use super::*;

    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_gpu() {
        /// Subtracts a peer input that follows the output in the physical signature. Swapping the inputs must reverse
        /// the sign of every nonzero result.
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

            assert_eq!(pair.shutdown(), Ok(()));
        }
    }

    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_staged_gpu() {
        /// Each consumer needs two chunks. A stale flag could expose one or both rows from a cancelled launch.
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn copy(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 4, block = [2, 4], index = [row, 0])] remote: &Array,
            #[output(data_type = F32, shape = [4, 4], block = [2, 4], index = [row, 0])] result: &mut Array,
        ) {
            result.store(remote.load());
        }

        let definition = copy::definition(&ArrayType::new_static(DataType::F32, [4, 4])).unwrap();
        let compiled = Compiler::from_env()
            .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
            .unwrap();
        let restored =
            CompiledPeerKernel::from_manifest(&definition, compiled.manifest(), compiled.artifact().bytes().to_vec())
                .unwrap();
        let left = [Array::matrix(4, 4, (0..16).map(|value| value as f32).collect()).unwrap()];
        let right = [Array::matrix(4, 4, (16..32).map(|value| value as f32).collect()).unwrap()];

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
            let pair = session.pair.as_deref().unwrap();
            let submission = session.state.submit(replacement, || {
                pair.driver.with_saved_context(|| {
                    pair.reset_flags()?;
                    pair.launch(&pair.ranks[0])?;
                    let started = Instant::now();
                    while !pair.is_ready()? {
                        assert!(started.elapsed() < Duration::from_secs(30), "first rank waited for a peer launch");
                        std::thread::yield_now();
                    }
                    pair.launch(&pair.ranks[1])
                })?;
                Ok(pair)
            });
            assert_eq!(submission.unwrap().r#await(), Ok(()));
            assert_eq!(session.download(replacement, 0).unwrap(), left);
            assert_eq!(session.download(replacement, 1).unwrap(), right);
            assert_eq!(session.shutdown(), Ok(()));
        }
    }

    #[test]
    #[ignore = "requires two NVLink-connected B200 GPUs and the CUDA 13.5 toolchain"]
    fn test_cuda_peer_kernel_submit_staged_matrix_gpu() {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn product<const UNROLL: usize>(
            #[input(data_type = BF16, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 2048, block = [16, 256], index = [row, 0])] remote: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[output(data_type = F32, shape = [32, 16], block = [16, 16], index = [row, 0])] out: &mut Array,
        ) {
            let left = remote.tiles([16, 64]).pad(0.0);
            let right = weights.tiles([64, 16]).pad(0.0);
            let mut total = zeros::<f32>([16, 16]);
            #[unroll(UNROLL)]
            for step in 0..3 {
                total += left.load([0, step]).dot::<f32>(right.load([step, 0]));
            }
            out.store(total);
        }

        // In even columns, the second dot rounds away 1/8 before the two large terms cancel. Passing the
        // first dot into the second as its initial accumulator can retain that 1/8. Odd columns retain it
        // either way and identify the source rank and row.
        let mut weights = vec![bf16::ZERO; 256 * 16];
        for column in 0..16 {
            if column % 2 == 0 {
                weights[column] = bf16::from_f32(268435456.0);
                weights[64 * 16 + column] = -weights[column];
            }
            weights[127 * 16 + column] = bf16::from_f32(0.125);
            // The short final group must include the third tile and skip the fourth.
            weights[191 * 16 + column] = bf16::from_f32(0.25);
            weights[255 * 16 + column] = bf16::from_f32(16.0);
        }
        let weights = Array::matrix(256, 16, weights).unwrap();
        let inputs = [0.5f32, -0.25].map(|scale| {
            let data = (0..32 * 256).map(|i| bf16::from_f32(scale * (i / 256 + 1) as f32)).collect();
            [Array::matrix(32, 256, data).unwrap(), weights.clone()]
        });
        let left = ArrayType::new_static(DataType::BF16, [32, 256]);
        let right = ArrayType::new_static(DataType::BF16, [256, 16]);
        let ordinary = product::definition::<1>(&left, &right).unwrap();
        let expected = ordinary.interpret([&inputs[0], &inputs[1]], 2).unwrap();
        let grouped = product::definition::<2>(&left, &right).unwrap();
        let tuned = Options::default().with_occupancy(Some(2)).unwrap().with_tma_stores(false);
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
}
