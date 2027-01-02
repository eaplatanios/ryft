//! CUDA context validation, kernel configuration, completion tracking, and module lifetime operations.
//!
//! The driver validates a borrowed [`CudaStream`](crate::CudaStream) against the current context and loads a kernel for
//! a [launcher](crate::CudaKernelLauncher) or [graph](crate::CudaKernelGraph). The launcher records one completion
//! event per kernel and stream. A cache entry can retire once its host borrows end and all recorded events complete. A
//! stream that repeatedly snapshots ordered sections can reuse a private graph until its event retires. If recording
//! fails, explicit cleanup synchronizes the context before unloading. Explicitly captured graphs retain their own
//! modules and wait on their capture stream.

use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_void};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex, PoisonError};

use crate::artifacts::CudaInputSnapshots;
use crate::launches::CudaLaunchParameters;
use crate::{
    CudaArtifactFormat, CudaComputeCapability, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelResources,
    CudaTensorMapLayout, CudaVersion, Error, ffi,
};

/// Maximum local memory of a thread, which holds its stack and spilled registers. CUDA has no device attribute for this
/// limit, but [documents][limits] the same value for every compute capability.
///
/// [limits]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
const MAXIMUM_LOCAL_MEMORY_BYTES: i32 = 512 * 1024;

/// Failure classification when retiring an idle module and its stream resources in the owning context.
#[derive(Debug)]
pub(super) enum CudaUnloadError {
    /// A graph may still reference the module or `cuModuleUnload` failed. Leave reclamation to context teardown.
    Uncertain(Error),

    /// Completion event destruction failed, while `cuModuleUnload` succeeded and released the module.
    Unloaded(Error),
}

/// Failure classification when loading and configuring a kernel module, distinguishing failures where no module remains
/// from failures whose rollback `cuModuleUnload` left driver ownership uncertain.
#[derive(Debug)]
pub(super) enum CudaKernelLoadError {
    /// No module was loaded, or the rollback `cuModuleUnload` succeeded cleanly.
    NoModule(Error),

    /// Rollback `cuModuleUnload` failed after partial load, leaving driver ownership uncertain.
    Uncertain(Error),
}

/// Outcome of unloading a batch of modules that belong to one CUDA context partition.
#[derive(Debug)]
pub(super) struct CudaBatchUnloadOutcome {
    /// Whether context activation or synchronization failed before any module was passed to `cuModuleUnload`, leaving
    /// every module in the batch retained for a later retry.
    retained: bool,

    /// Number of retired modules whose release the driver did not confirm.
    uncertain_unloads: u64,

    /// Combined error across context activation, event queries, synchronization, module unloads, and restoration.
    error: Option<Error>,
}

impl CudaBatchUnloadOutcome {
    /// Creates a batch unload outcome.
    pub(super) fn new(retained: bool, uncertain_unloads: u64, error: Option<Error>) -> Self {
        Self { retained, uncertain_unloads, error }
    }

    /// Returns whether all modules in the batch remain owned for a cleanup retry.
    pub(super) fn retained(&self) -> bool {
        self.retained
    }

    /// Returns the number of retired modules whose release the driver did not confirm.
    pub(super) fn uncertain_unloads(&self) -> u64 {
        self.uncertain_unloads
    }

    /// Consumes the outcome and returns any combined failure.
    pub(super) fn into_error(self) -> Option<Error> {
        self.error
    }
}

/// Borrowed identity of a live external CUDA context and its device.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct CudaContext {
    /// CUDA context handle, kept alive by the launcher caller.
    handle: *mut ffi::CUctx_st,

    /// Process-unique identity independent of context handle reuse.
    id: u64,

    /// Device ordinal associated with this context.
    device: i32,
}

impl CudaContext {
    /// Combines an externally retained context handle with its driver-reported identity and device.
    pub(super) fn new(handle: *mut ffi::CUctx_st, id: u64, device: i32) -> Self {
        Self { handle, id, device }
    }

    /// Returns the process-unique context identity.
    pub(super) fn id(self) -> u64 {
        self.id
    }

    /// Returns the associated device ordinal.
    pub(super) fn device(self) -> i32 {
        self.device
    }

    /// Returns the borrowed context handle.
    pub(super) fn handle(self) -> *mut ffi::CUctx_st {
        self.handle
    }
}

/// Loaded CUDA module and kernel function owned by the launcher cache or a private graph.
///
/// A host submission keeps a reference through enqueue and recording of its completion event. After the final host
/// reference is released, eviction can query every event. Explicit cleanup skips context synchronization when every
/// module in a partition is already proven idle and otherwise synchronizes the owning context once per partition.
pub(super) struct CudaLoadedKernel {
    /// Context that owns the module and its completion events.
    context: CudaContext,

    /// Module handle released only by its owner.
    module: *mut ffi::CUmod_st,

    /// Kernel entry point within the module.
    function: *mut ffi::CUfunc_st,

    /// Canonical image byte count charged to the cache, excluding a trailing PTX terminator.
    artifact_bytes: usize,

    /// Function requirements reported by the driver, along with the launch that loading configured the function for.
    resources: CudaKernelResources,

    /// Completion events for streams with module launches or graph uploads.
    state: Mutex<CudaLoadedKernelState>,
}

impl CudaLoadedKernel {
    /// Transfers ownership of a fully configured module to its caller.
    pub(super) fn new(
        context: CudaContext,
        module: *mut ffi::CUmod_st,
        function: *mut ffi::CUfunc_st,
        artifact_bytes: usize,
        resources: CudaKernelResources,
    ) -> Self {
        Self { context, module, function, artifact_bytes, resources, state: Mutex::default() }
    }

    /// Returns the context that owns the module.
    pub(super) fn context(&self) -> CudaContext {
        self.context
    }

    /// Returns the number of artifact bytes charged to the cache.
    pub(super) fn artifact_bytes(&self) -> usize {
        self.artifact_bytes
    }

    /// Returns the resources of a launch of `artifact`, which must share this kernel's content address. Launches with
    /// different blocks or cluster declarations share one function, so check each of them against its requirements.
    pub(super) fn resources(&self, artifact: &CudaKernelArtifact) -> Result<CudaKernelResources, Error> {
        self.resources.for_artifact(artifact)
    }
}

// SAFETY: CUDA module and function handles may be used from multiple host threads, and every operation is routed
// through the thread-safe Driver API while retaining the owning context identity.
unsafe impl Send for CudaLoadedKernel {}

// SAFETY: Shared access to `CudaLoadedKernel` synchronizes mutable event state behind `Mutex<CudaLoadedKernelState>`
// and issues only thread-safe CUDA Driver API calls.
unsafe impl Sync for CudaLoadedKernel {}

/// CUDA operations used by the cache, separated for deterministic policy testing.
///
/// Handles and argument pointers are validated by unsafe public constructors and launch contracts. A caller must keep
/// every referenced context and stream alive, keep argument storage valid through preparation or submission, and make
/// the stream's owning context current for loading, preparation and launch. Context-wide synchronization and module
/// unloading require that no stream in the affected context is being captured. Implementations must preserve the
/// caller's current context on success.
pub(super) trait CudaDriverApi: Send + Sync {
    /// Returns the identity of the CUDA context currently bound to the calling host thread.
    fn current_context(&self) -> Result<CudaContext, Error>;

    /// Returns the current context identity after validating stream ownership and rejecting stream capture.
    ///
    /// # Safety
    ///
    /// The externally owned stream and its context must remain live throughout the call.
    unsafe fn context_for_stream(&self, stream: *mut ffi::CUstream_st) -> Result<CudaContext, Error>;

    /// Queries the compute capability used for artifact compatibility.
    fn device_compute_capability(&self, device: i32) -> Result<CudaComputeCapability, Error>;

    /// Encodes a tensor map for the array at `address` in the current context without accessing the array.
    fn encode_tensor_map(
        &self,
        address: u64,
        layout: &CudaTensorMapLayout,
    ) -> Result<ffi::CudaTensorMapDescriptor, Error>;

    /// Loads an image and configures its function in the supplied current context.
    ///
    /// # Safety
    ///
    /// The caller must supply a trusted, complete CUDA image because the driver reads it without a length argument.
    /// Keep `context` live and current and exclude stream capture in it throughout loading and any rollback.
    unsafe fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError>;

    /// Uploads the private section graph if the frame supports one, without executing its copies or kernels.
    ///
    /// # Safety
    ///
    /// The kernel, stream and arguments must satisfy the same ABI, context and lifetime requirements as
    /// [`Self::launch`]. The caller retains the module through completion recording.
    unsafe fn prepare(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: &mut CudaLaunchParameters<'_>,
    ) -> Result<(), Error>;

    /// Enqueues a configured kernel and records completion on the same stream.
    ///
    /// # Safety
    ///
    /// The kernel signature must match the arguments behind `parameters`, and the stream and its context must remain
    /// live. The caller must retain argument storage through submission and device buffers through GPU completion.
    unsafe fn launch(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: &mut CudaLaunchParameters<'_>,
    ) -> Result<(), Error>;

    /// Returns whether every stream has completed this module's submissions in its current context. A subsequent host
    /// submission invalidates a previous idle result. This query does not request device synchronization.
    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error>;

    /// Unloads an idle module whose owning context is currently bound on the calling thread.
    ///
    /// # Safety
    ///
    /// The module and its current context must remain live. The caller must have exclusive use of the module, every GPU
    /// submission of the module must have completed, and no stream in the context may be capturing a CUDA graph.
    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel) -> Result<(), CudaUnloadError>;

    /// Activates `context` once, synchronizes `context` at most once when any module in `kernels` is not yet proven
    /// idle, unloads every module in `kernels`, and restores the previous context once.
    ///
    /// # Safety
    ///
    /// Every module in `kernels` must belong to `context`, which must remain live. The caller must have exclusive use
    /// of those modules and exclude stream capture across `context` when `kernels` is non-empty. Submissions using
    /// unrelated modules may extend the synchronization wait but cannot reuse these private handles.
    unsafe fn unload_kernels(&self, context: CudaContext, kernels: &[&CudaLoadedKernel]) -> CudaBatchUnloadOutcome;
}

/// A driver failure whose diagnostics must wait until stream capture has ended.
pub(super) struct SubmissionError {
    /// CUDA entry point that returned the error.
    operation: &'static str,

    /// Non-zero driver result.
    status: i32,

    /// Whether any section of this launch might have written to the output.
    submitted: bool,
}

impl SubmissionError {
    /// Resolves the raw failure after submission or capture.
    pub(super) fn into_error(self, api: &ffi::Api) -> Error {
        api.validate_status(self.status, self.operation).unwrap_err()
    }
}

/// Typed adapter for a retained CUDA Driver API table.
pub(super) struct CudaDriver {
    /// Function table whose library remains loaded for every driver operation.
    api: ffi::Api,
}

impl CudaDriver {
    /// Loads the driver at the minimum CUDA version requested by the integration.
    pub(super) fn load(cuda_version: CudaVersion) -> Result<Self, Error> {
        Self::load_with(cuda_version, |error| error)
    }

    /// Allows device discovery to distinguish a missing library from failures after the driver has loaded.
    pub(super) fn load_with<E: From<Error>>(
        cuda_version: CudaVersion,
        library_error: impl FnOnce(Error) -> E,
    ) -> Result<Self, E> {
        Ok(Self { api: ffi::Api::load(cuda_version, library_error)? })
    }

    /// Borrows the driver table that retains the graph entry points.
    pub(super) fn api(&self) -> &ffi::Api {
        &self.api
    }

    /// Reads the process-unique identity of a stream, independent of handle reuse.
    ///
    /// # Safety
    ///
    /// `stream` must be live in the current context.
    pub(super) unsafe fn stream_id(&self, stream: *mut ffi::CUstream_st) -> Result<u64, Error> {
        let mut stream_id = 0;

        // SAFETY: The caller guarantees the stream lifetime and `&mut stream_id` is a valid output slot.
        self.api
            .validate_status(unsafe { (self.api.stream_get_id())(stream, &mut stream_id) }, "cuStreamGetId")?;
        Ok(stream_id)
    }

    /// Returns the allocation identity for ordinary device memory owned by this context. CUDA can report zeroed
    /// attributes for an unrecognized address. Such bindings cannot use graph updates.
    pub(super) fn allocation_id(
        &self,
        graph: &ffi::GraphApi,
        owner: CudaContext,
        address: u64,
    ) -> Result<Option<u64>, Error> {
        let mut context: *mut ffi::CUctx_st = ptr::null_mut();
        let mut memory_type = 0u32;
        let mut managed = 0u32;
        let mut device = -1i32;
        let mut id = 0u64;

        let mut attributes = [
            ffi::POINTER_ATTRIBUTE_CONTEXT,
            ffi::POINTER_ATTRIBUTE_MEMORY_TYPE,
            ffi::POINTER_ATTRIBUTE_DEVICE_ORDINAL,
            ffi::POINTER_ATTRIBUTE_BUFFER_ID,
            ffi::POINTER_ATTRIBUTE_IS_MANAGED,
        ];

        let mut outputs = [
            ptr::from_mut(&mut context).cast::<c_void>(),
            ptr::from_mut(&mut memory_type).cast(),
            ptr::from_mut(&mut device).cast(),
            ptr::from_mut(&mut id).cast(),
            ptr::from_mut(&mut managed).cast(),
        ];

        // SAFETY: The caller retains the address and context. Each attribute has an output slot with the matching CUDA
        // type and both arrays outlive the driver call.
        let result = unsafe {
            (graph.pointer_get_attributes())(
                attributes.len() as u32,
                attributes.as_mut_ptr(),
                outputs.as_mut_ptr(),
                address,
            )
        };

        self.api.validate_status(result, "cuPointerGetAttributes")?;

        if context != owner.handle()
            || device != owner.device()
            || memory_type != ffi::MEMORY_TYPE_DEVICE
            || managed != 0
        {
            return Ok(None);
        }

        Ok(Some(id))
    }

    /// Reserves temporary device storage in stream order.
    ///
    /// # Safety
    ///
    /// Use a live, non-capturing stream in the current context. Release the allocation after its last use.
    pub(super) unsafe fn allocate_scratch(&self, stream: *mut ffi::CUstream_st, bytes: usize) -> Result<u64, Error> {
        let mut pointer = 0;

        // SAFETY: The caller retains the stream and the output slot is a CUDA device pointer.
        let status = unsafe { (self.api.memory_allocate_async())(&mut pointer, bytes, stream) };

        self.api.validate_status(status, "cuMemAllocAsync")?;

        if pointer == 0 {
            return Err(Error::internal("CUDA driver returned a null allocation for input snapshots"));
        }

        Ok(pointer)
    }

    /// Releases a private allocation after the commands that use it.
    ///
    /// # Safety
    ///
    /// The live stream must order every use of this allocation before the release. Never retry a failed release.
    pub(super) unsafe fn free_scratch(&self, stream: *mut ffi::CUstream_st, pointer: u64) -> Result<(), Error> {
        // SAFETY: The caller transfers the sole live allocation to CUDA for stream-ordered release.
        let status = unsafe { (self.api.memory_free_async())(pointer, stream) };
        self.api.validate_status(status, "cuMemFreeAsync")
    }

    /// Checks the function configuration and borrows the stream's completion event before enqueue.
    ///
    /// # Safety
    ///
    /// The stream must be live in the current context, which must own the kernel.
    unsafe fn completion_event(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
    ) -> Result<Arc<Mutex<CudaCompletionEvent>>, Error> {
        let requested = dimensions.dynamic_shared_memory_bytes();
        let configured = kernel.resources.launch_dimensions().dynamic_shared_memory_bytes();
        if requested > configured {
            return Err(Error::invalid_argument(format!(
                "CUDA kernel requests {requested} bytes of dynamic shared memory, exceeding its configured limit of \
                 {configured} bytes",
            )));
        }

        // SAFETY: The caller guarantees `stream` is live in the current context.
        let stream_id = unsafe { self.stream_id(stream)? };
        kernel.state.lock().unwrap_or_else(PoisonError::into_inner).event(&self.api, stream_id)
    }

    /// Builds or updates a private graph. Unsupported frames return `None` with the parameters still available for
    /// ordinary submission. Only an actual launch may take that fallback.
    ///
    /// # Safety
    ///
    /// Hold the lock on the kernel's stream event and supply a validated frame requiring scratch.
    unsafe fn bind_section_graph(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        parameters: &mut CudaLaunchParameters<'_>,
        event: &mut CudaCompletionEvent,
    ) -> Result<Option<(&ffi::GraphApi, NonNull<ffi::CUgraphExec_st>)>, Error> {
        // Only small shifts need a copy per section. The module cache key excludes the grid, so the same kernel can
        // need more scratch than its existing graph provides. Leave that graph in place for reuse.
        let bytes = parameters.scratch_bytes();
        if let Some((source, destination)) = parameters.section_addresses()
            && event.graph.as_ref().is_none_or(|graph| bytes <= graph.scratch_bytes)
            && let Some(functions @ (graph, nodes)) = self.api.section_graph_api()?
            && self.allocation_id(graph, kernel.context, source)?.is_some()
            && self.allocation_id(graph, kernel.context, destination)?.is_some()
        {
            if event.graph.is_none() {
                event.graph = Some(Box::new(CudaSectionGraph::new(&self.api, nodes, bytes)?));
            }

            let sections = event.graph.as_mut().unwrap();

            // SAFETY: The stream lock excludes other updates. Both allocations belong to the current context and each
            // section fits the graph's allocation.
            let result = unsafe { sections.bind(&self.api, functions, kernel, dimensions, parameters) };

            // Discard an incomplete construction before falling back or reporting an error. A failed update leaves the
            // executable intact. The next call will replace every binding before launch.
            if sections.executable.is_none() {
                let graph = event.graph.take().unwrap();
                let mut state = kernel.state.lock().unwrap_or_else(PoisonError::into_inner);
                if let Err(cleanup) = state.destroy_graph(&self.api, *graph) {
                    return Err(match result {
                        Err(error) => Error::Multiple { errors: vec![error, cleanup] },
                        Ok(_) => cleanup,
                    });
                }
            }

            return Ok(result?.map(|executable| (graph, executable)));
        }

        Ok(None)
    }

    /// Records completion after a launch or upload, even if the driver reported an error.
    ///
    /// # Safety
    ///
    /// Hold the lock on the kernel's event for this live stream in the current context.
    unsafe fn record_completion(
        &self,
        stream: *mut ffi::CUstream_st,
        event: &mut CudaCompletionEvent,
        result: Result<(), Error>,
    ) -> Result<(), Error> {
        // CUDA can report an earlier asynchronous error. Record the stream even on failure so the event covers any work
        // this call may have enqueued as well as previous submissions.
        // SAFETY: The event belongs to the stream's current context and cannot be reclaimed while borrowed.
        let status = unsafe { (self.api.event_record())(event.handle, stream) };
        if let Err(error) = self.api.validate_status(status, "cuEventRecord") {
            // A completed earlier record cannot prove this submission finished. Keep this stream's resources until
            // context synchronization without blocking retirement of other streams.
            event.completion_unknown = true;
            return Err(match result {
                Ok(()) => error,
                Err(cause) => Error::Multiple { errors: vec![cause, error] },
            });
        }
        result
    }

    /// Enqueues one logical launch and returns its physical node count. Defer diagnostics and completion tracking so
    /// the same sequence can run inside stream capture.
    ///
    /// # Safety
    ///
    /// The kernel and stream must belong to the current context. The caller must validate launch resources, uphold the
    /// parameter ABI and provide private storage of at least [`CudaLaunchParameters::scratch_bytes`] bytes. Keep the
    /// module and device allocations alive through GPU completion or graph destruction.
    pub(super) unsafe fn submit(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: &mut CudaLaunchParameters<'_>,
        scratch: u64,
    ) -> Result<usize, SubmissionError> {
        let sections = parameters.section_count();
        let [x, y, z] = dimensions.grid();
        let mut nodes = sections as usize;

        for section in 0..sections {
            for (destination, source, bytes) in parameters.bind(scratch, section as usize) {
                // SAFETY: The frame supplies dense input spans. Stream order protects each reuse of scratch.
                let status = unsafe { (self.api.memory_copy_async())(destination, source, bytes, stream) };
                if status != ffi::SUCCESS {
                    return Err(SubmissionError { operation: "cuMemcpyDtoDAsync", status, submitted: section != 0 });
                }
                nodes += 1;
            }

            // SAFETY: Only full, contiguous sections of the original grid can restart at block zero. All parameter
            // storage stays live until CUDA has copied the arguments for this section.
            let status = unsafe {
                (self.api.launch_kernel())(
                    kernel.function,
                    x / sections,
                    y,
                    z,
                    dimensions.block()[0],
                    dimensions.block()[1],
                    dimensions.block()[2],
                    dimensions.dynamic_shared_memory_bytes(),
                    stream,
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };

            if status != ffi::SUCCESS {
                return Err(SubmissionError { operation: "cuLaunchKernel", status, submitted: true });
            }
        }

        Ok(nodes)
    }

    /// Queries the process-unique identity and device ordinal of a validated current context handle.
    fn current_context_identity(&self, current_context: *mut ffi::CUctx_st) -> Result<CudaContext, Error> {
        let mut id = 0;

        // SAFETY: `current_context` is the non-null context currently bound to the calling thread, and `&mut id` is a
        // valid output pointer.
        self.api
            .validate_status(unsafe { (self.api.context_get_id())(current_context, &mut id) }, "cuCtxGetId")?;

        let mut device = -1;

        // SAFETY: A non-null CUDA context is bound to the calling thread, and `&mut device` is a valid output pointer.
        self.api
            .validate_status(unsafe { (self.api.context_get_device())(&mut device) }, "cuCtxGetDevice")?;

        if device < 0 {
            return Err(Error::internal("CUDA driver returned a negative current device ordinal"));
        }

        Ok(CudaContext::new(current_context, id, device))
    }

    /// Restores the calling thread's context even if a library changes it internally.
    #[cfg(feature = "collectives")]
    pub(super) fn with_saved_context<T>(&self, operation: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        let mut previous = std::ptr::null_mut();

        // SAFETY: The output slot is live and the operation keeps the calling context alive.
        self.api
            .validate_status(unsafe { (self.api.context_get_current())(&mut previous) }, "cuCtxGetCurrent")?;

        let guard = CudaCurrentContextGuard { driver: self, previous, restore: true };
        let result = operation();

        match (result, guard.finish()) {
            (result, Ok(())) => result,
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(restore)) => Err(Error::Multiple { errors: vec![error, restore] }),
        }
    }

    /// Selects a context while retaining the previous context for restoration.
    fn make_context_current(&self, context: *mut ffi::CUctx_st) -> Result<CudaCurrentContextGuard<'_>, Error> {
        let mut previous = std::ptr::null_mut();

        // SAFETY: `&mut previous` is a valid output pointer for `cuCtxGetCurrent`.
        self.api
            .validate_status(unsafe { (self.api.context_get_current())(&mut previous) }, "cuCtxGetCurrent")?;

        let restore = previous != context;
        if restore {
            // SAFETY: The caller keeps `context` alive throughout the returned guard's scope.
            self.api.validate_status(unsafe { (self.api.context_set_current())(context) }, "cuCtxSetCurrent")?;
        }

        Ok(CudaCurrentContextGuard { driver: self, previous, restore })
    }
}

impl CudaDriverApi for CudaDriver {
    fn current_context(&self) -> Result<CudaContext, Error> {
        let mut current_context = std::ptr::null_mut();

        // SAFETY: `&mut current_context` is a valid output pointer for `cuCtxGetCurrent`.
        self.api
            .validate_status(unsafe { (self.api.context_get_current())(&mut current_context) }, "cuCtxGetCurrent")?;

        if current_context.is_null() {
            return Err(Error::invalid_argument("the current CUDA context is a null pointer"));
        }

        self.current_context_identity(current_context)
    }

    unsafe fn context_for_stream(&self, stream: *mut ffi::CUstream_st) -> Result<CudaContext, Error> {
        let mut current_context = std::ptr::null_mut();

        // SAFETY: `&mut current_context` is a valid output pointer for `cuCtxGetCurrent`.
        self.api
            .validate_status(unsafe { (self.api.context_get_current())(&mut current_context) }, "cuCtxGetCurrent")?;

        if current_context.is_null() {
            return Err(Error::invalid_argument("the current CUDA context is a null pointer"));
        }

        let mut stream_context = std::ptr::null_mut();

        // SAFETY: The caller guarantees `stream` is a live non-default CUDA stream, and `&mut stream_context` is valid.
        self.api.validate_status(
            unsafe { (self.api.stream_get_context())(stream, &mut stream_context) },
            "cuStreamGetCtx",
        )?;

        if stream_context.is_null() {
            return Err(Error::internal("CUDA driver returned a null context for the CUDA stream"));
        }

        if current_context != stream_context {
            return Err(Error::invalid_argument("the CUDA stream does not belong to the current CUDA context"));
        }

        let mut capture_status = ffi::STREAM_CAPTURE_STATUS_NONE;

        // SAFETY: `stream` is live and belongs to `current_context`, and `&mut capture_status` is a valid output slot.
        self.api.validate_status(
            unsafe { (self.api.stream_is_capturing())(stream, &mut capture_status) },
            "cuStreamIsCapturing",
        )?;

        if capture_status != ffi::STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::unavailable("CUDA kernel launches on capturing streams are unsupported"));
        }

        self.current_context_identity(current_context)
    }

    fn device_compute_capability(&self, device: i32) -> Result<CudaComputeCapability, Error> {
        let attribute = |name: i32| -> Result<u32, Error> {
            let mut value = 0;

            // SAFETY: `&mut value` is a valid output pointer and the driver validates `device` and `name`.
            self.api.validate_status(
                unsafe { (self.api.device_get_attribute())(&mut value, name, device) },
                "cuDeviceGetAttribute",
            )?;

            u32::try_from(value).map_err(|_| {
                Error::internal(format!("CUDA driver returned negative compute capability component {value}"))
            })
        };

        let major = attribute(ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attribute(ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        CudaComputeCapability::new(major, minor)
            .map_err(|_| Error::internal(format!("CUDA driver returned invalid compute capability `{major}.{minor}`")))
    }

    fn encode_tensor_map(
        &self,
        address: u64,
        layout: &CudaTensorMapLayout,
    ) -> Result<ffi::CudaTensorMapDescriptor, Error> {
        layout.encode(&self.api, address)
    }

    unsafe fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError> {
        // Artifact construction rules out interior NUL bytes in PTX. Only unterminated PTX needs a copy.
        let bytes = artifact.bytes();

        let terminated_ptx;
        let image = if artifact.format() == CudaArtifactFormat::Ptx && !bytes.ends_with(&[0]) {
            terminated_ptx = [bytes, &[0]].concat();
            terminated_ptx.as_slice()
        } else {
            bytes
        };

        let mut module = std::ptr::null_mut();

        // SAFETY: The caller guarantees a complete image and a current context. The artifact or local copy keeps the
        // binary image or NUL-terminated PTX alive throughout the call. Both option arrays may be null because the
        // option count is zero.
        let status = unsafe {
            self.api.module_load_data_ex()(
                &mut module,
                image.as_ptr().cast(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };

        self.api.validate_status(status, "cuModuleLoadDataEx").map_err(CudaKernelLoadError::NoModule)?;

        if module.is_null() {
            return Err(CudaKernelLoadError::NoModule(Error::internal(
                "CUDA driver returned a null module after loading an artifact",
            )));
        }

        let symbol = CString::new(artifact.symbol()).unwrap();
        let mut function = std::ptr::null_mut();

        // SAFETY: `module` was just loaded in the current context and `symbol` is a valid NUL-terminated C string.
        let function_result = self
            .api
            .validate_status(
                unsafe { (self.api.module_get_function())(&mut function, module, symbol.as_ptr()) },
                "cuModuleGetFunction",
            )
            .and_then(|()| {
                if function.is_null() {
                    Err(Error::internal("CUDA driver returned a null function after resolving a kernel symbol"))
                } else {
                    Ok(())
                }
            });

        let function_result = function_result.and_then(|()| {
            let attribute = |name: i32| -> Result<i32, Error> {
                let mut value = 0;

                // SAFETY: `function` is a non-null function handle from `module` and `&mut value` is a valid output
                // pointer.
                self.api.validate_status(
                    unsafe { self.api.function_get_attribute()(&mut value, name, function) },
                    "cuFuncGetAttribute",
                )?;

                Ok(value)
            };

            // The driver loads such a kernel, but every launch fails with `CUDA_ERROR_INVALID_VALUE`.
            let local_memory_bytes = attribute(ffi::FUNCTION_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            if local_memory_bytes > MAXIMUM_LOCAL_MEMORY_BYTES {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` requires {} bytes of local memory per thread, exceeding the {}-byte limit of \
                     CUDA. For a cuTile kernel, use smaller tiles, `Options::with_pointer_loads` or \
                     `Options::with_worker_warps(Some(8))`",
                    artifact.symbol(),
                    local_memory_bytes,
                    MAXIMUM_LOCAL_MEMORY_BYTES,
                )));
            }

            let static_shared_memory_bytes = attribute(ffi::FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES)?;
            let mut default_shared_memory_limit = 0;

            // SAFETY: `&mut default_shared_memory_limit` is a valid output pointer for `context.device`.
            self.api.validate_status(
                unsafe {
                    (self.api.device_get_attribute())(
                        &mut default_shared_memory_limit,
                        ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                        context.device,
                    )
                },
                "cuDeviceGetAttribute",
            )?;

            let mut opt_in_shared_memory_limit = 0;

            // SAFETY: `&mut opt_in_shared_memory_limit` is a valid output pointer for `context.device`.
            self.api.validate_status(
                unsafe {
                    self.api.device_get_attribute()(
                        &mut opt_in_shared_memory_limit,
                        ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                        context.device,
                    )
                },
                "cuDeviceGetAttribute",
            )?;

            if static_shared_memory_bytes < 0
                || default_shared_memory_limit < 0
                || opt_in_shared_memory_limit < default_shared_memory_limit
            {
                return Err(Error::internal("CUDA driver returned inconsistent kernel shared memory limits"));
            }

            if static_shared_memory_bytes > opt_in_shared_memory_limit {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` requires {} bytes of static shared memory, \
                     exceeding the {}-byte limit on CUDA device {}",
                    artifact.symbol(),
                    static_shared_memory_bytes,
                    opt_in_shared_memory_limit,
                    context.device,
                )));
            }

            let requested = artifact.launch_dimensions().dynamic_shared_memory_bytes();
            let maximum_dynamic_shared_memory_bytes = (opt_in_shared_memory_limit - static_shared_memory_bytes) as u32;
            if requested > maximum_dynamic_shared_memory_bytes {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` requests {} bytes of dynamic shared memory, \
                     exceeding the {}-byte limit on CUDA device {}",
                    artifact.symbol(),
                    requested,
                    maximum_dynamic_shared_memory_bytes,
                    context.device,
                )));
            }

            // Opt into larger per-block shared memory only when the combined static and dynamic allocation exceeds the
            // device's default per-block limit. Leaving ordinary functions unconfigured preserves default SM L1 and
            // shared memory partitioning and avoids breaking cluster-configured cubins.
            if requested > 0
                && i64::from(static_shared_memory_bytes) + i64::from(requested) > i64::from(default_shared_memory_limit)
            {
                // SAFETY: `function` is valid in the current context and `requested` was validated within the device's
                // opt-in dynamic shared memory ceiling, which fits in `i32`.
                self.api.validate_status(
                    unsafe {
                        self.api.function_set_attribute()(
                            function,
                            ffi::FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            requested as i32,
                        )
                    },
                    "cuFuncSetAttribute",
                )?;
            }

            let unsigned = |value: i32| {
                u32::try_from(value)
                    .map_err(|_| Error::internal(format!("CUDA driver returned negative function attribute {value}")))
            };

            // CUDA reports zero for every dimension when the function requires no cluster.
            let cluster = [
                unsigned(attribute(ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH)?)?,
                unsigned(attribute(ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT)?)?,
                unsigned(attribute(ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH)?)?,
            ];
            let required_cluster = (!cluster.contains(&0)).then_some(cluster);

            // Every launch of such a kernel fails without running it. A captured graph would instead run each block as
            // its own cluster, which the kernel does not expect either.
            if required_cluster.is_none() && attribute(ffi::FUNCTION_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET)? != 0 {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` must run in clusters but does not fix their shape. Set it with the PTX directive \
                     `.reqnctapercluster`",
                    artifact.symbol(),
                )));
            }

            Ok(CudaKernelResources::new(
                artifact,
                unsigned(attribute(ffi::FUNCTION_ATTRIBUTE_NUM_REGS)?)?,
                unsigned(attribute(ffi::FUNCTION_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?)?,
                unsigned(local_memory_bytes)?,
                unsigned(static_shared_memory_bytes)?,
                required_cluster,
            ))
        });

        let resources = match function_result {
            Ok(resources) => resources,
            Err(error) => {
                // SAFETY: `module` has never been published or launched and its load context is still current.
                return Err(
                    match self.api.validate_status(unsafe { self.api.module_unload()(module) }, "cuModuleUnload") {
                        Ok(()) => CudaKernelLoadError::NoModule(error),
                        Err(cleanup) => CudaKernelLoadError::Uncertain(Error::combine(vec![error, cleanup]).unwrap()),
                    },
                );
            }
        };

        Ok(CudaLoadedKernel::new(context, module, function, artifact.image().len(), resources))
    }

    unsafe fn prepare(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: &mut CudaLaunchParameters<'_>,
    ) -> Result<(), Error> {
        // No stream resources are needed for frames that cannot use a private graph.
        if parameters.scratch_bytes() == 0 || parameters.section_addresses().is_none() {
            return Ok(());
        }

        // SAFETY: The caller supplies a validated frame and stream in the module's current context.
        let event = unsafe { self.completion_event(kernel, dimensions, stream)? };
        let mut event = event.lock().unwrap_or_else(PoisonError::into_inner);

        // SAFETY: The stream lock serializes binding and upload with launches of this executable.
        if let Some((graph, executable)) =
            unsafe { self.bind_section_graph(kernel, dimensions, parameters, &mut event)? }
        {
            // SAFETY: The event retains the graph and its module until the upload completes. Even a failed upload may
            // have enqueued work, but it cannot have executed any of the kernel's writes.
            let status = unsafe { (graph.graph_upload())(executable.as_ptr(), stream) };
            let upload = self.api.validate_status(status, "cuGraphUpload");
            return unsafe { self.record_completion(stream, &mut event, upload) };
        }

        Ok(())
    }

    unsafe fn launch(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: &mut CudaLaunchParameters<'_>,
    ) -> Result<(), Error> {
        // SAFETY: The caller supplies a live stream in the module's current context.
        let event = unsafe { self.completion_event(kernel, dimensions, stream)? };

        // Hold this stream's lock across enqueue and record. Another stream can submit to the same kernel while a
        // driver call blocks. Our event borrow excludes reclamation even before the first record.
        let mut event = event.lock().unwrap_or_else(PoisonError::into_inner);

        let bytes = parameters.scratch_bytes();

        // SAFETY: The validated frame and stream lock cover graph binding through completion recording.
        if bytes != 0
            && let Some((graph, executable)) =
                unsafe { self.bind_section_graph(kernel, dimensions, parameters, &mut event)? }
        {
            // SAFETY: Every node now refers to this launch. The event retains the graph and its module.
            let status = unsafe { (graph.graph_launch())(executable.as_ptr(), stream) };
            let launch = self.api.validate_status(status, "cuGraphLaunch");
            return unsafe { self.record_completion(stream, &mut event, launch) }.map_err(Error::submission);
        }

        // Stream commands need a private allocation only for copies outside a section graph.
        let scratch = if bytes == 0 {
            0
        } else {
            // SAFETY: All copies, kernels and the release use this live, non-capturing stream.
            unsafe { self.allocate_scratch(stream, bytes)? }
        };

        // SAFETY: The caller supplies a validated frame. Scratch covers all copies through completion.
        let result = match unsafe { self.submit(kernel, dimensions, stream, parameters, scratch) } {
            Err(error) if !error.submitted => Err(error.into_error(&self.api)),
            result => {
                let launch = result.map(|_| ()).map_err(|error| error.into_error(&self.api));

                // SAFETY: The stream lock still covers this submission and its completion event.
                unsafe { self.record_completion(stream, &mut event, launch) }.map_err(Error::submission)
            }
        };

        if scratch == 0 {
            return result;
        }

        // Release even on copy or enqueue failure. A cleanup error after a successful launch must prevent retry.
        // SAFETY: All possible uses of the temporary allocation precede its release on this stream.
        match (result, unsafe { self.free_scratch(stream, scratch) }) {
            (result, Ok(())) => result,
            (Ok(()), Err(error)) => Err(Error::submission(error)),
            (Err(Error::Submission { cause }), Err(error)) => {
                Err(Error::submission(Error::Multiple { errors: vec![*cause, error] }))
            }
            (Err(error), Err(cleanup)) => Err(Error::Multiple { errors: vec![error, cleanup] }),
        }
    }

    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error> {
        let mut state = kernel.state.lock().unwrap_or_else(PoisonError::into_inner);
        let count = state.events.len();
        state.reclaim_completed(&self.api, count)?;
        Ok(state.events.is_empty())
    }

    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel) -> Result<(), CudaUnloadError> {
        let mut failures = Vec::new();
        let mut state = kernel.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.streams.clear();

        for (_, event) in std::mem::take(&mut state.events) {
            state.destroy_event(&self.api, event, &mut failures);
        }

        if state.graph_destroy_failed {
            failures.push(Error::unavailable("a CUDA section graph may still reference the module"));
            return Err(CudaUnloadError::Uncertain(Error::combine(failures).unwrap()));
        }

        // SAFETY: The caller ensures `kernel`'s owning context is current, all launches have completed, and `module` is
        // unloaded at most once.
        let unload_error = self
            .api
            .validate_status(unsafe { (self.api.module_unload())(kernel.module) }, "cuModuleUnload")
            .err();
        let uncertain = unload_error.is_some();

        failures.extend(unload_error);

        match Error::combine(failures) {
            Some(error) if uncertain => Err(CudaUnloadError::Uncertain(error)),
            Some(error) => Err(CudaUnloadError::Unloaded(error)),
            None => Ok(()),
        }
    }

    unsafe fn unload_kernels(&self, context: CudaContext, kernels: &[&CudaLoadedKernel]) -> CudaBatchUnloadOutcome {
        if kernels.is_empty() {
            return CudaBatchUnloadOutcome::new(false, 0, None);
        }

        let guard = match self.make_context_current(context.handle()) {
            Ok(guard) => guard,
            Err(error) => return CudaBatchUnloadOutcome::new(true, 0, Some(error)),
        };

        let mut failures = Vec::new();
        let mut needs_synchronize = false;

        for kernel in kernels {
            match self.is_idle(kernel) {
                Ok(true) => {}
                Ok(false) => {
                    needs_synchronize = true;
                    break;
                }
                Err(error) => {
                    failures.push(error);
                    needs_synchronize = true;
                    break;
                }
            }
        }

        // SAFETY: `guard` bound `context` as current and the caller excludes stream capture across `context`.
        if needs_synchronize
            && let Err(error) =
                self.api.validate_status(unsafe { (self.api.context_synchronize())() }, "cuCtxSynchronize")
        {
            failures.push(error);
            failures.extend(guard.finish().err());
            return CudaBatchUnloadOutcome::new(true, 0, Error::combine(failures));
        }

        let mut uncertain_unloads = 0;

        for kernel in kernels {
            // SAFETY: The caller excludes use of these modules and capture in the current context. Every kernel was
            // proven idle or synchronized above.
            match unsafe { self.unload_kernel(kernel) } {
                Ok(()) => {}
                Err(CudaUnloadError::Uncertain(error)) => {
                    uncertain_unloads += 1;
                    failures.push(error);
                }
                Err(CudaUnloadError::Unloaded(error)) => {
                    failures.push(error);
                }
            }
        }

        failures.extend(guard.finish().err());

        CudaBatchUnloadOutcome::new(false, uncertain_unloads, Error::combine(failures))
    }
}

/// Completion evidence from submissions on a loaded module's owning context.
#[derive(Debug, Default)]
struct CudaLoadedKernelState {
    /// Latest completion event for each stream, keyed by permanent ID because stream handles can be reused.
    events: HashMap<u64, Arc<Mutex<CudaCompletionEvent>>>,

    /// Stream IDs in polling order. Each event in the map has exactly one entry here.
    streams: VecDeque<u64>,

    /// A failed graph destroy can leave a live reference to the module even after synchronization.
    graph_destroy_failed: bool,
}

impl CudaLoadedKernelState {
    /// Borrows the completion event for one submission, creating it before enqueue if needed.
    fn event(&mut self, api: &ffi::Api, stream_id: u64) -> Result<Arc<Mutex<CudaCompletionEvent>>, Error> {
        if let Some(event) = self.events.get(&stream_id) {
            return Ok(event.clone());
        }

        // Keep both prepared graphs when callers alternate two synchronized streams. Beyond that pair, poll two streams
        // per new one so the backlog shrinks. Module eviction still polls every stream.
        if self.events.len() >= 2 {
            self.reclaim_completed(api, 2)?;
        }

        let mut handle = std::ptr::null_mut();

        // SAFETY: The owning context is current and `&mut handle` is a valid output pointer.
        let status = unsafe { (api.event_create())(&mut handle, ffi::EVENT_DISABLE_TIMING) };

        api.validate_status(status, "cuEventCreate")?;

        if handle.is_null() {
            return Err(Error::internal("CUDA driver returned a null completion event"));
        }

        let event = Arc::new(Mutex::new(CudaCompletionEvent { handle, completion_unknown: false, graph: None }));
        self.events.insert(stream_id, event.clone());
        self.streams.push_back(stream_id);
        Ok(event)
    }

    /// Polls up to `count` streams in rotation. A pending submission or failed query leaves its event in the queue.
    fn reclaim_completed(&mut self, api: &ffi::Api, count: usize) -> Result<(), Error> {
        let mut errors = Vec::new();
        for _ in 0..count.min(self.streams.len()) {
            let stream_id = self.streams.pop_front().unwrap();

            // The map lock prevents new borrows. An existing borrow spans the owning stream's enqueue and record, so
            // its event could still describe the previous launch or have no record yet.
            if let Some(event) = Arc::get_mut(self.events.get_mut(&stream_id).unwrap()) {
                let event = event.get_mut().unwrap_or_else(PoisonError::into_inner);
                if event.completion_unknown {
                    self.streams.push_back(stream_id);
                    continue;
                }

                // SAFETY: The event is live in the current context and no submission can change its record.
                let status = unsafe { (api.event_query())(event.handle) };
                if status == ffi::SUCCESS {
                    let event = self.events.remove(&stream_id).unwrap();
                    self.destroy_event(api, event, &mut errors);
                    continue;
                }

                if status != ffi::NOT_READY {
                    errors.extend(api.validate_status(status, "cuEventQuery").err());
                }
            }

            self.streams.push_back(stream_id);
        }

        Error::combine(errors).map_or(Ok(()), Err)
    }

    /// Retires a completed stream entry after the last host borrow. Attempt each release at most once.
    fn destroy_event(&mut self, api: &ffi::Api, event: Arc<Mutex<CudaCompletionEvent>>, errors: &mut Vec<Error>) {
        let event = Arc::into_inner(event).unwrap().into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(graph) = event.graph {
            errors.extend(self.destroy_graph(api, *graph).err());
        }

        // SAFETY: The event has completed or the owning context has synchronized. No borrower remains.
        let status = unsafe { (api.event_destroy())(event.handle) };
        errors.extend(api.validate_status(status, "cuEventDestroy").err());
    }

    /// Destroys a completed or partially built graph before its module can be unloaded.
    fn destroy_graph(&mut self, api: &ffi::Api, graph: CudaSectionGraph) -> Result<(), Error> {
        let (functions, _) = api.section_graph_api()?.unwrap();
        if let Some(executable) = graph.executable {
            // SAFETY: The event has retired and the executable is exclusively owned.
            let status = unsafe { functions.graph_exec_destroy()(executable.as_ptr()) };
            if status != ffi::SUCCESS {
                self.graph_destroy_failed = true;
                return api.validate_status(status, "cuGraphExecDestroy");
            }
        }

        // SAFETY: The source graph owns the nodes and no executable still needs them.
        let status = unsafe { functions.graph_destroy()(graph.source.as_ptr()) };
        self.graph_destroy_failed |= status != ffi::SUCCESS;
        api.validate_status(status, "cuGraphDestroy")
    }
}

/// An event owned by one loaded kernel and recorded only on its associated stream.
#[derive(Debug)]
struct CudaCompletionEvent {
    /// CUDA event released only by the kernel's driver after all host borrows end.
    handle: *mut ffi::CUevent_st,

    /// A failed record requires context synchronization before retiring this stream.
    completion_unknown: bool,

    /// Allocated only for a map with overlapping sections. Other streams have independent executables.
    graph: Option<Box<CudaSectionGraph>>,
}

// SAFETY: CUDA permits event and graph operations from different host threads with the owning context current. The
// stream mutex serializes graph updates, launch and completion recording.
unsafe impl Send for CudaCompletionEvent {}

/// The copy and kernel for each section form one chain because the next copy overwrites the same scratch. CUDA requires
/// the original graph and its node handles for updates to the executable.
#[derive(Debug)]
struct CudaSectionGraph {
    /// Owns all nodes, including during rollback of a failed construction.
    source: NonNull<ffi::CUgraph_st>,

    /// Present once all nodes have been added and instantiated.
    executable: Option<NonNull<ffi::CUgraphExec_st>>,

    /// Stable device address returned by the allocation node. Its contents live only within one execution.
    scratch: u64,

    /// Capacity fixed when the graph is built.
    scratch_bytes: usize,

    /// Copy and kernel node handles in execution order, independent of the direction of the shift.
    nodes: [(*mut ffi::CUgraphNode_st, *mut ffi::CUgraphNode_st); CudaInputSnapshots::SECTIONS as usize],
}

impl CudaSectionGraph {
    /// Creates an empty graph for a single loaded kernel and stream.
    fn new(api: &ffi::Api, nodes: &ffi::GraphNodeApi, scratch_bytes: usize) -> Result<Self, Error> {
        let mut source = ptr::null_mut();

        // SAFETY: The output slot is writable and CUDA requires zero flags.
        let status = unsafe { (nodes.graph_create())(&mut source, 0) };

        api.validate_status(status, "cuGraphCreate")?;

        let source =
            NonNull::new(source).ok_or_else(|| Error::internal("CUDA driver returned a null section graph"))?;

        Ok(Self { source, executable: None, scratch: 0, scratch_bytes, nodes: Default::default() })
    }

    /// Adds the chain on first use and replaces all copy and kernel parameters on subsequent launches. Updates affect
    /// only future launches. Returns `None` before binding any arguments if the device cannot allocate graph memory.
    /// Discard the source graph in that case or on any construction error.
    ///
    /// # Safety
    ///
    /// Hold the stream lock and supply a validated sectioned frame with same-context device allocations. Each section
    /// must fit in this graph's scratch allocation.
    unsafe fn bind(
        &mut self,
        api: &ffi::Api,
        (graph, nodes): &(ffi::GraphApi, ffi::GraphNodeApi),
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        parameters: &mut CudaLaunchParameters<'_>,
    ) -> Result<Option<NonNull<ffi::CUgraphExec_st>>, Error> {
        let context = kernel.context.handle();
        let mut previous = ptr::null_mut();

        // CUDA fixes the address when adding the node. Keeping the allocation and free in this graph lets CUDA reuse
        // its backing memory across stream waits independently of the application's memory pool.
        if self.executable.is_none() {
            let mut allocation = ffi::CudaMemoryAllocationNodeParameters {
                allocation_type: ffi::MEMORY_ALLOCATION_TYPE_PINNED,
                handle_types: 0,
                location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
                device: kernel.context.device(),
                windows_security_attributes: ptr::null_mut(),
                reserved: [0; 64],
                access_descriptors: ptr::null(),
                access_descriptor_count: 0,
                bytes: self.scratch_bytes,
                pointer: 0,
            };

            // SAFETY: The allocation starts the chain in this empty graph. Both outputs are writable.
            let status = unsafe {
                nodes.graph_add_allocation()(&mut previous, self.source.as_ptr(), ptr::null(), 0, &mut allocation)
            };

            if status == ffi::NOT_SUPPORTED {
                return Ok(None);
            }

            api.validate_status(status, "cuGraphAddMemAllocNode")?;

            if previous.is_null() || allocation.pointer == 0 {
                return Err(Error::internal("CUDA driver returned a null graph allocation node or address"));
            }

            self.scratch = allocation.pointer;
        }

        let mut grid = dimensions.grid();
        grid[0] /= CudaInputSnapshots::SECTIONS;

        for (section, (copy_node, kernel_node)) in self.nodes.iter_mut().enumerate() {
            let (destination, source, bytes) = parameters.bind(self.scratch, section).next().unwrap();
            let copy = ffi::CudaMemoryCopy {
                source_memory_type: ffi::MEMORY_TYPE_DEVICE,
                source_device: source,
                destination_memory_type: ffi::MEMORY_TYPE_DEVICE,
                destination_device: destination,
                width_in_bytes: bytes,
                height: 1,
                depth: 1,
                ..Default::default()
            };

            let launch = ffi::CudaKernelNodeParameters {
                function: kernel.function,
                grid,
                block: dimensions.block(),
                shared_memory_bytes: dimensions.dynamic_shared_memory_bytes(),
                parameters: parameters.as_mut_ptr(),
                ..Default::default()
            };

            if let Some(executable) = self.executable {
                // SAFETY: These nodes belong to the retained source graph. Both addresses are in the original context
                // and the copy remains one-dimensional. CUDA copies the argument values during update.
                unsafe {
                    let status = nodes.graph_update_copy()(executable.as_ptr(), *copy_node, &copy, context);
                    api.validate_status(status, "cuGraphExecMemcpyNodeSetParams")?;
                    let status = nodes.graph_update_kernel()(executable.as_ptr(), *kernel_node, &launch);
                    api.validate_status(status, "cuGraphExecKernelNodeSetParams")?;
                }
            } else {
                // SAFETY: All dependencies precede their consumers in this graph. Both output slots and the native
                // argument values are live until CUDA has copied them.
                unsafe {
                    let status = nodes.graph_add_copy()(copy_node, self.source.as_ptr(), &previous, 1, &copy, context);
                    api.validate_status(status, "cuGraphAddMemcpyNode")?;

                    if copy_node.is_null() {
                        return Err(Error::internal("CUDA driver returned a null copy node"));
                    }

                    let status = nodes.graph_add_kernel()(kernel_node, self.source.as_ptr(), copy_node, 1, &launch);
                    api.validate_status(status, "cuGraphAddKernelNode")?;
                    if kernel_node.is_null() {
                        return Err(Error::internal("CUDA driver returned a null kernel node"));
                    }
                }

                previous = *kernel_node;
            }
        }

        if self.executable.is_none() {
            let mut free = ptr::null_mut();

            // SAFETY: The last kernel depends on every use of this graph's only allocation.
            let status = unsafe { nodes.graph_add_free()(&mut free, self.source.as_ptr(), &previous, 1, self.scratch) };
            api.validate_status(status, "cuGraphAddMemFreeNode")?;
            if free.is_null() {
                return Err(Error::internal("CUDA driver returned a null free node"));
            }

            let mut executable = ptr::null_mut();

            // SAFETY: The chain is complete. The source graph remains live for future updates.
            let status = unsafe { graph.graph_instantiate()(&mut executable, self.source.as_ptr(), 0) };
            api.validate_status(status, "cuGraphInstantiateWithFlags")?;

            self.executable = Some(
                NonNull::new(executable)
                    .ok_or_else(|| Error::internal("CUDA driver returned a null executable graph"))?,
            );
        }

        Ok(self.executable)
    }
}

/// Restores the caller's current context after temporarily selecting a module's context.
struct CudaCurrentContextGuard<'o> {
    /// Driver owning the context entry points.
    driver: &'o CudaDriver,

    /// Context current before selection, including null when no context was bound.
    previous: *mut ffi::CUctx_st,

    /// Whether the selected context differs from the previous one and still needs restoration.
    restore: bool,
}

impl CudaCurrentContextGuard<'_> {
    /// Restores the previous context once, retaining the restoration obligation when `cuCtxSetCurrent` fails.
    fn restore_once(&mut self) -> Result<(), Error> {
        if self.restore {
            // SAFETY: `self.previous` is either null or the context handle bound when `make_context_current` began,
            // which the caller keeps alive across the guarded scope.
            self.driver.api.validate_status(
                unsafe { (self.driver.api.context_set_current())(self.previous) },
                "cuCtxSetCurrent",
            )?;
            self.restore = false;
        }
        Ok(())
    }

    /// Restores the previous context, retrying once on failure while preserving every reported error, and consumes the
    /// guard without repeating a persistent failure on drop.
    fn finish(mut self) -> Result<(), Error> {
        let mut errors = Vec::new();
        if let Err(first_error) = self.restore_once() {
            errors.push(first_error);
            if let Err(retry_error) = self.restore_once() {
                errors.push(retry_error);
            }
        }

        self.restore = false;
        match Error::combine(errors) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for CudaCurrentContextGuard<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.restore_once() {
            error.record_cleanup_error();
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::RefCell;
    use std::ffi::{CStr, c_char};
    use std::sync::TryLockError;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::graphs::tests::resolve as resolve_graph;
    use crate::launches::tests::test_stream;
    use crate::tests::{CLEANUP_ERROR_TEST_LOCK, test_artifact, test_fatbin, test_resources};
    use crate::{
        CudaKernelAbi, CudaKernelLaunch, CudaScalarType, CudaTensorMapFill, CudaTensorMapL2Promotion,
        CudaTensorMapSwizzle,
    };

    #[cfg(feature = "cutile")]
    use crate::collectives::storage::tests::resolve as resolve_storage;
    #[cfg(feature = "cutile")]
    use crate::kernels::cutile::tests::{fixture_output_for, split_copy};
    #[cfg(feature = "cutile")]
    use crate::launches::tests::shifted_copy;

    use super::*;

    /// Thread-local CUDA state used to exercise the real adapter through its function table.
    struct TestDriverState {
        /// Entry points called in order.
        calls: Vec<&'static str>,

        /// Size of the fixture's stream allocation for input snapshots.
        scratch_bytes: usize,

        /// Simulates a driver without the optional node update functions.
        missing_node_updates: bool,

        /// Section copy sources and kernel outputs in node order.
        node_addresses: Vec<(usize, u64)>,

        /// Injected return codes consumed in order for individual entry points.
        results: HashMap<&'static str, VecDeque<i32>>,

        /// Current context, stream context, module, and function handles.
        handles: [usize; 4],

        /// Context identifier and current device ordinal.
        identity: (u64, i32),

        /// Capture state returned for the supplied stream.
        capture_status: i32,

        /// Compute capability components.
        capability: [i32; 2],

        /// Device default, device opt-in, and kernel static shared memory byte counts.
        shared_memory: [i32; 3],

        /// Local memory bytes that the kernel needs per thread.
        local_memory: i32,

        /// Registers per thread of the loaded function.
        registers: i32,

        /// Maximum threads per block of the loaded function.
        maximum_threads: i32,

        /// Blocks per cluster that the loaded function requires, or zeros without a requirement.
        cluster: [i32; 3],

        /// Whether the loaded function must run in clusters.
        explicit_cluster: bool,

        /// Scalar arguments of the last tensor map in declaration order, followed by its four arrays.
        tensor_map: Option<([u64; 7], [Vec<u64>; 4])>,

        /// Context handles passed to the setter.
        selected_contexts: Vec<usize>,

        /// Loaded image length, where `None` denotes NUL-terminated PTX.
        image_length: Option<usize>,

        /// Raw pointer address passed to `cuModuleLoadDataEx`.
        image_address: usize,

        /// Bytes passed to the module loader.
        image: Vec<u8>,

        /// Module load JIT compilation options and option pointer addresses.
        load_options: (u32, usize, usize),

        /// Symbol passed to the function resolver.
        symbol: Vec<u8>,

        /// Device attribute requests and their device ordinals.
        device_attributes: Vec<(i32, i32)>,

        /// Kernel identities and attributes queried during configuration.
        function_attribute_queries: Vec<(i32, usize)>,

        /// Stream handles inspected for ownership and capture.
        inspected_streams: Vec<usize>,

        /// Context handles queried for unique identity.
        inspected_contexts: Vec<usize>,

        /// Module handles queried for kernel symbols.
        inspected_modules: Vec<usize>,

        /// Function attribute writes, including function identity.
        function_attributes: Vec<(usize, i32, i32)>,

        /// Function, grid, block, shared memory, stream, parameter storage, and extra launch fields.
        launch: Option<(usize, [u32; 3], [u32; 3], u32, usize, usize, usize)>,

        /// Signals that the native launch has begun and waits for permission to return.
        pause_launch: Option<(Sender<()>, Receiver<()>)>,

        /// The graph fixture alone provides a device address followed by a `u32` to copy during capture.
        captured_scalars: Option<Vec<u32>>,

        /// Module handles passed to unload.
        unloaded_modules: Vec<usize>,

        /// Live module handles accepted by the native interface.
        live_modules: Vec<usize>,

        /// Whether `cuEventCreate` writes a null completion event despite returning success.
        null_event: bool,

        /// A fresh generation simulates a newly created stream reusing the same raw address.
        stream_generation: u32,

        /// Number of non-timing events created by this driver.
        next_event: usize,

        /// Events and streams passed to recording, in submission order.
        recordings: Vec<(usize, usize)>,

        /// Event handles the simulated GPU has completed.
        completed: Vec<usize>,

        /// Event handles retired by the driver.
        destroyed: Vec<usize>,
    }

    impl Default for TestDriverState {
        fn default() -> Self {
            Self {
                calls: Vec::new(),
                scratch_bytes: 0,
                missing_node_updates: false,
                node_addresses: Vec::new(),
                results: HashMap::new(),
                handles: [11, 11, 22, 33],
                identity: (123, 2),
                capture_status: 0,
                capability: [9, 0],
                shared_memory: [49_152, 98_304, 1_024],
                local_memory: 524_288,
                registers: 24,
                maximum_threads: 1_024,
                cluster: [0; 3],
                explicit_cluster: false,
                tensor_map: None,
                selected_contexts: Vec::new(),
                image_length: None,
                image_address: 0,
                image: Vec::new(),
                load_options: (0, 0, 0),
                symbol: Vec::new(),
                device_attributes: Vec::new(),
                function_attribute_queries: Vec::new(),
                inspected_streams: Vec::new(),
                inspected_contexts: Vec::new(),
                inspected_modules: Vec::new(),
                function_attributes: Vec::new(),
                launch: None,
                pause_launch: None,
                captured_scalars: None,
                unloaded_modules: Vec::new(),
                live_modules: vec![22, 23],
                null_event: false,
                stream_generation: 0,
                next_event: 0,
                recordings: Vec::new(),
                completed: Vec::new(),
                destroyed: Vec::new(),
            }
        }
    }

    thread_local! {
        /// Each test and its synchronous C calls use isolated state, allowing the suite to run in parallel.
        static STATE: RefCell<TestDriverState> = RefCell::new(TestDriverState::default());
    }

    /// Records a C entry point and consumes one injected failure, if configured.
    pub(crate) fn record(operation: &'static str) -> i32 {
        STATE.with_borrow_mut(|state| {
            state.calls.push(operation);
            state.results.get_mut(operation).and_then(VecDeque::pop_front).unwrap_or(ffi::SUCCESS)
        })
    }

    /// Supplies an exact failure schedule for a test entry point.
    pub(crate) fn fail(operation: &'static str, results: impl IntoIterator<Item = i32>) {
        STATE.with_borrow_mut(|state| {
            state.results.insert(operation, results.into_iter().collect());
        });
    }

    /// Provides the function table stubs for the native adapter, while launcher tests mock the driver trait directly.
    pub(crate) fn test_driver() -> CudaDriver {
        STATE.with_borrow_mut(|state| *state = TestDriverState::default());
        CudaDriver { api: ffi::tests::stub_api(get_error_name, get_error_string) }
    }

    /// Simulates a thread with no current context and a visible Blackwell GPU.
    #[cfg(feature = "ptx")]
    pub(crate) fn device_driver() -> CudaDriver {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| {
            state.handles[0] = 0;
            state.capability = [10, 0];
        });
        driver
    }

    /// Configures the graph fixture for a synthetic cubin with a pointer followed by a 32-bit scalar.
    pub(crate) fn graph_driver(artifact: &CudaKernelArtifact) -> CudaDriver {
        let driver = test_driver();
        let architecture = artifact.cubin_architecture().unwrap() as i32;
        STATE.with_borrow_mut(|state| {
            state.image_length = Some(artifact.image().len());
            state.capability = [architecture / 10, architecture % 10];
            state.captured_scalars = Some(Vec::new());
        });
        driver
    }

    /// Returns the scalar value copied from each graph launch in capture order.
    pub(crate) fn captured_scalars() -> Vec<u32> {
        STATE.with_borrow(|state| state.captured_scalars.clone().unwrap())
    }

    /// Returns a snapshot of all driver calls for checking cross-resource ordering.
    pub(crate) fn calls() -> Vec<&'static str> {
        STATE.with_borrow(|state| state.calls.clone())
    }

    /// Simulates capture or handle reuse on the test stream.
    pub(crate) fn set_stream(capture_status: i32, generation: u32) {
        STATE.with_borrow_mut(|state| {
            state.capture_status = capture_status;
            state.stream_generation = generation;
        });
    }

    /// Resolves the optional standalone device functions for a single simulated allocation.
    #[cfg(feature = "ptx")]
    fn resolve_device(name: &[u8]) -> Option<*mut c_void> {
        unsafe extern "C" fn device_count(count: *mut i32) -> i32 {
            // SAFETY: The caller provides a writable count.
            unsafe { *count = 1 };
            record("cuDeviceGetCount")
        }

        unsafe extern "C" fn device_get(device: *mut i32, ordinal: i32) -> i32 {
            // SAFETY: The caller provides a writable device handle.
            unsafe { *device = ordinal };
            record("cuDeviceGet")
        }

        unsafe extern "C" fn context_create(context: *mut *mut ffi::CUctx_st, _: u32, _: i32) -> i32 {
            let result = record("cuCtxCreate");
            if result == ffi::SUCCESS {
                STATE.with_borrow_mut(|state| state.handles[0] = 11);
                // SAFETY: The caller provides a writable context handle.
                unsafe { *context = 11 as *mut _ };
            }
            result
        }

        unsafe extern "C" fn context_destroy(_: *mut ffi::CUctx_st) -> i32 {
            STATE.with_borrow_mut(|state| state.handles[0] = 0);
            record("cuCtxDestroy")
        }

        unsafe extern "C" fn stream_create(stream: *mut *mut ffi::CUstream_st, _: u32) -> i32 {
            // SAFETY: The caller provides a writable stream handle.
            unsafe { *stream = 42 as *mut _ };
            record("cuStreamCreate")
        }

        unsafe extern "C" fn allocate(address: *mut u64, _: usize) -> i32 {
            // SAFETY: The caller provides a writable device address.
            unsafe { *address = 4096 };
            record("cuMemAlloc")
        }

        unsafe extern "C" fn fill(address: u64, value: u8, size: usize, stream: *mut ffi::CUstream_st) -> i32 {
            if (address, value, size, stream.addr()) != (4096, 0, 4, 42) {
                return 1;
            }
            record("cuMemsetD8Async")
        }

        unsafe extern "C" fn free(address: u64) -> i32 {
            if address != 4096 {
                return 1;
            }
            record("cuMemFree")
        }

        unsafe extern "C" fn upload(_: u64, _: *const c_void, _: usize) -> i32 {
            record("cuMemcpyHtoD")
        }

        unsafe extern "C" fn download(_: *mut c_void, _: u64, _: usize) -> i32 {
            record("cuMemcpyDtoH")
        }

        Some(match name {
            b"cuDeviceGetCount" => device_count as *mut c_void,
            b"cuDeviceGet" => device_get as *mut c_void,
            b"cuCtxCreate" => context_create as *mut c_void,
            b"cuCtxDestroy" => context_destroy as *mut c_void,
            b"cuStreamCreate" => stream_create as *mut c_void,
            b"cuStreamSynchronize" => resolve_graph(name)?,
            b"cuMemAlloc" => allocate as *mut c_void,
            b"cuMemsetD8Async" => fill as *mut c_void,
            b"cuMemFree" => free as *mut c_void,
            b"cuMemcpyHtoD" => upload as *mut c_void,
            b"cuMemcpyDtoH" => download as *mut c_void,
            _ => return None,
        })
    }

    /// Negotiates each test entry point with its actual CUDA function type.
    pub(crate) unsafe extern "C" fn resolve(
        name: *const c_char,
        function: *mut *mut c_void,
        version: i32,
        flags: u64,
        status: *mut i32,
    ) -> i32 {
        // SAFETY: The bootstrap resolver supplies a NUL-terminated name.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        #[cfg(feature = "ptx")]
        if version == 11_000 && flags == 0 {
            let Some(pointer) = resolve_device(name) else { return 1 };
            // SAFETY: Both output slots are writable and the signatures match the requested ABI.
            unsafe {
                *function = pointer;
                *status = 0;
            }
            return ffi::SUCCESS;
        }
        let expected = if name.starts_with(b"cuMulticast") { 12_030 } else { 12_000 };
        if version != expected || flags != 0 {
            return 1;
        }

        let pointer = match name {
            b"cuDeviceGetAttribute" => device_get_attribute as ffi::CuDeviceGetAttribute as *mut c_void,
            b"cuCtxGetCurrent" => context_get_current as ffi::CuCtxGetCurrent as *mut c_void,
            b"cuCtxGetId" => context_get_id as ffi::CuCtxGetId as *mut c_void,
            b"cuCtxGetDevice" => context_get_device as ffi::CuCtxGetDevice as *mut c_void,
            b"cuCtxSetCurrent" => context_set_current as ffi::CuCtxSetCurrent as *mut c_void,
            b"cuCtxSynchronize" => context_synchronize as ffi::CuCtxSynchronize as *mut c_void,
            b"cuStreamGetCtx" => stream_get_context as ffi::CuStreamGetCtx as *mut c_void,
            b"cuStreamGetId" => stream_get_id as ffi::CuStreamGetId as *mut c_void,
            b"cuEventCreate" => event_create as ffi::CuEventCreate as *mut c_void,
            b"cuEventRecord" => event_record as ffi::CuEventRecord as *mut c_void,
            b"cuEventQuery" => event_query as ffi::CuEventQuery as *mut c_void,
            b"cuEventDestroy" => event_destroy as ffi::CuEventDestroy as *mut c_void,
            b"cuStreamIsCapturing" => stream_is_capturing as ffi::CuStreamIsCapturing as *mut c_void,
            b"cuFuncGetAttribute" => function_get_attribute as ffi::CuFuncGetAttribute as *mut c_void,
            b"cuFuncSetAttribute" => function_set_attribute as ffi::CuFuncSetAttribute as *mut c_void,
            b"cuTensorMapEncodeTiled" => tensor_map_encode_tiled as ffi::CuTensorMapEncodeTiled as *mut c_void,
            b"cuModuleLoadDataEx" => module_load_data_ex as ffi::CuModuleLoadDataEx as *mut c_void,
            b"cuModuleUnload" => module_unload as ffi::CuModuleUnload as *mut c_void,
            b"cuModuleGetFunction" => module_get_function as ffi::CuModuleGetFunction as *mut c_void,
            b"cuMemAllocAsync" => memory_allocate_async as ffi::CuMemAllocAsync as *mut c_void,
            b"cuMemcpyDtoDAsync" => memory_copy_async as ffi::CuMemcpyDtoDAsync as *mut c_void,
            b"cuMemFreeAsync" => memory_free_async as ffi::CuMemFreeAsync as *mut c_void,
            b"cuLaunchKernel" => launch_kernel as ffi::CuLaunchKernel as *mut c_void,
            b"cuGraphCreate" => graph_create as ffi::CuGraphCreate as *mut c_void,
            b"cuGraphAddMemAllocNode" => graph_add_allocation as ffi::CuGraphAddMemAllocNode as *mut c_void,
            b"cuGraphAddMemcpyNode" => graph_add_copy as ffi::CuGraphAddMemcpyNode as *mut c_void,
            b"cuGraphAddKernelNode" => graph_add_kernel as ffi::CuGraphAddKernelNode as *mut c_void,
            b"cuGraphAddMemFreeNode" => graph_add_free as ffi::CuGraphAddMemFreeNode as *mut c_void,
            b"cuGraphExecMemcpyNodeSetParams" if STATE.with_borrow(|state| state.missing_node_updates) => {
                ptr::null_mut()
            }
            b"cuGraphExecMemcpyNodeSetParams" => {
                graph_update_copy as ffi::CuGraphExecMemcpyNodeSetParams as *mut c_void
            }
            b"cuGraphExecKernelNodeSetParams" => {
                graph_update_kernel as ffi::CuGraphExecKernelNodeSetParams as *mut c_void
            }
            name => {
                let pointer = resolve_graph(name);
                #[cfg(feature = "cutile")]
                let pointer = pointer.or_else(|| resolve_storage(name));
                let Some(pointer) = pointer else { return 1 };
                pointer
            }
        };

        // SAFETY: The bootstrap resolver supplies both output slots and the signatures above match the symbols.
        unsafe {
            *function = pointer;
            *status = 0;
        }
        ffi::SUCCESS
    }

    /// Identifies a synthetic module in the launcher's outstanding and retired module sets.
    pub(crate) fn module_id(kernel: &CudaLoadedKernel) -> usize {
        kernel.module.addr()
    }

    /// Returns a configured borrowed kernel without invoking a module load.
    fn test_kernel() -> CudaLoadedKernel {
        test_kernel_with_module(22)
    }

    /// Returns a configured borrowed kernel with an explicit module handle.
    fn test_kernel_with_module(module: usize) -> CudaLoadedKernel {
        let artifact = test_artifact(Vec::new())
            .with_launch_dimensions(CudaKernelLaunchDimensions::new([1; 3], [1; 3], 97_280).unwrap());
        CudaLoadedKernel::new(
            CudaContext::new(11usize as *mut _, 123, 2),
            module as *mut _,
            33usize as *mut _,
            64,
            test_resources(&artifact, None),
        )
    }

    /// Supplies stable, distinct stream identities to tests.
    unsafe extern "C" fn stream_get_id(stream: *mut ffi::CUstream_st, id: *mut u64) -> i32 {
        unsafe { *id = STATE.with_borrow(|state| u64::from(state.stream_generation) << 32 | stream.addr() as u64) };
        record("cuStreamGetId")
    }

    /// Allocates a distinct non-timing event.
    unsafe extern "C" fn event_create(event: *mut *mut ffi::CUevent_st, flags: u32) -> i32 {
        let status = record("cuEventCreate");
        if status == ffi::SUCCESS && flags == ffi::EVENT_DISABLE_TIMING {
            STATE.with_borrow_mut(|state| {
                if state.null_event {
                    unsafe { *event = std::ptr::null_mut() };
                } else {
                    state.next_event += 1;
                    unsafe { *event = state.next_event as *mut ffi::CUevent_st };
                }
            });
        }
        status
    }

    /// Records the event associated with each stream submission.
    unsafe extern "C" fn event_record(event: *mut ffi::CUevent_st, stream: *mut ffi::CUstream_st) -> i32 {
        STATE.with_borrow_mut(|state| state.recordings.push((event.addr(), stream.addr())));
        record("cuEventRecord")
    }

    /// Reports the completion explicitly supplied by the simulated GPU.
    unsafe extern "C" fn event_query(event: *mut ffi::CUevent_st) -> i32 {
        let status = record("cuEventQuery");
        if status == ffi::SUCCESS && !STATE.with_borrow(|state| state.completed.contains(&event.addr())) {
            ffi::NOT_READY
        } else {
            status
        }
    }

    /// Records each retired completion event.
    unsafe extern "C" fn event_destroy(event: *mut ffi::CUevent_st) -> i32 {
        STATE.with_borrow_mut(|state| state.destroyed.push(event.addr()));
        record("cuEventDestroy")
    }

    /// Returns recorded device attributes through the actual C signature.
    unsafe extern "C" fn device_get_attribute(value: *mut i32, attribute: i32, device: i32) -> i32 {
        let result = record("cuDeviceGetAttribute");
        STATE.with_borrow_mut(|state| {
            state.device_attributes.push((attribute, device));
            unsafe {
                *value = match attribute {
                    ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => state.shared_memory[0],
                    ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => state.capability[0],
                    ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => state.capability[1],
                    ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => state.shared_memory[1],
                    #[cfg(feature = "cutile")]
                    ffi::DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED => 1,
                    #[cfg(feature = "cutile")]
                    ffi::DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED => i32::from(device != 3),
                    _ => -1,
                };
            }
        });
        result
    }

    /// Reads the current context from thread-local state.
    unsafe extern "C" fn context_get_current(context: *mut *mut ffi::CUctx_st) -> i32 {
        let result = record("cuCtxGetCurrent");
        STATE.with_borrow(|state| unsafe { *context = state.handles[0] as *mut ffi::CUctx_st });
        result
    }

    /// Returns the process-unique context identifier.
    unsafe extern "C" fn context_get_id(context: *mut ffi::CUctx_st, id: *mut u64) -> i32 {
        let result = record("cuCtxGetId");
        STATE.with_borrow_mut(|state| {
            state.inspected_contexts.push(context as usize);
            unsafe { *id = state.identity.0 };
        });
        result
    }

    /// Returns the device ordinal of the current context.
    unsafe extern "C" fn context_get_device(device: *mut i32) -> i32 {
        let result = record("cuCtxGetDevice");
        STATE.with_borrow(|state| unsafe { *device = state.identity.1 });
        result
    }

    /// Changes the current context only when the injected call succeeds.
    unsafe extern "C" fn context_set_current(context: *mut ffi::CUctx_st) -> i32 {
        let result = record("cuCtxSetCurrent");
        STATE.with_borrow_mut(|state| {
            state.selected_contexts.push(context as usize);
            if result == ffi::SUCCESS {
                state.handles[0] = context as usize;
            }
        });
        result
    }

    /// Records context-wide synchronization and its injected result.
    unsafe extern "C" fn context_synchronize() -> i32 {
        record("cuCtxSynchronize")
    }

    /// Returns the owning context of the test stream.
    unsafe extern "C" fn stream_get_context(stream: *mut ffi::CUstream_st, context: *mut *mut ffi::CUctx_st) -> i32 {
        let result = record("cuStreamGetCtx");
        STATE.with_borrow_mut(|state| {
            state.inspected_streams.push(stream as usize);
            unsafe { *context = state.handles[1] as *mut ffi::CUctx_st };
        });
        result
    }

    /// Returns the stream's capture status without changing it.
    unsafe extern "C" fn stream_is_capturing(stream: *mut ffi::CUstream_st, status: *mut i32) -> i32 {
        let result = record("cuStreamIsCapturing");
        STATE.with_borrow_mut(|state| {
            state.inspected_streams.push(stream as usize);
            unsafe { *status = state.capture_status };
        });
        result
    }

    /// Returns a kernel's static shared memory or local memory requirement.
    unsafe extern "C" fn function_get_attribute(value: *mut i32, attribute: i32, function: *mut ffi::CUfunc_st) -> i32 {
        let result = record("cuFuncGetAttribute");
        if STATE.with_borrow(|state| state.live_modules.is_empty()) {
            return 400;
        }
        STATE.with_borrow_mut(|state| {
            state.function_attribute_queries.push((attribute, function as usize));
            let reported = match attribute {
                ffi::FUNCTION_ATTRIBUTE_MAX_THREADS_PER_BLOCK => state.maximum_threads,
                ffi::FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES => state.shared_memory[2],
                ffi::FUNCTION_ATTRIBUTE_LOCAL_SIZE_BYTES => state.local_memory,
                ffi::FUNCTION_ATTRIBUTE_NUM_REGS => state.registers,
                ffi::FUNCTION_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET => state.explicit_cluster.into(),
                ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH => state.cluster[0],
                ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT => state.cluster[1],
                ffi::FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH => state.cluster[2],
                attribute => panic!("unexpected function attribute {attribute}"),
            };
            unsafe { *value = reported };
        });
        result
    }

    /// Records the configured function attribute and allowance.
    unsafe extern "C" fn function_set_attribute(function: *mut ffi::CUfunc_st, attribute: i32, value: i32) -> i32 {
        let result = record("cuFuncSetAttribute");
        if STATE.with_borrow(|state| state.live_modules.is_empty()) {
            return 400;
        }
        STATE.with_borrow_mut(|state| state.function_attributes.push((function as usize, attribute, value)));
        result
    }

    /// Records every argument and fills the descriptor with a recognizable byte.
    unsafe extern "C" fn tensor_map_encode_tiled(
        map: *mut ffi::CudaTensorMapDescriptor,
        element_format: u32,
        rank: u32,
        address: *mut c_void,
        dimensions: *const u64,
        strides: *const u64,
        tile: *const u32,
        element_strides: *const u32,
        interleave: u32,
        swizzle: u32,
        l2_promotion: u32,
        fill: u32,
    ) -> i32 {
        let result = record("cuTensorMapEncodeTiled");
        let scalars = [
            element_format.into(),
            rank.into(),
            address.addr() as u64,
            interleave.into(),
            swizzle.into(),
            l2_promotion.into(),
            fill.into(),
        ];

        // SAFETY: The caller supplies one entry per dimension, and one fewer for the strides, with an aligned output.
        unsafe {
            let rank = rank as usize;
            let widen =
                |values: *const u32| std::slice::from_raw_parts(values, rank).iter().map(|&v| v.into()).collect();
            let arrays = [
                std::slice::from_raw_parts(dimensions, rank).to_vec(),
                std::slice::from_raw_parts(strides, rank - 1).to_vec(),
                widen(tile),
                widen(element_strides),
            ];
            STATE.with_borrow_mut(|state| state.tensor_map = Some((scalars, arrays)));
            map.write(ffi::CudaTensorMapDescriptor([7; 16]));
        }
        result
    }

    /// Copies supplied PTX, cubin, or fatbin bytes before returning a configured module handle.
    ///
    /// The stub reads only the fixture's exact binary length or the NUL-terminated PTX prepared by the adapter.
    unsafe extern "C" fn module_load_data_ex(
        module: *mut *mut ffi::CUmod_st,
        image: *const c_void,
        option_count: u32,
        options: *mut u32,
        option_values: *mut *mut c_void,
    ) -> i32 {
        let result = record("cuModuleLoadDataEx");
        STATE.with_borrow_mut(|state| unsafe {
            state.image_address = image as usize;
            state.image = match state.image_length {
                Some(length) => std::slice::from_raw_parts(image.cast::<u8>(), length).to_vec(),
                None => CStr::from_ptr(image.cast()).to_bytes_with_nul().to_vec(),
            };
            state.load_options = (option_count, options as usize, option_values as usize);
            let handle = state.handles[2];
            *module = handle as *mut ffi::CUmod_st;

            if result == ffi::SUCCESS && handle != 0 && !state.live_modules.contains(&handle) {
                state.live_modules.push(handle);
            }
        });
        result
    }

    /// Records module ownership released by the driver adapter.
    unsafe extern "C" fn module_unload(module: *mut ffi::CUmod_st) -> i32 {
        let result = record("cuModuleUnload");
        STATE.with_borrow_mut(|state| {
            let handle = module as usize;
            state.unloaded_modules.push(handle);
            if let Some(position) = state.live_modules.iter().position(|&live| live == handle) {
                state.live_modules.swap_remove(position);
                result
            } else {
                400
            }
        })
    }

    /// Copies the NUL-terminated kernel symbol and returns the configured function handle.
    unsafe extern "C" fn module_get_function(
        function: *mut *mut ffi::CUfunc_st,
        module: *mut ffi::CUmod_st,
        name: *const c_char,
    ) -> i32 {
        let result = record("cuModuleGetFunction");
        let handle = module as usize;
        if !STATE.with_borrow(|state| state.live_modules.contains(&handle)) {
            return 400;
        }
        STATE.with_borrow_mut(|state| unsafe {
            state.inspected_modules.push(handle);
            state.symbol = CStr::from_ptr(name).to_bytes().to_vec();
            *function = state.handles[3] as *mut ffi::CUfunc_st;
        });
        result
    }

    /// Device address reserved for stream allocations outside the mock input and output ranges.
    const STREAM_SCRATCH: u64 = 0x100000;

    /// Supplies a private stream allocation to hold one or more input snapshots.
    unsafe extern "C" fn memory_allocate_async(pointer: *mut u64, bytes: usize, _: *mut ffi::CUstream_st) -> i32 {
        let status = record("cuMemAllocAsync");
        if status == ffi::SUCCESS {
            STATE.with_borrow_mut(|state| state.scratch_bytes = bytes);

            // SAFETY: The driver supplies a writable device pointer slot.
            unsafe { *pointer = STREAM_SCRATCH };
        }
        status
    }

    /// Checks that each snapshot starts at an aligned offset and fits in the stream allocation.
    unsafe extern "C" fn memory_copy_async(destination: u64, _: u64, bytes: usize, _: *mut ffi::CUstream_st) -> i32 {
        let Some(offset) = destination.checked_sub(STREAM_SCRATCH) else { return 1 };
        let capacity = STATE.with_borrow(|state| state.scratch_bytes);
        if !offset.is_multiple_of(256) || offset.checked_add(bytes as u64).is_none_or(|end| end > capacity as u64) {
            return 1;
        }
        record("cuMemcpyDtoDAsync")
    }

    /// Records the release of the synthetic allocation.
    unsafe extern "C" fn memory_free_async(pointer: u64, _: *mut ffi::CUstream_st) -> i32 {
        if pointer != STREAM_SCRATCH {
            return 1;
        }
        STATE.with_borrow_mut(|state| state.scratch_bytes = 0);
        record("cuMemFreeAsync")
    }

    /// Creates a graph compatible with the shared capture and replay fixture.
    unsafe extern "C" fn graph_create(graph: *mut *mut ffi::CUgraph_st, flags: u32) -> i32 {
        if flags != 0 {
            return 1;
        }

        // SAFETY: The driver supplies writable storage for the graph handle.
        unsafe { *graph = 81usize as *mut _ };
        record("cuGraphCreate")
    }

    /// A graph address distinct from both the ordinary stream allocation and the test arrays.
    const GRAPH_SCRATCH: u64 = 0x4000000;

    /// Checks that the graph starts with one private allocation on the kernel's device.
    unsafe extern "C" fn graph_add_allocation(
        node: *mut *mut ffi::CUgraphNode_st,
        graph: *mut ffi::CUgraph_st,
        dependencies: *const *mut ffi::CUgraphNode_st,
        count: usize,
        parameters: *mut ffi::CudaMemoryAllocationNodeParameters,
    ) -> i32 {
        // SAFETY: The driver supplies writable allocation parameters.
        let allocation = unsafe { &mut *parameters };

        if graph.addr() != 81
            || !dependencies.is_null()
            || count != 0
            || allocation.allocation_type != 1
            || allocation.handle_types != 0
            || allocation.location_type != 1
            || allocation.device != 2
            || !allocation.windows_security_attributes.is_null()
            || allocation.reserved != [0; 64]
            || !allocation.access_descriptors.is_null()
            || allocation.access_descriptor_count != 0
            || allocation.bytes != 2 << 20
        {
            return 1;
        }

        allocation.pointer = GRAPH_SCRATCH;

        // SAFETY: The driver supplies a writable output slot for the first node in the chain.
        unsafe { *node = ptr::without_provenance_mut(1) };
        record("cuGraphAddMemAllocNode")
    }

    /// Checks the chain and assigns consecutive handles so that updates must target the original nodes.
    unsafe extern "C" fn graph_add_copy(
        node: *mut *mut ffi::CUgraphNode_st,
        graph: *mut ffi::CUgraph_st,
        dependencies: *const *mut ffi::CUgraphNode_st,
        count: usize,
        copy: *const ffi::CudaMemoryCopy,
        context: *mut ffi::CUctx_st,
    ) -> i32 {
        if graph.addr() != 81 || count != 1 {
            return 1;
        }

        // SAFETY: Each copy depends on the allocation or the preceding kernel.
        unsafe {
            *node = ((*dependencies).addr() + 1) as *mut _;
            if context.addr() != 11 || !is_valid_copy(*node, &*copy) {
                return 1;
            }
        }
        record("cuGraphAddMemcpyNode")
    }

    /// Checks the dependency on the section's copy before recording its kernel arguments.
    unsafe extern "C" fn graph_add_kernel(
        node: *mut *mut ffi::CUgraphNode_st,
        graph: *mut ffi::CUgraph_st,
        dependencies: *const *mut ffi::CUgraphNode_st,
        count: usize,
        parameters: *const ffi::CudaKernelNodeParameters,
    ) -> i32 {
        if graph.addr() != 81 || count != 1 {
            return 1;
        }

        // SAFETY: The caller supplies a single dependency, writable output slot and live split-copy arguments.
        unsafe {
            *node = ((*dependencies).addr() + 1) as *mut _;
            if !is_valid_kernel(*node, &*parameters) {
                return 1;
            }
        }
        record("cuGraphAddKernelNode")
    }

    /// Checks that the free node depends on the final kernel and releases the graph's allocation.
    unsafe extern "C" fn graph_add_free(
        node: *mut *mut ffi::CUgraphNode_st,
        graph: *mut ffi::CUgraph_st,
        dependencies: *const *mut ffi::CUgraphNode_st,
        count: usize,
        pointer: u64,
    ) -> i32 {
        if graph.addr() != 81 || count != 1 || pointer != GRAPH_SCRATCH {
            return 1;
        }

        // SAFETY: The driver supplies one dependency and a writable output slot.
        unsafe {
            if (*dependencies).addr() != 9 {
                return 1;
            }
            *node = 10usize as *mut _;
        }
        record("cuGraphAddMemFreeNode")
    }

    /// Records a replacement source address for a live copy node.
    unsafe extern "C" fn graph_update_copy(
        executable: *mut ffi::CUgraphExec_st,
        node: *mut ffi::CUgraphNode_st,
        copy: *const ffi::CudaMemoryCopy,
        context: *mut ffi::CUctx_st,
    ) -> i32 {
        // SAFETY: The caller supplies a live copy descriptor through this call.
        if executable.addr() != 82 || context.addr() != 11 || !is_valid_copy(node, unsafe { &*copy }) {
            return 1;
        }
        record("cuGraphExecMemcpyNodeSetParams")
    }

    /// Records a replacement output address for a live kernel node.
    unsafe extern "C" fn graph_update_kernel(
        executable: *mut ffi::CUgraphExec_st,
        node: *mut ffi::CUgraphNode_st,
        parameters: *const ffi::CudaKernelNodeParameters,
    ) -> i32 {
        // SAFETY: The caller keeps the synthetic split-copy arguments live through update.
        if executable.addr() != 82 || !unsafe { is_valid_kernel(node, &*parameters) } {
            return 1;
        }
        record("cuGraphExecKernelNodeSetParams")
    }

    /// Checks a linear 2 MiB copy into the fixture's scratch allocation.
    fn is_valid_copy(node: *mut ffi::CUgraphNode_st, copy: &ffi::CudaMemoryCopy) -> bool {
        STATE.with_borrow_mut(|state| state.node_addresses.push((node.addr(), copy.source_device)));
        copy.source_memory_type == ffi::MEMORY_TYPE_DEVICE
            && copy.destination_memory_type == ffi::MEMORY_TYPE_DEVICE
            && copy.destination_device == GRAPH_SCRATCH
            && (copy.width_in_bytes, copy.height, copy.depth) == (2 << 20, 1, 1)
    }

    /// Checks the split-copy grid and reads the two live device pointer slots supplied by the fixture.
    unsafe fn is_valid_kernel(node: *mut ffi::CUgraphNode_st, launch: &ffi::CudaKernelNodeParameters) -> bool {
        // SAFETY: The split-copy fixture has 64-bit addresses in slots zero and three.
        let (input, output) =
            unsafe { (*(*launch.parameters).cast::<u64>(), *(*launch.parameters.add(3)).cast::<u64>()) };
        STATE.with_borrow_mut(|state| state.node_addresses.push((node.addr(), output)));
        launch.function.addr() == 33 && launch.grid == [256, 1, 1] && launch.block == [1; 3] && input == GRAPH_SCRATCH
    }

    /// Records every launch field without submitting GPU work.
    unsafe extern "C" fn launch_kernel(
        function: *mut ffi::CUfunc_st,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_memory_bytes: u32,
        stream: *mut ffi::CUstream_st,
        parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32 {
        let result = record("cuLaunchKernel");
        if STATE.with_borrow(|state| state.live_modules.is_empty() || state.handles[0] != state.handles[1]) {
            return 400;
        }

        if let Some((started, resume)) = STATE.with_borrow_mut(|state| state.pause_launch.take())
            && (started.send(()).is_err() || resume.recv_timeout(Duration::from_secs(5)).is_err())
        {
            return 701;
        }

        STATE.with_borrow_mut(|state| {
            if let Some(scalars) = &mut state.captured_scalars {
                // SAFETY: The graph fixture keeps its second argument, a 32-bit scalar, live through enqueue.
                scalars.push(unsafe { *(*parameters.add(1)).cast::<u32>() });
            }

            state.launch = Some((
                function as usize,
                [grid_x, grid_y, grid_z],
                [block_x, block_y, block_z],
                shared_memory_bytes,
                stream as usize,
                parameters as usize,
                extra as usize,
            ));
        });
        result
    }

    /// Supplies deterministic CUDA error names.
    unsafe extern "C" fn get_error_name(_error: i32, name: *mut *const c_char) -> i32 {
        unsafe { *name = c"CUDA_ERROR_TEST".as_ptr() };
        ffi::SUCCESS
    }

    /// Supplies deterministic CUDA error descriptions.
    unsafe extern "C" fn get_error_string(_error: i32, message: *mut *const c_char) -> i32 {
        unsafe { *message = c"injected test error".as_ptr() };
        ffi::SUCCESS
    }

    /// Prepares a validated copy frame without submitting work to a physical device.
    #[cfg(feature = "cutile")]
    fn prepare_copy(
        driver: &CudaDriver,
        kernel: &CudaLoadedKernel,
        artifact: &CudaKernelArtifact,
        launch: &CudaKernelLaunch<'_>,
    ) -> Result<(), Error> {
        launch.validate(artifact)?;
        let mut parameters = CudaLaunchParameters::new(artifact, launch)?;

        // SAFETY: The fixture inspects only the validated host frame and synthetic handles.
        unsafe {
            driver.prepare(kernel, artifact.launch_dimensions(), launch.stream().to_c_api().cast(), &mut parameters)
        }
    }

    /// Submits a sectioned copy on the fixture stream without ever dereferencing its device addresses.
    #[cfg(feature = "cutile")]
    fn launch_copy(
        driver: &CudaDriver,
        kernel: &CudaLoadedKernel,
        artifact: &CudaKernelArtifact,
        input: usize,
        output: usize,
    ) -> Result<(), Error> {
        let elements = artifact.launch_dimensions().grid()[0] * 1024;
        let launch = shifted_copy(elements.try_into().unwrap(), input, output);
        launch.validate(artifact)?;
        let mut parameters = CudaLaunchParameters::new(artifact, &launch)?;

        // SAFETY: All handles are synthetic and the mock driver only reads the validated host arguments.
        unsafe {
            driver.launch(kernel, artifact.launch_dimensions(), launch.stream().to_c_api().cast(), &mut parameters)
        }
    }

    #[test]
    fn test_cuda_driver_make_context_current() {
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(guard.restore_once(), Ok(()));
        assert_eq!(guard.restore_once(), Ok(()));
        drop(guard);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11]);

        // Selecting the current context requires no mutation or restoration.
        drop(driver.make_context_current(11usize as *mut ffi::CUctx_st).unwrap());
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11]);

        // A thread with no current context returns to that same unbound state.
        STATE.with_borrow_mut(|state| state.handles[0] = 0);
        drop(driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap());
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 0);
    }

    #[test]
    fn test_cuda_driver_make_context_current_failures() {
        let driver = test_driver();
        fail("cuCtxGetCurrent", [701]);
        assert!(matches!(
            driver.make_context_current(77usize as *mut ffi::CUctx_st),
            Err(Error::Driver { operation, .. })
                if operation == "cuCtxGetCurrent",
        ));

        fail("cuCtxSetCurrent", [702]);
        assert!(matches!(
            driver.make_context_current(77usize as *mut ffi::CUctx_st),
            Err(Error::Driver { operation, .. })
                if operation == "cuCtxSetCurrent",
        ));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
    }

    #[test]
    fn test_cuda_driver_current_context() {
        let driver = test_driver();
        assert_eq!(driver.current_context(), Ok(test_kernel().context()));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), ["cuCtxGetCurrent", "cuCtxGetId", "cuCtxGetDevice"]);
    }

    #[test]
    fn test_cuda_driver_current_context_failures() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 0);
        assert!(matches!(
            driver.current_context(),
            Err(Error::InvalidArgument { message, .. })
                if message == "the current CUDA context is a null pointer",
        ));

        STATE.with_borrow_mut(|state| {
            state.handles[0] = 11;
            state.identity.1 = -1;
        });
        assert!(matches!(
            driver.current_context(),
            Err(Error::Internal { message, .. })
                if message == "CUDA driver returned a negative current device ordinal",
        ));

        STATE.with_borrow_mut(|state| state.identity.1 = 2);
        fail("cuCtxGetCurrent", [701]);
        assert!(matches!(
            driver.current_context(),
            Err(Error::Driver { operation, code: 701, .. }) if operation == "cuCtxGetCurrent",
        ));
    }

    #[test]
    fn test_cuda_driver_context_for_stream() {
        let driver = test_driver();
        assert_eq!(unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) }, Ok(test_kernel().context));
        assert_eq!(STATE.with_borrow(|state| state.inspected_streams.clone()), [44, 44]);
        assert_eq!(STATE.with_borrow(|state| state.inspected_contexts.clone()), [11]);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuCtxGetCurrent", "cuStreamGetCtx", "cuStreamIsCapturing", "cuCtxGetId", "cuCtxGetDevice"],
        );
    }

    #[test]
    fn test_cuda_driver_context_for_stream_invalid_outputs() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 0);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the current CUDA context is a null pointer",
        ));

        STATE.with_borrow_mut(|state| {
            state.handles[0] = 11;
            state.handles[1] = 0;
        });
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Internal { message, .. })
                if message == "CUDA driver returned a null context for the CUDA stream",
        ));

        STATE.with_borrow_mut(|state| state.handles[1] = 12);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA stream does not belong to the current CUDA context",
        ));

        STATE.with_borrow_mut(|state| {
            state.handles[1] = 11;
            state.identity.1 = -1;
        });
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Internal { message, .. })
                if message == "CUDA driver returned a negative current device ordinal",
        ));
    }

    #[test]
    fn test_cuda_driver_context_for_stream_capture() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.capture_status = 1);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuCtxGetCurrent", "cuStreamGetCtx", "cuStreamIsCapturing"],
        );

        STATE.with_borrow_mut(|state| state.capture_status = 2);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
    }

    #[test]
    fn test_cuda_driver_context_for_stream_failures() {
        // A failure at any step must stop validation before the next driver call.
        let operations = ["cuCtxGetCurrent", "cuStreamGetCtx", "cuStreamIsCapturing", "cuCtxGetId", "cuCtxGetDevice"];
        for (index, &failed) in operations.iter().enumerate() {
            let driver = test_driver();
            fail(failed, [701]);

            // SAFETY: The stub owns stream 44 in the synthetic current context.
            assert!(matches!(
                unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
                Err(Error::Driver { operation, code: 701, .. }) if operation == failed,
            ));
            assert_eq!(calls(), &operations[..=index]);
        }
    }

    #[test]
    fn test_cuda_driver_device_compute_capability() {
        let driver = test_driver();
        assert_eq!(driver.device_compute_capability(2), CudaComputeCapability::new(9, 0));
        assert_eq!(STATE.with_borrow(|state| state.device_attributes.clone()), [(75, 2), (76, 2)]);

        STATE.with_borrow_mut(|state| state.capability = [0, 0]);
        assert!(matches!(
            driver.device_compute_capability(2),
            Err(Error::Internal { message, .. })
                if message == "CUDA driver returned invalid compute capability `0.0`",
        ));

        STATE.with_borrow_mut(|state| state.capability[0] = -1);
        assert!(matches!(
            driver.device_compute_capability(2),
            Err(Error::Internal { message, .. })
                if message == "CUDA driver returned negative compute capability component -1",
        ));

        fail("cuDeviceGetAttribute", [701]);
        assert!(matches!(
            driver.device_compute_capability(2),
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuDeviceGetAttribute",
        ));
    }

    #[test]
    fn test_cuda_driver_encode_tensor_map() {
        let driver = test_driver();
        let layout = CudaTensorMapLayout::new(CudaScalarType::BF16, [128, 64, 8], [256, 16_384], [64, 32, 1])
            .with_swizzle(CudaTensorMapSwizzle::Bytes128)
            .with_l2_promotion(CudaTensorMapL2Promotion::Bytes128)
            .with_fill(CudaTensorMapFill::NaN);
        assert_eq!(driver.encode_tensor_map(0x1000, &layout), Ok(ffi::CudaTensorMapDescriptor([7; 16])));
        assert_eq!(
            STATE.with_borrow(|state| state.tensor_map.clone()),
            Some(([9, 3, 0x1000, 0, 3, 2, 1], [vec![128, 64, 8], vec![256, 16_384], vec![64, 32, 1], vec![1; 3]])),
        );

        fail("cuTensorMapEncodeTiled", [801]);
        assert!(matches!(
            driver.encode_tensor_map(0x1000, &layout),
            Err(Error::Driver { operation, code: 801, .. }) if operation == "cuTensorMapEncodeTiled",
        ));

        // An invalid description never reaches the driver.
        assert!(matches!(
            driver.encode_tensor_map(0x1008, &layout),
            Err(Error::InvalidArgument { message, .. })
                if message == "a CUDA tensor map requires an array aligned to 16 bytes",
        ));
        assert_eq!(calls(), ["cuTensorMapEncodeTiled"; 2]);
    }

    #[test]
    fn test_cuda_driver_load_kernel() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));
        let kernel = unsafe { driver.load_kernel(test_kernel().context, &artifact) }.unwrap();

        assert_eq!(kernel.context, test_kernel().context);
        assert_eq!(kernel.module, test_kernel().module);
        assert_eq!(kernel.function, test_kernel().function);
        assert_eq!(kernel.artifact_bytes, artifact.bytes().len());
        assert_eq!(kernel.resources, CudaKernelResources::new(&artifact, 24, 1_024, 524_288, 1_024, None));
        assert_eq!(STATE.with_borrow(|state| state.image.clone()), artifact.bytes());
        assert_eq!(STATE.with_borrow(|state| state.symbol.clone()), artifact.symbol().as_bytes());
        assert_eq!(STATE.with_borrow(|state| state.load_options), (0, 0, 0));
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
        assert_eq!(STATE.with_borrow(|state| state.device_attributes.clone()), [(8, 2), (97, 2)]);
        assert_eq!(
            STATE.with_borrow(|state| state.function_attribute_queries.clone()),
            [3, 1, 11, 12, 13, 10, 4, 0].map(|attribute| (attribute, 33)),
        );
        assert_eq!(STATE.with_borrow(|state| state.inspected_modules.clone()), [22]);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            [
                "cuModuleLoadDataEx",
                "cuModuleGetFunction",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
                "cuDeviceGetAttribute",
                "cuDeviceGetAttribute",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
                "cuFuncGetAttribute",
            ],
        );

        // Requesting up to the default non-opt-in budget (i.e., `49152 - 1024 = 48128`) avoids `cuFuncSetAttribute`,
        // while exceeding that default limit configures the exact requested opt-in allowance.
        let at_default =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 48_128).unwrap());
        let kernel = unsafe { driver.load_kernel(test_kernel().context, &at_default) }.unwrap();
        assert_eq!(kernel.resources.launch_dimensions(), at_default.launch_dimensions());
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());

        let opt_in =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        let kernel = unsafe { driver.load_kernel(test_kernel().context, &opt_in) }.unwrap();
        assert_eq!(kernel.resources.launch_dimensions(), opt_in.launch_dimensions());
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), [(33, 8, 65_536)]);

        let excessive =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 97_281).unwrap());
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        let CudaKernelLoadError::NoModule(error) =
            unsafe { driver.load_kernel(test_kernel().context, &excessive) }.err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::InvalidArgument { message, .. }
                if message ==
                    "CUDA kernel `test_kernel` requests 97281 bytes of dynamic shared memory, exceeding the \
                     97280-byte limit on CUDA device 2",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_cluster() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| {
            state.image_length = Some(artifact.bytes().len());
            state.cluster = [2, 1, 1];
            state.explicit_cluster = true;
        });
        let kernel = unsafe { driver.load_kernel(test_kernel().context, &artifact) }.unwrap();
        assert_eq!(kernel.resources.required_cluster(), Some([2, 1, 1]));

        STATE.with_borrow_mut(|state| {
            state.unloaded_modules.clear();
            state.cluster = [0; 3];
        });
        assert!(matches!(
            unsafe { driver.load_kernel(test_kernel().context, &artifact) },
            Err(CudaKernelLoadError::NoModule(Error::InvalidArgument { message, .. }))
                if message ==
                    "CUDA kernel `test_kernel` must run in clusters but does not fix their shape. Set it with the PTX \
                     directive `.reqnctapercluster`",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);

        STATE.with_borrow_mut(|state| {
            state.unloaded_modules.clear();
            state.cluster = [-1, 1, 1];
        });
        assert!(matches!(
            unsafe { driver.load_kernel(test_kernel().context, &artifact) },
            Err(CudaKernelLoadError::NoModule(Error::Internal { message, .. }))
                if message == "CUDA driver returned negative function attribute -1",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_ptx() {
        let driver = test_driver();
        let ptx = indoc! {b"
            .version 8.0
            .target sm_90
            .address_size 64
            .visible .entry kernel() { ret; }
        "};
        let terminated = [ptx.as_slice(), &[0]].concat();

        for (bytes, borrows_directly) in [(ptx.to_vec(), false), (terminated.clone(), true)] {
            let artifact = CudaKernelArtifact::new(
                CudaArtifactFormat::Ptx,
                bytes.clone(),
                "kernel",
                "compute_90",
                CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
                CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
            )
            .unwrap();

            let kernel = unsafe { driver.load_kernel(test_kernel().context, &artifact) }.unwrap();
            assert_eq!(kernel.artifact_bytes(), ptx.len());
            assert_eq!(artifact.bytes(), bytes);
            assert_eq!(STATE.with_borrow(|state| state.image.clone()), terminated);
            assert_eq!(STATE.with_borrow(|state| state.symbol.clone()), b"kernel");
            if borrows_directly {
                assert_eq!(STATE.with_borrow(|state| state.image_address), artifact.bytes().as_ptr() as usize);
            }
        }
    }

    #[test]
    fn test_cuda_driver_load_kernel_fatbin() {
        let driver = test_driver();
        let bytes = test_fatbin(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Fatbin,
            bytes.clone(),
            "kernel",
            "sm_90",
            CudaKernelLaunchDimensions::from_1d(1, 32).unwrap(),
            CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
        )
        .unwrap();
        STATE.with_borrow_mut(|state| state.image_length = Some(bytes.len()));

        let kernel = unsafe { driver.load_kernel(test_kernel().context, &artifact) }.unwrap();
        assert_eq!(kernel.artifact_bytes(), bytes.len());
        assert_eq!(STATE.with_borrow(|state| state.image_address), artifact.bytes().as_ptr() as usize);
        assert_eq!(STATE.with_borrow(|state| state.image.clone()), bytes);
    }

    #[test]
    fn test_cuda_driver_load_kernel_null_handles() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| {
            state.image_length = Some(artifact.bytes().len());
            state.handles[2] = 0;
        });
        let CudaKernelLoadError::NoModule(error) =
            unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::Internal { message, .. }
                if message == "CUDA driver returned a null module after loading an artifact",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), ["cuModuleLoadDataEx"]);

        STATE.with_borrow_mut(|state| {
            state.handles[2] = 22;
            state.handles[3] = 0;
        });
        let CudaKernelLoadError::NoModule(error) =
            unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::Internal { message, .. }
                if message == "CUDA driver returned a null function after resolving a kernel symbol",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_failures() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new())
            .with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));

        fail("cuModuleLoadDataEx", [701]);
        assert!(matches!(
            unsafe { driver.load_kernel(test_kernel().context, &artifact) },
            Err(CudaKernelLoadError::NoModule(Error::Driver { operation, code: 701, .. }))
                if operation == "cuModuleLoadDataEx",
        ));
        assert_eq!(calls(), ["cuModuleLoadDataEx"]);

        // After loading, every failure must release the module once. Exercise both device attribute queries and request
        // enough shared memory to reach the opt-in configuration step.
        for (failed, results) in [
            ("cuModuleGetFunction", &[701][..]),
            ("cuFuncGetAttribute", &[701]),
            ("cuFuncGetAttribute", &[0, 701]),
            ("cuDeviceGetAttribute", &[701]),
            ("cuDeviceGetAttribute", &[0, 701]),
            ("cuFuncSetAttribute", &[701]),
        ] {
            STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
            fail(failed, results.iter().copied());
            assert!(matches!(
                unsafe { driver.load_kernel(test_kernel().context, &artifact) },
                Err(CudaKernelLoadError::NoModule(Error::Driver { operation, code: 701, .. })) if operation == failed,
            ));
            assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        }
    }

    #[test]
    fn test_cuda_driver_load_kernel_uncertain_unload() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));

        fail("cuModuleGetFunction", [701]);
        fail("cuModuleUnload", [702]);
        let CudaKernelLoadError::Uncertain(Error::Multiple { errors }) =
            unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
        else {
            panic!("missing load and rollback failures")
        };
        assert_eq!(errors.len(), 2);
        assert!(matches!(&errors[0], Error::Driver { operation, code: 701, .. } if operation == "cuModuleGetFunction"));
        assert!(matches!(&errors[1], Error::Driver { operation, code: 702, .. } if operation == "cuModuleUnload"));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_invalid_shared_memory_limits() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));

        for limits in [[49_152, 32_768, 1_024], [-1, 98_304, 1_024], [49_152, 98_304, -1]] {
            STATE.with_borrow_mut(|state| {
                state.unloaded_modules.clear();
                state.shared_memory = limits;
            });
            let CudaKernelLoadError::NoModule(error) =
                unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
            else {
                panic!("module was not released")
            };
            assert!(matches!(
                error,
                Error::Internal { message, .. }
                    if message == "CUDA driver returned inconsistent kernel shared memory limits",
            ));
            assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
            assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
        }

        // Static shared memory exceeding the device's opt-in per-block limit is rejected as an invalid argument.
        STATE.with_borrow_mut(|state| {
            state.unloaded_modules.clear();
            state.shared_memory = [512, 512, 1_024];
        });
        let CudaKernelLoadError::NoModule(error) =
            unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::InvalidArgument { message, .. }
                if message
                    == "CUDA kernel `test_kernel` requires 1024 bytes of static shared memory, exceeding the 512-byte \
                        limit on CUDA device 2",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_excessive_local_memory() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| {
            state.image_length = Some(artifact.bytes().len());
            state.local_memory = 524_289;
        });

        let CudaKernelLoadError::NoModule(error) =
            unsafe { driver.load_kernel(test_kernel().context, &artifact) }.err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::InvalidArgument { message, .. }
                if message
                    == "CUDA kernel `test_kernel` requires 524289 bytes of local memory per thread, exceeding the \
                        524288-byte limit of CUDA. For a cuTile kernel, use smaller tiles, \
                        `Options::with_pointer_loads` or `Options::with_worker_warps(Some(8))`",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_prepare() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();
        let right = shifted_copy(1 << 20, 0x1000000, 0x1000010);
        let distant = shifted_copy(1 << 20, 0x1000000, 0x1200000);

        // Copy-free sections need no stream resources. Unsupported graph allocation must stop before issuing any of the
        // ordinary stream commands that a real launch would use as a fallback.
        assert_eq!(prepare_copy(&driver, &kernel, artifact, &distant), Ok(()));
        assert!(calls().is_empty());
        fail("cuGraphAddMemAllocNode", [ffi::NOT_SUPPORTED]);
        assert_eq!(prepare_copy(&driver, &kernel, artifact, &right), Ok(()));
        assert!(calls().ends_with(&["cuGraphAddMemAllocNode", "cuGraphDestroy"]));

        // Upload the graph without executing it or waiting on the stream.
        assert_eq!(prepare_copy(&driver, &kernel, artifact, &right), Ok(()));
        let trace = calls();
        assert!(trace.ends_with(&["cuGraphInstantiateWithFlags", "cuGraphUpload", "cuEventRecord"]));
        for command in
            ["cuMemAllocAsync", "cuMemcpyDtoDAsync", "cuLaunchKernel", "cuGraphLaunch", "cuStreamSynchronize"]
        {
            assert!(!trace.contains(&command));
        }

        // The first launch can reverse direction while the upload is still pending.
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000), Ok(()));
        let mut expected = ["cuGraphExecMemcpyNodeSetParams", "cuGraphExecKernelNodeSetParams"].repeat(4);
        expected.extend(["cuGraphLaunch", "cuEventRecord"]);
        assert!(calls().ends_with(&expected));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_prepare_alternating_streams() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();
        let launch = shifted_copy(1 << 20, 0x1000000, 0x1000010);

        // Synchronize after each upload and launch. A new stream must not discard its idle peer's graph.
        for generation in 0..2 {
            set_stream(0, generation);
            assert_eq!(prepare_copy(&driver, &kernel, artifact, &launch), Ok(()));
            STATE.with_borrow_mut(|state| state.completed.push(state.next_event));
        }

        for generation in [0, 1, 0, 1] {
            set_stream(0, generation);
            assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010), Ok(()));
        }

        let trace = calls();
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphCreate").count(), 2);
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphUpload").count(), 2);
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphLaunch").count(), 4);
        assert!(!trace.contains(&"cuGraphExecDestroy"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphExecDestroy").count(), 2);
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_prepare_upload_failures() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();
        let launch = shifted_copy(1 << 20, 0x1000000, 0x1000010);

        // A failed upload can leave pending work, but retrying preparation cannot repeat kernel writes.
        fail("cuGraphUpload", [701]);
        assert!(matches!(
            prepare_copy(&driver, &kernel, artifact, &launch),
            Err(Error::Driver { operation, code: 701, .. }) if operation == "cuGraphUpload",
        ));
        assert!(calls().ends_with(&["cuGraphUpload", "cuEventRecord"]));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        assert_eq!(prepare_copy(&driver, &kernel, artifact, &launch), Ok(()));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphInstantiateWithFlags").count(), 1);

        // Even a completed earlier record cannot prove this last upload idle after recording fails.
        fail("cuEventRecord", [702]);
        assert!(matches!(
            prepare_copy(&driver, &kernel, artifact, &launch),
            Err(Error::Driver { operation, code: 702, .. }) if operation == "cuEventRecord",
        ));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        assert!(!calls().contains(&"cuGraphLaunch"));

        // SAFETY: The fixture owns the synthetic context and the kernel has no concurrent users.
        let outcome = unsafe { driver.unload_kernels(kernel.context(), &[&kernel]) };
        assert_eq!(outcome.into_error(), None);
        assert!(calls().contains(&"cuCtxSynchronize"));
    }

    #[test]
    fn test_cuda_driver_launch() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([2, 3, 4], [8, 4, 2], 65_536).unwrap();
        let launch = CudaKernelLaunch::new(test_stream(44), [7u32.into()]);
        let artifact = test_artifact(vec![launch.arguments()[0].r#type()]);
        let mut parameters = CudaLaunchParameters::new(&artifact, &launch).unwrap();

        assert_eq!(
            unsafe { driver.launch(&kernel, dimensions, 44usize as *mut ffi::CUstream_st, &mut parameters) },
            Ok(()),
        );
        assert_eq!(
            STATE.with_borrow(|state| state.launch),
            Some((33, [2, 3, 4], [8, 4, 2], 65_536, 44, parameters.as_mut_ptr() as usize, 0)),
        );
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuStreamGetId", "cuEventCreate", "cuLaunchKernel", "cuEventRecord"],
        );

        // A second launch can request less memory without lowering the shared function's configured allowance.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        assert_eq!(
            unsafe {
                driver.launch(
                    &kernel,
                    dimensions,
                    44usize as *mut ffi::CUstream_st,
                    &mut CudaLaunchParameters::default(),
                )
            },
            Ok(()),
        );
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_launch_shifted_copy() {
        let output = fixture_output_for(&split_copy(4097).verify().unwrap());
        let artifact = output.artifact();
        let launch = shifted_copy(4097, 96, 112);
        launch.validate(artifact).unwrap();
        let stream = unsafe { launch.stream().to_c_api() }.cast();
        let kernel = test_kernel();
        let driver = test_driver();

        let submit = || -> Result<_, Error> {
            let mut parameters = CudaLaunchParameters::new(artifact, &launch)?;
            assert_eq!(parameters.scratch_bytes(), 4097 * size_of::<i64>());

            // SAFETY: The synthetic function table only records the mock device and stream addresses.
            unsafe { driver.launch(&kernel, artifact.launch_dimensions(), stream, &mut parameters)? };
            Ok(parameters)
        };

        // A failed allocation owns nothing. A failed copy must release scratch without starting the kernel.
        fail("cuMemAllocAsync", [2]);
        assert!(matches!(submit(), Err(Error::Driver { operation, code: 2, .. }) if operation == "cuMemAllocAsync"));

        fail("cuMemcpyDtoDAsync", [701]);
        assert!(
            matches!(submit(), Err(Error::Driver { operation, code: 701, .. }) if operation == "cuMemcpyDtoDAsync"),
        );
        assert_eq!(
            calls(),
            [
                "cuStreamGetId",
                "cuEventCreate",
                "cuMemAllocAsync",
                "cuStreamGetId",
                "cuMemAllocAsync",
                "cuMemcpyDtoDAsync",
                "cuMemFreeAsync",
            ],
        );

        // CUDA must see the snapshot in place of the input and the caller's original output address.
        let mut parameters = submit().unwrap();

        // SAFETY: Both pointer slots are live host storage in the validated frame or the prepared copies.
        unsafe {
            let slots = parameters.as_mut_ptr();
            assert_eq!(*(*slots).cast::<u64>(), 0x100000);
            assert_eq!(*slots.add(3), launch.arguments()[3].parameter_pointer());
        }

        // Once the kernel has run, a release failure must retain the uncertain submission classification.
        fail("cuMemFreeAsync", [702]);
        assert!(matches!(submit(), Err(Error::Submission { cause })
            if matches!(*cause, Error::Driver { ref operation, code: 702, .. } if operation == "cuMemFreeAsync")));
        assert!(calls().ends_with(&["cuLaunchKernel", "cuEventRecord", "cuMemFreeAsync"]));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_launch_section_graph() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();

        // Reversing direction must replace all eight bindings, even with the first launch still pending.
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010), Ok(()));
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000), Ok(()));
        let addresses = STATE.with_borrow(|state| state.node_addresses.clone());
        assert_eq!(
            addresses,
            [
                (2, 0x1600000),
                (3, 0x1600010),
                (4, 0x1400000),
                (5, 0x1400010),
                (6, 0x1200000),
                (7, 0x1200010),
                (8, 0x1000000),
                (9, 0x1000010),
                (2, 0x1000010),
                (3, 0x1000000),
                (4, 0x1200010),
                (5, 0x1200000),
                (6, 0x1400010),
                (7, 0x1400000),
                (8, 0x1600010),
                (9, 0x1600000),
            ],
        );

        let trace = calls();
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphAddMemAllocNode").count(), 1);
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphAddMemFreeNode").count(), 1);
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphLaunch").count(), 2);
        assert!(!trace.contains(&"cuMemAllocAsync"));
        assert!(!trace.contains(&"cuMemFreeAsync"));
        assert!(trace.ends_with(&["cuGraphExecKernelNodeSetParams", "cuGraphLaunch", "cuEventRecord"]));

        // A recycled stream handle gets a separate executable while the old submission remains outstanding.
        set_stream(0, 1);
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010), Ok(()));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphCreate").count(), 2);
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        assert!(calls().ends_with(&["cuGraphExecDestroy", "cuGraphDestroy", "cuEventDestroy", "cuEventQuery"]));
        STATE.with_borrow_mut(|state| state.completed.push(2));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert!(calls().ends_with(&["cuGraphExecDestroy", "cuGraphDestroy", "cuEventDestroy"]));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_launch_section_graph_fallback() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();
        let mut commands = vec!["cuMemAllocAsync"];
        commands.extend(["cuMemcpyDtoDAsync", "cuLaunchKernel"].repeat(4));
        commands.extend(["cuEventRecord", "cuMemFreeAsync"]);

        // Unsupported graph memory must leave the arguments untouched for ordinary stream submission.
        fail("cuGraphAddMemAllocNode", [ffi::NOT_SUPPORTED]);
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000), Ok(()));
        assert!(calls().ends_with(&commands));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphDestroy").count(), 1);

        // A larger grid can share the same module. Keep the pending smaller graph for the next matching launch.
        let larger = artifact
            .with_launch_dimensions(artifact.launch_dimensions().with_grid([2048, 1, 1]).unwrap())
            .with_input_snapshots(&split_copy(1 << 21).verify().unwrap(), output.arguments())
            .unwrap();
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000), Ok(()));
        assert!(calls().ends_with(&["cuGraphLaunch", "cuEventRecord"]));
        assert_eq!(launch_copy(&driver, &kernel, &larger, 0x1000010, 0x1000000), Ok(()));
        assert!(calls().ends_with(&commands));
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000), Ok(()));
        assert!(calls().ends_with(&["cuGraphExecKernelNodeSetParams", "cuGraphLaunch", "cuEventRecord"]));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_launch_section_graph_failures() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();

        // A failed attribute query can report an earlier asynchronous error. Never mask it by launching directly.
        fail("cuPointerGetAttributes", [700]);
        assert!(matches!(
            launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010),
            Err(Error::Driver { operation, code: 700, .. }) if operation == "cuPointerGetAttributes",
        ));
        assert_eq!(calls().last(), Some(&"cuPointerGetAttributes"));

        // Failed construction leaves no executable. The next call builds the graph again.
        fail("cuGraphAddMemAllocNode", [2]);
        assert!(matches!(
            launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010),
            Err(Error::Driver { operation, code: 2, .. }) if operation == "cuGraphAddMemAllocNode",
        ));
        assert!(calls().ends_with(&["cuGraphAddMemAllocNode", "cuGraphDestroy"]));

        fail("cuGraphAddMemFreeNode", [701]);
        assert!(matches!(
            launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010),
            Err(Error::Driver { operation, code: 701, .. }) if operation == "cuGraphAddMemFreeNode",
        ));
        assert!(calls().ends_with(&["cuGraphAddMemFreeNode", "cuGraphDestroy"]));
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010), Ok(()));

        // Do not launch a partially updated graph or retry a launch that may have modified device memory.
        fail("cuGraphExecMemcpyNodeSetParams", [ffi::SUCCESS, 702]);
        assert!(matches!(
            launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010),
            Err(Error::Driver { operation, code: 702, .. }) if operation == "cuGraphExecMemcpyNodeSetParams",
        ));
        assert_eq!(calls().last(), Some(&"cuGraphExecMemcpyNodeSetParams"));

        fail("cuGraphExecKernelNodeSetParams", [ffi::SUCCESS, 704]);
        let failed = launch_copy(&driver, &kernel, artifact, 0x1000010, 0x1000000);
        assert!(matches!(
            failed,
            Err(Error::Driver { operation, code: 704, .. }) if operation == "cuGraphExecKernelNodeSetParams",
        ));
        assert_eq!(calls().last(), Some(&"cuGraphExecKernelNodeSetParams"));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphLaunch").count(), 1);

        // Retry with new addresses. Replace both the first section's successful update and the untouched final sections
        // from the original right shift.
        STATE.with_borrow_mut(|state| state.node_addresses.clear());
        assert_eq!(launch_copy(&driver, &kernel, artifact, 0x1600010, 0x1600000), Ok(()));
        assert_eq!(
            STATE.with_borrow(|state| state.node_addresses.clone()),
            [
                (2, 0x1600010),
                (3, 0x1600000),
                (4, 0x1800010),
                (5, 0x1800000),
                (6, 0x1a00010),
                (7, 0x1a00000),
                (8, 0x1c00010),
                (9, 0x1c00000),
            ],
        );
        assert!(calls().ends_with(&["cuGraphExecKernelNodeSetParams", "cuGraphLaunch", "cuEventRecord"]));

        // A launch error can indicate that the kernel already wrote to device memory.
        fail("cuGraphLaunch", [703]);
        assert!(matches!(
            launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010),
            Err(Error::Submission { cause })
                if matches!(*cause, Error::Driver { ref operation, code: 703, .. } if operation == "cuGraphLaunch"),
        ));
        let mut expected = ["cuGraphExecMemcpyNodeSetParams", "cuGraphExecKernelNodeSetParams"].repeat(4);
        expected.extend(["cuGraphLaunch", "cuEventRecord"]);
        assert!(calls().ends_with(&expected));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_launch_partial_submission() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let kernel = test_kernel();
        let driver = test_driver();

        // Without node updates, the first section may have written its result when the second copy fails.
        STATE.with_borrow_mut(|state| state.missing_node_updates = true);
        fail("cuMemcpyDtoDAsync", [ffi::SUCCESS, 701]);
        let result = launch_copy(&driver, &kernel, artifact, 0x1000000, 0x1000010);
        assert!(matches!(result, Err(Error::Submission { cause })
            if matches!(*cause, Error::Driver { ref operation, code: 701, .. } if operation == "cuMemcpyDtoDAsync")));
        assert_eq!(STATE.with_borrow(|state| state.launch.unwrap().1), [256, 1, 1]);
        assert!(calls().ends_with(&[
            "cuMemcpyDtoDAsync",
            "cuLaunchKernel",
            "cuMemcpyDtoDAsync",
            "cuEventRecord",
            "cuMemFreeAsync",
        ]));
    }

    #[test]
    fn test_cuda_driver_launch_independent_streams() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::from_1d(1, 1).unwrap();
        let (started, wait_for_start) = mpsc::channel();
        let (resume, wait_for_resume) = mpsc::channel();
        thread::scope(|scope| {
            let driver = &driver;
            let kernel = &kernel;
            let first = scope.spawn(move || {
                STATE.with_borrow_mut(|state| state.pause_launch = Some((started, wait_for_resume)));

                // SAFETY: Both threads use the same synthetic context and a kernel with no parameters.
                unsafe { driver.launch(kernel, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }
                    .unwrap();
                assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44)]);
            });

            wait_for_start.recv_timeout(Duration::from_secs(5)).unwrap();

            // A second enqueue on the same stream must wait until the first has recorded its completion event.
            {
                let state = kernel.state.try_lock().unwrap();
                let event = state.events.values().next().unwrap();
                assert!(matches!(event.try_lock(), Err(TryLockError::WouldBlock)));
            }

            // Assign a distinct event handle in this thread's stub. The first enqueue has not recorded its event, so
            // neither an idle check nor a second stream's admission may query or destroy it.
            STATE.with_borrow_mut(|state| state.next_event = 1);
            assert_eq!(driver.is_idle(kernel), Ok(false));

            // SAFETY: Only the current thread uses this second stream in the synthetic context.
            unsafe { driver.launch(kernel, dimensions, 55usize as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap();
            assert_eq!(calls(), ["cuStreamGetId", "cuEventCreate", "cuLaunchKernel", "cuEventRecord"]);
            assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(2, 55)]);

            resume.send(()).unwrap();
            first.join().unwrap();
        });
        STATE.with_borrow_mut(|state| state.completed.extend([1, 2]));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [1, 2]);
    }

    #[test]
    fn test_cuda_driver_launch_bounded_event_reclamation() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::from_1d(1, 1).unwrap();

        // Each stream after the first two polls two busy events.
        for stream in 10usize..22 {
            // SAFETY: Each stream belongs to the synthetic context. The kernel has no parameters.
            unsafe { driver.launch(&kernel, dimensions, stream as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap();
        }
        assert_eq!(calls().iter().filter(|&&call| call == "cuEventQuery").count(), 10 * 2);
        assert!(STATE.with_borrow(|state| state.destroyed.is_empty()));

        // Polling rotates through all twelve completed events even with six more streams joining the queue.
        STATE.with_borrow_mut(|state| state.completed.extend(1..=12));
        for stream in 22usize..28 {
            // SAFETY: As above, these are distinct streams in the same synthetic context.
            unsafe { driver.launch(&kernel, dimensions, stream as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap();
        }

        let mut destroyed = STATE.with_borrow(|state| state.destroyed.clone());
        destroyed.sort_unstable();
        assert_eq!(destroyed, (1..=12).collect::<Vec<_>>());

        STATE.with_borrow_mut(|state| state.completed.extend(13..=18));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert_eq!(STATE.with_borrow(|state| state.destroyed[12..].to_vec()), [13, 14, 15, 16, 17, 18]);
    }

    #[test]
    fn test_cuda_driver_launch_failures() {
        let driver = test_driver();
        let kernel = test_kernel();
        let stream = 44usize as *mut ffi::CUstream_st;
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 97_281).unwrap();

        assert!(matches!(
            unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) },
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel requests 97281 bytes of dynamic shared memory, exceeding its configured limit of \
                     97280 bytes",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), Vec::<&str>::new());

        // Stream identity and event creation failures precede kernel enqueue and leave the module idle.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        fail("cuStreamGetId", [700]);
        let error =
            unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap_err();
        assert!(matches!(error, Error::Driver { operation, code: 700, .. } if operation == "cuStreamGetId"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));

        fail("cuEventCreate", [701]);
        let error =
            unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap_err();
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuEventCreate"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));

        STATE.with_borrow_mut(|state| state.null_event = true);
        let error =
            unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap_err();
        assert!(matches!(
            error,
            Error::Internal { message, .. } if message == "CUDA driver returned a null completion event",
        ));
        STATE.with_borrow_mut(|state| state.null_event = false);

        // A failed `cuLaunchKernel` still records its stream event so completion remains observable.
        fail("cuLaunchKernel", [701]);
        let error =
            unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap_err();
        let Error::Submission { cause } = error else { panic!("missing submission failure") };
        assert!(matches!(*cause, Error::Driver { operation, code: 701, .. } if operation == "cuLaunchKernel"));
        assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44)]);
        assert_eq!(driver.is_idle(&kernel), Ok(false));

        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        unsafe { driver.unload_kernel(&kernel) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        assert!(!STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_launch_event_record_failure() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();

        fail("cuEventRecord", [701]);
        let error =
            unsafe { driver.launch(&kernel, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap_err();
        let Error::Submission { cause } = error else { panic!("missing submission failure") };
        assert!(matches!(*cause, Error::Driver { operation, code: 701, .. } if operation == "cuEventRecord"));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));

        // The first event cannot prove completion. The others must still retire as streams turn over.
        assert!(!calls().contains(&"cuEventQuery"));
        for stream in 55usize..63 {
            // SAFETY: Each synthetic stream belongs to the same live context.
            unsafe { driver.launch(&kernel, dimensions, stream as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap();
            STATE.with_borrow_mut(|state| state.completed.push(state.next_event));
        }
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [2, 3, 4, 5, 6, 7, 8]);

        // SAFETY: All borrows have ended and the synthetic context remains current.
        let outcome = unsafe { driver.unload_kernels(kernel.context(), &[&kernel]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert_eq!(outcome.into_error(), None);
        let mut destroyed = STATE.with_borrow(|state| state.destroyed.clone());
        destroyed.sort_unstable();
        assert_eq!(destroyed, (1..=9).collect::<Vec<_>>());
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        assert!(STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_launch_combined_failure() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();

        fail("cuLaunchKernel", [701]);
        fail("cuEventRecord", [700]);
        let error =
            unsafe { driver.launch(&kernel, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap_err();
        let Error::Submission { cause } = error else { panic!("missing submission failure") };
        let Error::Multiple { errors } = *cause else { panic!("missing driver errors") };
        assert!(matches!(
            errors.as_slice(),
            [Error::Driver { operation: launch, code: 701, .. }, Error::Driver { operation: record, code: 700, .. }]
                if launch == "cuLaunchKernel" && record == "cuEventRecord",
        ));

        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        let outcome = unsafe { driver.unload_kernels(kernel.context(), &[&kernel]) };
        assert_eq!(outcome.into_error(), None);
        assert!(STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_is_idle() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();

        for stream in [44usize, 55, 44] {
            unsafe { driver.launch(&kernel, dimensions, stream as *mut _, &mut CudaLaunchParameters::default()) }
                .unwrap();
        }
        assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44), (2, 55), (1, 44)]);

        STATE.with_borrow_mut(|state| state.completed.push(2));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [2]);

        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        unsafe { driver.unload_kernel(&kernel) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [2, 1]);
        assert!(!STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_is_idle_reused_stream_address() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        let stream = 44usize as *mut ffi::CUstream_st;

        unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap();
        STATE.with_borrow_mut(|state| state.stream_generation += 1);
        unsafe { driver.launch(&kernel, dimensions, stream, &mut CudaLaunchParameters::default()) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44), (2, 44)]);

        STATE.with_borrow_mut(|state| state.completed.push(2));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
    }

    #[test]
    fn test_cuda_driver_is_idle_query_and_destroy_failures() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        unsafe { driver.launch(&kernel, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();

        fail("cuEventQuery", [705]);
        assert!(matches!(
            driver.is_idle(&kernel),
            Err(Error::Driver { operation, code: 705, .. }) if operation == "cuEventQuery",
        ));

        STATE.with_borrow_mut(|state| state.completed.push(1));
        fail("cuEventDestroy", [706]);
        assert!(matches!(
            driver.is_idle(&kernel),
            Err(Error::Driver { operation, code: 706, .. }) if operation == "cuEventDestroy",
        ));
    }

    #[test]
    fn test_cuda_driver_unload_kernel() {
        let driver = test_driver();
        let idle = test_kernel();
        assert!(unsafe { driver.unload_kernel(&idle) }.is_ok());

        STATE.with_borrow_mut(|state| state.live_modules.push(22));
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        unsafe { driver.launch(&kernel, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();

        // Complete the work, leaving its event for the unload path to destroy.
        STATE.with_borrow_mut(|state| state.completed.push(1));
        fail("cuEventDestroy", [704]);
        let CudaUnloadError::Unloaded(error) = unsafe { driver.unload_kernel(&kernel) }.err().unwrap() else {
            panic!("expected Unloaded")
        };
        assert!(matches!(error, Error::Driver { operation, code: 704, .. } if operation == "cuEventDestroy"));

        STATE.with_borrow_mut(|state| state.live_modules.push(22));
        fail("cuModuleUnload", [702]);
        let CudaUnloadError::Uncertain(error) = unsafe { driver.unload_kernel(&test_kernel()) }.err().unwrap() else {
            panic!("expected Uncertain")
        };
        assert!(matches!(error, Error::Driver { operation, code: 702, .. } if operation == "cuModuleUnload"));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_driver_unload_kernel_section_graph_failure() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let kernel = test_kernel();
        let driver = test_driver();
        assert_eq!(launch_copy(&driver, &kernel, output.artifact(), 0x1000000, 0x1000010), Ok(()));
        STATE.with_borrow_mut(|state| state.completed.push(1));

        // Losing the executable handle to a failed destroy precludes unloading its module, even after a wait.
        fail("cuGraphExecDestroy", [700]);
        assert!(matches!(driver.is_idle(&kernel), Err(Error::Driver { operation, code: 700, .. })
            if operation == "cuGraphExecDestroy"));
        assert!(calls().ends_with(&["cuGraphExecDestroy", "cuEventDestroy"]));

        // SAFETY: The mock has completed its only submission and the test owns the kernel exclusively.
        assert!(matches!(unsafe { driver.unload_kernel(&kernel) },
            Err(CudaUnloadError::Uncertain(Error::Unavailable { message, .. }))
                if message == "a CUDA section graph may still reference the module"));
        assert!(!calls().contains(&"cuModuleUnload"));
    }

    #[test]
    fn test_cuda_driver_unload_kernels() {
        let driver = test_driver();
        let first = test_kernel_with_module(22);
        let second = test_kernel_with_module(23);

        // An empty batch touches no driver entry points.
        let empty = unsafe { driver.unload_kernels(first.context(), &[]) };
        assert!(!empty.retained());
        assert_eq!(empty.uncertain_unloads(), 0);
        assert_eq!(empty.into_error(), None);
        assert!(STATE.with_borrow(|state| state.calls.is_empty()));

        // When every module in the batch is proven idle, `cuCtxSynchronize` is skipped.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        unsafe { driver.launch(&first, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();
        STATE.with_borrow_mut(|state| {
            state.completed.push(1);
            state.calls.clear();
            state.handles[0] = 77;
        });

        let outcome = unsafe { driver.unload_kernels(first.context(), &[&first, &second]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert_eq!(outcome.into_error(), None);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            [
                "cuCtxGetCurrent",
                "cuCtxSetCurrent",
                "cuEventQuery",
                "cuEventDestroy",
                "cuModuleUnload",
                "cuModuleUnload",
                "cuCtxSetCurrent",
            ],
        );
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [11, 77]);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22, 23]);
    }

    #[test]
    fn test_cuda_driver_unload_kernels_synchronizes_once_when_busy() {
        let driver = test_driver();
        let first = test_kernel_with_module(22);
        let second = test_kernel_with_module(23);
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();

        unsafe { driver.launch(&first, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();
        unsafe { driver.launch(&second, dimensions, 55usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();

        STATE.with_borrow_mut(|state| {
            state.calls.clear();
            state.handles[0] = 77;
        });

        let outcome = unsafe { driver.unload_kernels(first.context(), &[&first, &second]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert_eq!(outcome.into_error(), None);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            [
                "cuCtxGetCurrent",
                "cuCtxSetCurrent",
                "cuEventQuery",
                "cuCtxSynchronize",
                "cuEventDestroy",
                "cuModuleUnload",
                "cuEventDestroy",
                "cuModuleUnload",
                "cuCtxSetCurrent",
            ],
        );
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [11, 77]);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22, 23]);
    }

    #[test]
    fn test_cuda_driver_unload_kernels_failures() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();
        let busy = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();

        unsafe { driver.launch(&busy, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();
        STATE.with_borrow_mut(|state| {
            state.calls.clear();
            state.handles[0] = 77;
        });

        // Context selection failure retains all modules without unloading.
        fail("cuCtxSetCurrent", [700]);
        let outcome = unsafe { driver.unload_kernels(busy.context(), &[&busy]) };
        assert!(outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert!(matches!(
            outcome.into_error(),
            Some(Error::Driver { operation, code: 700, .. }) if operation == "cuCtxSetCurrent",
        ));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);

        // Context synchronization failure retains all modules and restores the caller's previous context once.
        fail("cuCtxSynchronize", [701]);
        let outcome = unsafe { driver.unload_kernels(busy.context(), &[&busy]) };
        assert!(outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert!(matches!(
            outcome.into_error(),
            Some(Error::Driver { operation, code: 701, .. }) if operation == "cuCtxSynchronize",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), Vec::<usize>::new());
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);

        // An `is_idle` query error stops polling remaining modules, synchronizes once, and unloads the batch.
        let second = test_kernel_with_module(23);
        let current = driver.make_context_current(second.context().handle()).unwrap();
        unsafe { driver.launch(&second, dimensions, 55usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();
        current.finish().unwrap();
        STATE.with_borrow_mut(|state| state.calls.clear());

        fail("cuEventQuery", [705]);
        fail("cuEventDestroy", [0, 706]);
        let outcome = unsafe { driver.unload_kernels(busy.context(), &[&busy, &second]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        let Some(Error::Multiple { errors }) = outcome.into_error() else { panic!("missing query/destroy failures") };
        assert!(matches!(&errors[..], [Error::Driver { code: 705, .. }, Error::Driver { code: 706, .. }]));
        assert_eq!(STATE.with_borrow(|state| state.calls.iter().filter(|&&call| call == "cuEventQuery").count()), 1);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22, 23]);

        // Return unload and context restoration errors in order. Dropping the guard must not report them again.
        STATE.with_borrow_mut(|state| {
            state.live_modules.push(22);
            state.unloaded_modules.clear();
        });

        let third = test_kernel();
        let current = driver.make_context_current(third.context().handle()).unwrap();
        unsafe { driver.launch(&third, dimensions, 44usize as *mut _, &mut CudaLaunchParameters::default()) }.unwrap();
        current.finish().unwrap();
        STATE.with_borrow_mut(|state| state.selected_contexts.clear());

        fail("cuModuleUnload", [702]);
        fail("cuCtxSetCurrent", [0, 703, 704]);
        let outcome = unsafe { driver.unload_kernels(third.context(), &[&third]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 1);
        let Some(Error::Multiple { errors }) = outcome.into_error() else { panic!("missing combined failures") };
        assert!(matches!(
            &errors[..],
            [Error::Driver { code: 702, .. }, Error::Driver { code: 703, .. }, Error::Driver { code: 704, .. }],
        ));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [11, 77, 77]);
        assert!(Error::take_cleanup_errors().is_empty());
    }

    #[test]
    fn test_cuda_current_context_guard_finish() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();

        // A transient `cuCtxSetCurrent` failure restores the caller's context on the single retry while preserving the
        // initial driver error, which may report an earlier asynchronous device failure.
        let guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();
        fail("cuCtxSetCurrent", [701, 0]);
        assert!(matches!(
            guard.finish(),
            Err(Error::Driver { operation, code: 701, .. }) if operation == "cuCtxSetCurrent",
        ));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11, 11]);
        assert!(Error::take_cleanup_errors().is_empty());

        // A persistent restoration failure returns both diagnostics in order without recording a duplicate drop error.
        STATE.with_borrow_mut(|state| state.selected_contexts.clear());
        let guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();

        fail("cuCtxSetCurrent", [701, 704]);
        let Some(Error::Multiple { errors }) = guard.finish().err() else { panic!("missing combined restore errors") };
        assert!(matches!(
            &errors[..],
            [Error::Driver { operation: first, code: 701, .. }, Error::Driver { operation: second, code: 704, .. }]
                if first == "cuCtxSetCurrent" && second == "cuCtxSetCurrent",
        ));
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11, 11]);
        assert!(Error::take_cleanup_errors().is_empty());
    }

    #[test]
    fn test_cuda_current_context_guard_restore_retry() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();

        fail("cuCtxSetCurrent", [701, 0]);
        assert!(matches!(
            guard.restore_once(),
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuCtxSetCurrent",
        ));

        // The guard keeps its restoration obligation after a failure, so its drop restores the caller's context and a
        // successful retry records nothing.
        drop(guard);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11, 11]);
        assert!(Error::take_cleanup_errors().is_empty());
    }

    #[test]
    fn test_cuda_current_context_guard_drop_failure() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();

        fail("cuCtxSetCurrent", [9_701, 9_702]);
        assert!(matches!(
            guard.restore_once(),
            Err(Error::Driver { operation, code: 9_701, .. }) if operation == "cuCtxSetCurrent",
        ));

        // A drop restoration failure is recorded instead of panicking or retrying indefinitely.
        drop(guard);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11, 11]);
        assert!(matches!(
            Error::take_cleanup_errors().as_slice(),
            [Error::Driver { operation, code: 9_702, name, message, .. }]
                if operation == "cuCtxSetCurrent"
                    && name == "CUDA_ERROR_TEST"
                    && message == "injected test error",
        ));
    }
}
