//! CUDA context validation, kernel configuration, completion tracking, and module lifetime operations.
//!
//! [`CudaDriver`] validates a borrowed stream against the current context and loads a [`CudaLoadedKernel`] for the
//! [launcher](crate::CudaKernelLauncher) or a [graph](crate::CudaKernelGraph). The launcher records one completion
//! event per kernel and stream. A cache entry can retire once its host borrows end and all recorded events complete.
//! If recording fails, explicit cleanup synchronizes the context before unloading. Graphs retain their own modules
//! and wait on their capture stream instead.

// TODO(eaplatanios): Review this.

use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex, PoisonError};

use crate::{
    CudaArtifactFormat, CudaComputeCapability, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaVersion, Error, ffi,
};

// TODO(eaplatanios): Review this module.

/// Failure classification when unloading an idle module in its current context, distinguishing an uncertain
/// `cuModuleUnload` call whose handle CUDA forbids using again from event cleanup failures paired with a confirmed
/// `cuModuleUnload`.
#[derive(Debug)]
pub(super) enum CudaUnloadError {
    /// `cuModuleUnload` failed and driver ownership of the module handle is uncertain.
    Uncertain(Error),

    /// Completion event destruction failed, while `cuModuleUnload` succeeded and released the module.
    Unloaded(Error),
}

/// Failure classification when loading and configuring a kernel module, distinguishing failures where no module
/// remains from failures whose rollback `cuModuleUnload` left driver ownership uncertain.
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

    /// Number of `cuModuleUnload` calls that failed with uncertain driver ownership.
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

    /// Returns the number of `cuModuleUnload` calls whose effect on device memory was uncertain.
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

    /// Dynamic shared memory configured when loading the function.
    configured_dynamic_shared_memory_bytes: u32,

    /// Completion event state from each stream on which this module has launched.
    state: Mutex<CudaLoadedKernelState>,
}

impl CudaLoadedKernel {
    /// Transfers ownership of a fully configured module to its caller.
    pub(super) fn new(
        context: CudaContext,
        module: *mut ffi::CUmod_st,
        function: *mut ffi::CUfunc_st,
        artifact_bytes: usize,
        configured_dynamic_shared_memory_bytes: u32,
    ) -> Self {
        Self {
            context,
            module,
            function,
            artifact_bytes,
            configured_dynamic_shared_memory_bytes,
            state: Mutex::default(),
        }
    }

    /// Returns the context that owns the module.
    pub(super) fn context(&self) -> CudaContext {
        self.context
    }

    /// Returns the native module handle.
    #[cfg(test)]
    pub(super) fn module(&self) -> *mut ffi::CUmod_st {
        self.module
    }

    /// Returns the number of artifact bytes charged to the cache.
    pub(super) fn artifact_bytes(&self) -> usize {
        self.artifact_bytes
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
/// every referenced context and stream alive, keep argument storage valid through launch submission, and make the
/// stream's owning context current for load and launch. Context-wide synchronization and module unloading require that
/// no stream in the affected context is being captured. Implementations must preserve the caller's current context on
/// success.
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

    /// Loads an image and configures its function in the supplied current context.
    fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError>;

    /// Enqueues a configured kernel and records completion on the same stream.
    ///
    /// # Safety
    ///
    /// The kernel signature must match the arguments behind `parameters`, and the stream and its context must remain
    /// live. The caller must retain argument storage through submission and device buffers through GPU completion.
    unsafe fn launch_kernel(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: *mut *mut c_void,
    ) -> Result<(), Error>;

    /// Returns whether every stream has completed this module's submissions in its current context. A subsequent host
    /// submission invalidates a previous idle result. This query does not request device synchronization.
    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error>;

    /// Unloads an idle module whose owning context is currently bound on the calling thread.
    ///
    /// # Safety
    ///
    /// The module and its current context must remain live. The caller must have exclusive use of the module,
    /// every GPU submission of the module must have completed, and no stream in the context may be capturing a
    /// CUDA graph.
    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel) -> Result<(), CudaUnloadError>;

    /// Activates `context` once, synchronizes `context` at most once when any module in `kernels` is not yet proven
    /// idle, unloads every module in `kernels`, and restores the previous context once.
    ///
    /// # Safety
    ///
    /// Every module in `kernels` must belong to `context`, which must remain live. The caller must have exclusive
    /// use of those modules and exclude stream capture across `context` when `kernels` is non-empty. Submissions
    /// using unrelated modules may extend the synchronization wait but cannot reuse these private handles.
    unsafe fn unload_kernels(&self, context: CudaContext, kernels: &[&CudaLoadedKernel]) -> CudaBatchUnloadOutcome;
}

/// Typed adapter for a retained CUDA Driver API table.
pub(super) struct CudaDriver {
    /// Function table whose library remains loaded for every driver operation.
    api: ffi::Api,
}

impl CudaDriver {
    /// Loads the driver at the minimum CUDA version requested by the integration.
    pub(super) fn load(cuda_version: CudaVersion) -> Result<Self, Error> {
        Ok(Self { api: ffi::Api::load(cuda_version)? })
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

    /// Submits exactly one prepared command. Leave diagnostics and completion tracking to the caller so the
    /// same primitive can run between the beginning and end of stream capture without allocating an event.
    ///
    /// # Safety
    ///
    /// The kernel and stream must belong to the current context. The caller must validate launch resources,
    /// uphold the parameter ABI, and retain the host parameter storage through this call. Keep the module and
    /// device allocations alive through GPU completion or, during capture, until the graph is destroyed.
    pub(super) unsafe fn submit(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: The caller guarantees the kernel, stream, dimensions and argument storage contracts above.
        unsafe {
            (self.api.launch_kernel())(
                kernel.function,
                dimensions.grid()[0],
                dimensions.grid()[1],
                dimensions.grid()[2],
                dimensions.block()[0],
                dimensions.block()[1],
                dimensions.block()[2],
                dimensions.dynamic_shared_memory_bytes(),
                stream,
                parameters,
                std::ptr::null_mut(),
            )
        }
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

    fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError> {
        let owned_ptx;
        let image = match artifact.format() {
            CudaArtifactFormat::Cubin => artifact.bytes().as_ptr().cast(),
            CudaArtifactFormat::Ptx => {
                if artifact.bytes().ends_with(&[0]) {
                    CStr::from_bytes_with_nul(artifact.bytes()).unwrap().as_ptr().cast()
                } else {
                    owned_ptx = CString::new(artifact.bytes()).unwrap();
                    owned_ptx.as_ptr().cast()
                }
            }
            CudaArtifactFormat::Fatbin => artifact.bytes().as_ptr().cast(),
        };
        let mut module = std::ptr::null_mut();
        // SAFETY: `context` is bound on the calling thread, `image` points to a validated cubin, fatbin, or
        // NUL-terminated PTX buffer that outlives this call, and zero JIT options are passed.
        self.api
            .validate_status(
                unsafe {
                    (self.api.module_load_data_ex())(&mut module, image, 0, std::ptr::null_mut(), std::ptr::null_mut())
                },
                "cuModuleLoadDataEx",
            )
            .map_err(CudaKernelLoadError::NoModule)?;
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
            let mut static_shared_memory_bytes = 0;
            // SAFETY: `function` is a non-null function handle from `module` and `&mut static_shared_memory_bytes` is
            // a valid output pointer.
            self.api.validate_status(
                unsafe {
                    (self.api.function_get_attribute())(
                        &mut static_shared_memory_bytes,
                        ffi::FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES,
                        function,
                    )
                },
                "cuFuncGetAttribute",
            )?;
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
                    (self.api.device_get_attribute())(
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
                    "CUDA kernel `{}` requires {static_shared_memory_bytes} bytes of static shared memory, exceeding \
                     the {opt_in_shared_memory_limit}-byte limit on CUDA device {}",
                    artifact.symbol(),
                    context.device,
                )));
            }
            let requested = artifact.launch_dimensions().dynamic_shared_memory_bytes();
            let maximum_dynamic_shared_memory_bytes = (opt_in_shared_memory_limit - static_shared_memory_bytes) as u32;
            if requested > maximum_dynamic_shared_memory_bytes {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` requests {requested} bytes of dynamic shared memory, exceeding the \
                     {maximum_dynamic_shared_memory_bytes}-byte limit on CUDA device {}",
                    artifact.symbol(),
                    context.device,
                )));
            }
            // Opt into larger per-block shared memory only when the combined static and dynamic allocation exceeds
            // the device's default per-block limit. Leaving ordinary functions unconfigured preserves default SM
            // L1 and shared memory partitioning and avoids breaking cluster-configured cubins.
            if requested > 0
                && i64::from(static_shared_memory_bytes) + i64::from(requested) > i64::from(default_shared_memory_limit)
            {
                // SAFETY: `function` is valid in the current context and `requested` was validated within the device's
                // opt-in dynamic shared memory ceiling, which fits in `i32`.
                self.api.validate_status(
                    unsafe {
                        (self.api.function_set_attribute())(
                            function,
                            ffi::FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            requested as i32,
                        )
                    },
                    "cuFuncSetAttribute",
                )?;
            }
            Ok(requested)
        });
        let configured_dynamic_shared_memory_bytes = match function_result {
            Ok(bytes) => bytes,
            Err(error) => {
                // SAFETY: `module` has never been published or launched and its load context is still current.
                return Err(
                    match self.api.validate_status(unsafe { (self.api.module_unload())(module) }, "cuModuleUnload") {
                        Ok(()) => CudaKernelLoadError::NoModule(error),
                        Err(cleanup) => CudaKernelLoadError::Uncertain(Error::combine(vec![error, cleanup]).unwrap()),
                    },
                );
            }
        };
        Ok(CudaLoadedKernel::new(
            context,
            module,
            function,
            artifact.image().len(),
            configured_dynamic_shared_memory_bytes,
        ))
    }

    unsafe fn launch_kernel(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: *mut *mut c_void,
    ) -> Result<(), Error> {
        if dimensions.dynamic_shared_memory_bytes() > kernel.configured_dynamic_shared_memory_bytes {
            return Err(Error::invalid_argument(format!(
                "CUDA kernel requests {} bytes of dynamic shared memory, exceeding its configured limit of {} bytes",
                dimensions.dynamic_shared_memory_bytes(),
                kernel.configured_dynamic_shared_memory_bytes,
            )));
        }
        // SAFETY: The caller guarantees `stream` is live in the current context.
        let stream_id = unsafe { self.stream_id(stream)? };
        let event = kernel.state.lock().unwrap_or_else(PoisonError::into_inner).event(&self.api, stream_id)?;
        // Hold this stream's lock across enqueue and record. Another stream can submit to the same kernel while
        // a driver call blocks. Our event borrow excludes reclamation even before the first record.
        let event = event.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: `kernel.function` belongs to the current context, `stream` is validated and non-capturing, and the
        // caller upholds the kernel ABI and parameter buffer validity contracts through launch submission.
        let status = unsafe { self.submit(kernel, dimensions, stream, parameters) };
        let launch = self.api.validate_status(status, "cuLaunchKernel");

        // `cuLaunchKernel` can report an earlier asynchronous error. Record the stream even on failure so the event
        // covers any work this call may have enqueued as well as previous launches of this module on the stream.
        // SAFETY: The event belongs to the stream's current context and cannot be reclaimed while borrowed.
        let status = unsafe { (self.api.event_record())(event.handle, stream) };
        if let Err(error) = self.api.validate_status(status, "cuEventRecord") {
            // Reclamation skips borrowed events without taking their locks.
            kernel.state.lock().unwrap_or_else(PoisonError::into_inner).completion_unknown = true;
            return Err(Error::submission(match launch {
                Ok(()) => error,
                Err(launch_error) => Error::Multiple { errors: vec![launch_error, error] },
            }));
        }
        launch.map_err(Error::submission)
    }

    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error> {
        let mut state = kernel.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.completion_unknown {
            return Ok(false);
        }
        let count = state.events.len();
        state.reclaim_completed(&self.api, count)?;
        Ok(state.events.is_empty())
    }

    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel) -> Result<(), CudaUnloadError> {
        let mut failures = Vec::new();
        let mut state = kernel.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.streams.clear();
        for (_, event) in state.events.drain() {
            // Exclusive use of the module also ends every host borrow of its completion events.
            let event = Arc::into_inner(event).unwrap().into_inner().unwrap_or_else(PoisonError::into_inner);
            // SAFETY: Each drained event belongs to the current context and is destroyed at most once.
            let status = unsafe { (self.api.event_destroy())(event.handle) };
            failures.extend(self.api.validate_status(status, "cuEventDestroy").err());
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
            // SAFETY: The caller excludes use of these modules and capture in the current context. Every kernel
            // was proven idle or synchronized above.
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

    /// Whether event recording failed after submission became possible, requiring context synchronization on cleanup.
    completion_unknown: bool,
}

impl CudaLoadedKernelState {
    /// Borrows the completion event for one submission, creating it before enqueue if needed.
    fn event(&mut self, api: &ffi::Api, stream_id: u64) -> Result<Arc<Mutex<CudaCompletionEvent>>, Error> {
        if let Some(event) = self.events.get(&stream_id) {
            return Ok(event.clone());
        }
        // Check two earlier streams per new one so even a backlog of completed events shrinks as streams turn over.
        // Only eviction and cleanup require a full sweep.
        self.reclaim_completed(api, 2)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: The owning context is current and `&mut handle` is a valid output pointer.
        let status = unsafe { (api.event_create())(&mut handle, ffi::EVENT_DISABLE_TIMING) };
        api.validate_status(status, "cuEventCreate")?;
        if handle.is_null() {
            return Err(Error::internal("CUDA driver returned a null completion event"));
        }
        let event = Arc::new(Mutex::new(CudaCompletionEvent { handle }));
        self.events.insert(stream_id, event.clone());
        self.streams.push_back(stream_id);
        Ok(event)
    }

    /// Polls up to `count` streams in rotation. A pending submission or failed query leaves its event in the queue.
    fn reclaim_completed(&mut self, api: &ffi::Api, count: usize) -> Result<(), Error> {
        let mut errors = Vec::new();
        for _ in 0..count.min(self.streams.len()) {
            let stream_id = self.streams.pop_front().unwrap();
            // The map lock prevents new borrows. An existing borrow spans the owning stream's enqueue and record,
            // so its event could still describe the previous launch or have no record yet.
            if let Some(event) = Arc::get_mut(self.events.get_mut(&stream_id).unwrap()) {
                let handle = event.get_mut().unwrap_or_else(PoisonError::into_inner).handle;
                // SAFETY: The event is live in the current context and no submission can change its record.
                let status = unsafe { (api.event_query())(handle) };
                if status == ffi::SUCCESS {
                    self.events.remove(&stream_id);
                    // SAFETY: The event is complete and exclusively owned. Retire it even if destruction fails.
                    let status = unsafe { (api.event_destroy())(handle) };
                    errors.extend(api.validate_status(status, "cuEventDestroy").err());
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
}

/// An event owned by one loaded kernel and recorded only on its associated stream.
#[derive(Debug)]
struct CudaCompletionEvent {
    /// CUDA event released only by the kernel's driver after all host borrows end.
    handle: *mut ffi::CUevent_st,
}

// SAFETY: CUDA permits event operations from different host threads. The owning context is current on each thread,
// and a mutex serializes submissions that share this event.
unsafe impl Send for CudaCompletionEvent {}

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

    /// Restores the previous context, retrying once on failure while preserving every reported error, and consumes
    /// the guard without repeating a persistent failure on drop.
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
    use std::ffi::c_char;
    use std::sync::TryLockError;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::CudaKernelAbi;
    use crate::tests::{CLEANUP_ERROR_TEST_LOCK, test_artifact, test_fatbin};

    use super::*;

    /// Thread-local CUDA state used to exercise the real adapter through its function table.
    struct TestDriverState {
        /// Entry points called in order.
        calls: Vec<&'static str>,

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
                results: HashMap::new(),
                handles: [11, 11, 22, 33],
                identity: (123, 2),
                capture_status: 0,
                capability: [9, 0],
                shared_memory: [49_152, 98_304, 1_024],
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
    fn test_driver() -> CudaDriver {
        STATE.with_borrow_mut(|state| *state = TestDriverState::default());
        CudaDriver { api: ffi::tests::stub_api(get_error_name, get_error_string) }
    }

    /// Configures the graph fixture for the shared synthetic SM 100 cubin with a device pointer and a `u32` scalar.
    pub(crate) fn graph_driver(image_length: usize) -> CudaDriver {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| {
            state.image_length = Some(image_length);
            state.capability = [10, 0];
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

    /// Negotiates each test entry point with its actual CUDA function type.
    pub(crate) unsafe extern "C" fn resolve(
        name: *const c_char,
        function: *mut *mut c_void,
        version: i32,
        flags: u64,
        status: *mut i32,
    ) -> i32 {
        if version != 12_000 || flags != 0 {
            return 1;
        }
        // SAFETY: The bootstrap resolver supplies a NUL-terminated name.
        let pointer = match unsafe { CStr::from_ptr(name) }.to_bytes() {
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
            b"cuModuleLoadDataEx" => module_load_data_ex as ffi::CuModuleLoadDataEx as *mut c_void,
            b"cuModuleUnload" => module_unload as ffi::CuModuleUnload as *mut c_void,
            b"cuModuleGetFunction" => module_get_function as ffi::CuModuleGetFunction as *mut c_void,
            b"cuLaunchKernel" => launch_kernel as ffi::CuLaunchKernel as *mut c_void,
            name => match crate::graphs::tests::resolve(name) {
                Some(pointer) => pointer,
                None => return 1,
            },
        };
        // SAFETY: The bootstrap resolver supplies both output slots and the signatures above match the symbols.
        unsafe {
            *function = pointer;
            *status = 0;
        }
        ffi::SUCCESS
    }

    /// Returns a configured borrowed kernel without invoking a module load.
    fn test_kernel() -> CudaLoadedKernel {
        test_kernel_with_module(22)
    }

    /// Returns a configured borrowed kernel with an explicit module handle.
    fn test_kernel_with_module(module: usize) -> CudaLoadedKernel {
        CudaLoadedKernel::new(
            CudaContext::new(11usize as *mut _, 123, 2),
            module as *mut _,
            33usize as *mut _,
            64,
            97_280,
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

    /// Returns a kernel's static shared memory requirement.
    unsafe extern "C" fn function_get_attribute(value: *mut i32, attribute: i32, function: *mut ffi::CUfunc_st) -> i32 {
        let result = record("cuFuncGetAttribute");
        if STATE.with_borrow(|state| state.live_modules.is_empty()) {
            return 400;
        }
        STATE.with_borrow_mut(|state| {
            state.function_attribute_queries.push((attribute, function as usize));
            unsafe { *value = state.shared_memory[2] };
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

    /// Copies supplied PTX, cubin, or fatbin bytes before returning a configured module handle.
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
                // SAFETY: The graph fixture submits two parameters and keeps the second `u32` alive through enqueue.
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
        let driver = test_driver();
        // Every driver error is propagated without proceeding to later context or cache operations.
        fail("cuCtxGetCurrent", [701]);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuCtxGetCurrent",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.last().copied()), Some("cuCtxGetCurrent"));
        fail("cuStreamGetCtx", [701]);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuStreamGetCtx",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.last().copied()), Some("cuStreamGetCtx"));
        fail("cuStreamIsCapturing", [701]);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuStreamIsCapturing",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.last().copied()), Some("cuStreamIsCapturing"));
        fail("cuCtxGetId", [701]);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuCtxGetId",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.last().copied()), Some("cuCtxGetId"));
        fail("cuCtxGetDevice", [701]);
        assert!(matches!(
            unsafe { driver.context_for_stream(44usize as *mut ffi::CUstream_st) },
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuCtxGetDevice",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.last().copied()), Some("cuCtxGetDevice"));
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
    fn test_cuda_driver_load_kernel() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));
        let kernel = driver.load_kernel(test_kernel().context, &artifact).unwrap();
        assert_eq!(kernel.context, test_kernel().context);
        assert_eq!(kernel.module, test_kernel().module);
        assert_eq!(kernel.function, test_kernel().function);
        assert_eq!(kernel.artifact_bytes, artifact.bytes().len());
        assert_eq!(kernel.configured_dynamic_shared_memory_bytes, 128);
        assert_eq!(STATE.with_borrow(|state| state.image.clone()), artifact.bytes());
        assert_eq!(STATE.with_borrow(|state| state.symbol.clone()), artifact.symbol().as_bytes());
        assert_eq!(STATE.with_borrow(|state| state.load_options), (0, 0, 0));
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
        assert_eq!(STATE.with_borrow(|state| state.device_attributes.clone()), [(8, 2), (97, 2)]);
        assert_eq!(STATE.with_borrow(|state| state.function_attribute_queries.clone()), [(1, 33)]);
        assert_eq!(STATE.with_borrow(|state| state.inspected_modules.clone()), [22]);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            [
                "cuModuleLoadDataEx",
                "cuModuleGetFunction",
                "cuFuncGetAttribute",
                "cuDeviceGetAttribute",
                "cuDeviceGetAttribute",
            ],
        );

        // Requesting up to the default non-opt-in budget (i.e., `49152 - 1024 = 48128`) avoids `cuFuncSetAttribute`,
        // while exceeding that default limit configures the exact requested opt-in allowance.
        let at_default =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 48_128).unwrap());
        let kernel = driver.load_kernel(test_kernel().context, &at_default).unwrap();
        assert_eq!(kernel.configured_dynamic_shared_memory_bytes, 48_128);
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());

        let opt_in =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        let kernel = driver.load_kernel(test_kernel().context, &opt_in).unwrap();
        assert_eq!(kernel.configured_dynamic_shared_memory_bytes, 65_536);
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), [(33, 8, 65_536)]);

        let excessive =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 97_281).unwrap());
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &excessive).err().unwrap()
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
            let kernel = driver.load_kernel(test_kernel().context, &artifact).unwrap();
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
        let kernel = driver.load_kernel(test_kernel().context, &artifact).unwrap();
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
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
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
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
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
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));
        fail("cuModuleLoadDataEx", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuModuleLoadDataEx"));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), Vec::<usize>::new());

        // Once a module exists, every subsequent configuration failure must release it.
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        fail("cuModuleGetFunction", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::Driver { operation, code: 701, .. }
                if operation == "cuModuleGetFunction",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        fail("cuFuncGetAttribute", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuFuncGetAttribute"));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        fail("cuDeviceGetAttribute", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::Driver { operation, code: 701, .. }
                if operation == "cuDeviceGetAttribute",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        fail("cuDeviceGetAttribute", [0, 701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(
            error,
            Error::Driver { operation, code: 701, .. }
                if operation == "cuDeviceGetAttribute",
        ));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        STATE.with_borrow_mut(|state| state.unloaded_modules.clear());
        let opt_in =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        fail("cuFuncSetAttribute", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &opt_in).err().unwrap()
        else {
            panic!("module was not released")
        };
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuFuncSetAttribute"));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_load_kernel_uncertain_unload() {
        let driver = test_driver();
        let artifact = test_artifact(Vec::new());
        STATE.with_borrow_mut(|state| state.image_length = Some(artifact.bytes().len()));
        fail("cuModuleGetFunction", [701]);
        fail("cuModuleUnload", [702]);
        let CudaKernelLoadError::Uncertain(Error::Multiple { errors }) =
            driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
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
                driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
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
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &artifact).err().unwrap()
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
    fn test_cuda_driver_launch_kernel() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([2, 3, 4], [8, 4, 2], 65_536).unwrap();
        let mut value = 7u32;
        let mut parameters = [(&mut value as *mut u32).cast::<c_void>()];
        assert_eq!(
            unsafe {
                driver.launch_kernel(&kernel, dimensions, 44usize as *mut ffi::CUstream_st, parameters.as_mut_ptr())
            },
            Ok(()),
        );
        assert_eq!(
            STATE.with_borrow(|state| state.launch),
            Some((33, [2, 3, 4], [8, 4, 2], 65_536, 44, parameters.as_ptr() as usize, 0)),
        );
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuStreamGetId", "cuEventCreate", "cuLaunchKernel", "cuEventRecord"],
        );

        // A second launch can request less memory without lowering the shared function's configured allowance.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        assert_eq!(
            unsafe {
                driver.launch_kernel(&kernel, dimensions, 44usize as *mut ffi::CUstream_st, std::ptr::null_mut())
            },
            Ok(()),
        );
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
    }

    #[test]
    fn test_cuda_driver_launch_kernel_independent_streams() {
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
                unsafe { driver.launch_kernel(kernel, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
                assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44)]);
            });
            wait_for_start.recv_timeout(Duration::from_secs(5)).unwrap();

            // A second enqueue on the same stream must wait until the first has recorded its completion event.
            {
                let state = kernel.state.try_lock().unwrap();
                let event = state.events.values().next().unwrap();
                assert!(matches!(event.try_lock(), Err(TryLockError::WouldBlock)));
            }

            // Assign a distinct event handle in this thread's stub. The first enqueue has not recorded its event,
            // so neither an idle check nor a second stream's admission may query or destroy it.
            STATE.with_borrow_mut(|state| state.next_event = 1);
            assert_eq!(driver.is_idle(kernel), Ok(false));
            // SAFETY: Only the current thread uses this second stream in the synthetic context.
            unsafe { driver.launch_kernel(kernel, dimensions, 55usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
    fn test_cuda_driver_launch_kernel_bounded_event_reclamation() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::from_1d(1, 1).unwrap();
        // Every new stream contributes one busy event. The first two launches find zero and one prior events.
        for stream in 10usize..22 {
            // SAFETY: Each stream belongs to the synthetic context. The kernel has no parameters.
            unsafe { driver.launch_kernel(&kernel, dimensions, stream as *mut _, std::ptr::null_mut()) }.unwrap();
        }
        assert_eq!(calls().iter().filter(|&&call| call == "cuEventQuery").count(), 1 + 10 * 2);
        assert!(STATE.with_borrow(|state| state.destroyed.is_empty()));

        // Polling rotates through all twelve completed events even with six more streams joining the queue.
        STATE.with_borrow_mut(|state| state.completed.extend(1..=12));
        for stream in 22usize..28 {
            // SAFETY: As above, these are distinct streams in the same synthetic context.
            unsafe { driver.launch_kernel(&kernel, dimensions, stream as *mut _, std::ptr::null_mut()) }.unwrap();
        }
        let mut destroyed = STATE.with_borrow(|state| state.destroyed.clone());
        destroyed.sort_unstable();
        assert_eq!(destroyed, (1..=12).collect::<Vec<_>>());
        STATE.with_borrow_mut(|state| state.completed.extend(13..=18));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert_eq!(STATE.with_borrow(|state| state.destroyed[12..].to_vec()), [13, 14, 15, 16, 17, 18]);
    }

    #[test]
    fn test_cuda_driver_launch_kernel_failures() {
        let driver = test_driver();
        let kernel = test_kernel();
        let stream = 44usize as *mut ffi::CUstream_st;
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 97_281).unwrap();
        assert!(matches!(
            unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) },
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel requests 97281 bytes of dynamic shared memory, exceeding its configured limit of \
                     97280 bytes",
        ));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), Vec::<&str>::new());

        // Stream identity and event creation failures precede kernel enqueue and leave the module idle.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        fail("cuStreamGetId", [700]);
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
        assert!(matches!(error, Error::Driver { operation, code: 700, .. } if operation == "cuStreamGetId"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));

        fail("cuEventCreate", [701]);
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuEventCreate"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));

        STATE.with_borrow_mut(|state| state.null_event = true);
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
        assert!(matches!(
            error,
            Error::Internal { message, .. } if message == "CUDA driver returned a null completion event",
        ));
        STATE.with_borrow_mut(|state| state.null_event = false);

        // A failed `cuLaunchKernel` still records its stream event so completion remains observable.
        fail("cuLaunchKernel", [701]);
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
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
    fn test_cuda_driver_launch_kernel_event_record_failure() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        fail("cuEventRecord", [701]);
        let error =
            unsafe { driver.launch_kernel(&kernel, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap_err();
        let Error::Submission { cause } = error else { panic!("missing submission failure") };
        assert!(matches!(*cause, Error::Driver { operation, code: 701, .. } if operation == "cuEventRecord"));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        let outcome = unsafe { driver.unload_kernels(kernel.context(), &[&kernel]) };
        assert!(!outcome.retained());
        assert_eq!(outcome.uncertain_unloads(), 0);
        assert_eq!(outcome.into_error(), None);
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [1]);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        assert!(STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_launch_kernel_combined_failure() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        fail("cuLaunchKernel", [701]);
        fail("cuEventRecord", [700]);
        let error =
            unsafe { driver.launch_kernel(&kernel, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap_err();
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
            unsafe { driver.launch_kernel(&kernel, dimensions, stream as *mut _, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap();
        STATE.with_borrow_mut(|state| state.stream_generation += 1);
        unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&kernel, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();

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
        unsafe { driver.launch_kernel(&kernel, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&first, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&first, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
        unsafe { driver.launch_kernel(&second, dimensions, 55usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&busy, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
        unsafe { driver.launch_kernel(&second, dimensions, 55usize as *mut _, std::ptr::null_mut()) }.unwrap();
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

        // Uncertain unload + restoration failure combines every error in order without recording a duplicate cleanup
        // failure on drop.
        STATE.with_borrow_mut(|state| {
            state.live_modules.push(22);
            state.unloaded_modules.clear();
        });
        let third = test_kernel();
        let current = driver.make_context_current(third.context().handle()).unwrap();
        unsafe { driver.launch_kernel(&third, dimensions, 44usize as *mut _, std::ptr::null_mut()) }.unwrap();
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
        // The guard keeps its restoration obligation after a failure, so its drop restores the caller's context and
        // a successful retry records nothing.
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
        assert!(Error::take_cleanup_errors().iter().any(|error| matches!(
            error,
            Error::Driver { operation, code: 9_702, name, message, .. }
                if operation == "cuCtxSetCurrent"
                    && name == "CUDA_ERROR_TEST"
                    && message == "injected test error",
        )));
    }
}
