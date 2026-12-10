//! CUDA context validation, kernel configuration, completion tracking, and module lifetime operations.

// TODO(eaplatanios): Review this.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::{Mutex, PoisonError};

use crate::artifacts::CudaComputeCapability;
use crate::{CudaArtifactFormat, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaVersion, Error, ffi};

// TODO(eaplatanios): Review this module.

/// Which driver call failed determines whether the cache may use the handle again.
#[derive(Debug)]
pub(super) enum CudaUnloadError {
    /// A failure before the unload call left the module available for cleanup.
    Retained(Error),

    /// The unload call failed. CUDA forbids using its handle again.
    Uncertain(Error),

    /// The module was unloaded, but event cleanup or context restoration failed.
    Unloaded(Error),
}

/// Whether a failed load also encountered an uncertain unload of the unpublished module.
#[derive(Debug)]
pub(super) enum CudaKernelLoadError {
    /// No module remained after the failure.
    NoModule(Error),

    /// An unpublished module's unload failed. Its handle has been retired.
    Uncertain(Error),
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

    /// Returns the borrowed context handle.
    pub(super) fn handle(self) -> *mut ffi::CUctx_st {
        self.handle
    }

    /// Returns the process-unique context identity.
    pub(super) fn id(self) -> u64 {
        self.id
    }

    /// Returns the associated device ordinal.
    pub(super) fn device(self) -> i32 {
        self.device
    }
}

/// Loaded CUDA module and kernel function owned by the launcher cache.
///
/// A host submission keeps a reference through enqueue and recording of its completion event. After the final host
/// reference is released, eviction can query every event. Explicit cleanup may instead synchronize the owning context.
pub(super) struct CudaLoadedKernel {
    /// Context that owns the module and its completion events.
    context: CudaContext,

    /// Module handle released only by the owning cache.
    module: *mut ffi::CUmod_st,

    /// Kernel entry point within the module.
    function: *mut ffi::CUfunc_st,

    /// Source image byte count represented in the cache.
    artifact_bytes: usize,

    /// Dynamic shared memory configured when loading the function.
    configured_dynamic_shared_memory_bytes: u32,

    /// Event records from each stream on which this module has launched.
    submissions: Mutex<Submissions>,
}

impl CudaLoadedKernel {
    /// Transfers ownership of a fully configured module to the launcher.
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
            submissions: Mutex::default(),
        }
    }

    /// Returns the context that owns the module.
    pub(super) fn context(&self) -> CudaContext {
        self.context
    }

    /// Returns the native module handle.
    pub(super) fn module(&self) -> *mut ffi::CUmod_st {
        self.module
    }

    /// Returns the number of artifact bytes charged to the cache.
    pub(super) fn artifact_bytes(&self) -> usize {
        self.artifact_bytes
    }
}

// CUDA module and function handles may be used from multiple host threads, and every operation is routed through the
// thread-safe Driver API while retaining the owning context identity.
unsafe impl Send for CudaLoadedKernel {}
unsafe impl Sync for CudaLoadedKernel {}

/// CUDA operations used by the cache, separated for deterministic policy testing.
///
/// Handles and argument pointers are validated by unsafe public constructors and launch contracts. A caller must
/// keep every referenced context and stream alive, keep argument storage valid through launch submission, and make
/// the stream's owning context current for load and launch. Context-wide synchronization requires that no stream in
/// the affected context is being captured. Implementations must preserve the caller's current context on success.
pub(super) trait CudaDriverApi: Send + Sync {
    /// Returns the current context identity after validating stream ownership and rejecting stream capture.
    ///
    /// # Safety
    ///
    /// The externally owned stream and its context must remain live throughout the call.
    unsafe fn context_for_stream(&self, stream: *mut ffi::CUstream_st) -> Result<CudaContext, Error>;

    /// Queries the compute capability used for artifact compatibility.
    fn device_compute_capability(&self, device: i32) -> Result<CudaComputeCapability, Error>;

    /// Loads an image and configures its function in the supplied, already-current context.
    fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError>;

    /// Enqueues a configured kernel and records completion on the same stream.
    ///
    /// # Safety
    ///
    /// The kernel signature must match the pointed-to arguments, and the stream and its context must remain live.
    /// The caller must retain argument storage through submission and device buffers through GPU completion.
    unsafe fn launch_kernel(
        &self,
        kernel: &CudaLoadedKernel,
        dimensions: CudaKernelLaunchDimensions,
        stream: *mut ffi::CUstream_st,
        parameters: *mut *mut c_void,
    ) -> Result<(), Error>;

    /// Returns whether every stream has completed this module's submissions in its current context. A subsequent
    /// host submission invalidates a previous idle result. Queries never wait.
    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error>;

    /// Unloads the module, optionally waiting for its context, and restores the previous context.
    ///
    /// # Safety
    ///
    /// The module and context must remain live. The caller must exclude all host submissions and graph capture during
    /// cleanup. Without synchronization the owning context must be current and every submission must have completed.
    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel, synchronize: bool) -> Result<(), CudaUnloadError>;
}

/// Typed adapter for a retained CUDA Driver API table.
pub(super) struct CudaDriver {
    /// Function table whose library remains loaded for every driver operation.
    api: ffi::Api,
}

impl CudaDriver {
    /// Loads the driver at the minimum CUDA version requested by the integration.
    pub(super) fn load(cuda_version: CudaVersion) -> Result<Self, Error> {
        Ok(Self { api: ffi::Api::load(cuda_version.encoded() as i32)? })
    }

    /// Selects a context while retaining the previous context for restoration.
    fn make_context_current(&self, context: *mut ffi::CUctx_st) -> Result<CudaCurrentContextGuard<'_>, Error> {
        let mut previous = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.context_get_current())(&mut previous) }, "cuCtxGetCurrent")?;
        let restore = previous != context;
        if restore {
            self.api.check(unsafe { (self.api.context_set_current())(context) }, "cuCtxSetCurrent")?;
        }
        Ok(CudaCurrentContextGuard { driver: self, previous, restore })
    }
}

impl CudaDriverApi for CudaDriver {
    unsafe fn context_for_stream(&self, stream: *mut ffi::CUstream_st) -> Result<CudaContext, Error> {
        let mut current_context = std::ptr::null_mut();
        self.api
            .check(unsafe { (self.api.context_get_current())(&mut current_context) }, "cuCtxGetCurrent")?;
        if current_context.is_null() {
            return Err(Error::invalid_argument("the current CUDA context is a null pointer"));
        }
        let mut stream_context = std::ptr::null_mut();
        self.api
            .check(unsafe { (self.api.stream_get_context())(stream, &mut stream_context) }, "cuStreamGetCtx")?;
        if stream_context.is_null() {
            return Err(Error::internal("CUDA driver returned a null context for the CUDA stream"));
        }
        if current_context != stream_context {
            return Err(Error::invalid_argument("the CUDA stream does not belong to the current CUDA context"));
        }
        let mut capture_status = ffi::STREAM_CAPTURE_STATUS_NONE;
        self.api
            .check(unsafe { (self.api.stream_is_capturing())(stream, &mut capture_status) }, "cuStreamIsCapturing")?;
        if capture_status != ffi::STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::unavailable("CUDA kernel launches on capturing streams are unsupported"));
        }
        let mut id = 0;
        self.api.check(unsafe { (self.api.context_get_id())(current_context, &mut id) }, "cuCtxGetId")?;
        let mut device = -1;
        self.api.check(unsafe { (self.api.context_get_device())(&mut device) }, "cuCtxGetDevice")?;
        if device < 0 {
            return Err(Error::internal("CUDA driver returned a negative current device ordinal"));
        }
        Ok(CudaContext::new(current_context, id, device))
    }

    fn device_compute_capability(&self, device: i32) -> Result<CudaComputeCapability, Error> {
        let attribute = |name: i32| -> Result<u32, Error> {
            let mut value = 0;
            self.api.check(
                unsafe { (self.api.device_get_attribute())(&mut value, name, device) },
                "cuDeviceGetAttribute",
            )?;
            u32::try_from(value).map_err(|_| {
                Error::internal(format!("CUDA driver returned negative compute capability component {value}"))
            })
        };
        Ok(CudaComputeCapability::new(
            attribute(ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            attribute(ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    fn load_kernel(
        &self,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<CudaLoadedKernel, CudaKernelLoadError> {
        let ptx;
        let image = match artifact.format() {
            CudaArtifactFormat::Cubin => artifact.bytes().as_ptr().cast(),
            CudaArtifactFormat::Ptx => {
                ptx = CString::new(artifact.bytes().strip_suffix(&[0]).unwrap_or(artifact.bytes())).unwrap();
                ptx.as_ptr().cast()
            }
        };
        let mut module = std::ptr::null_mut();
        self.api
            .check(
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
        let function_result = self
            .api
            .check(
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
            self.api.check(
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
            self.api.check(
                unsafe {
                    (self.api.device_get_attribute())(
                        &mut default_shared_memory_limit,
                        ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                        context.device,
                    )
                },
                "cuDeviceGetAttribute",
            )?;
            let mut optin_shared_memory_limit = 0;
            self.api.check(
                unsafe {
                    (self.api.device_get_attribute())(
                        &mut optin_shared_memory_limit,
                        ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                        context.device,
                    )
                },
                "cuDeviceGetAttribute",
            )?;
            if static_shared_memory_bytes < 0
                || default_shared_memory_limit < 0
                || optin_shared_memory_limit < default_shared_memory_limit
                || optin_shared_memory_limit < static_shared_memory_bytes
            {
                return Err(Error::internal("CUDA driver returned inconsistent kernel shared-memory limits"));
            }
            let requested = artifact.launch_dimensions().dynamic_shared_memory_bytes();
            let max_dynamic_shared_memory_bytes = (optin_shared_memory_limit - static_shared_memory_bytes) as u32;
            if requested > max_dynamic_shared_memory_bytes {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` requests {requested} bytes of dynamic shared memory, exceeding the \
                     {max_dynamic_shared_memory_bytes}-byte limit on CUDA device {}",
                    artifact.symbol(),
                    context.device,
                )));
            }
            // Opt into larger per-block shared memory only when the combined static and dynamic allocation exceeds
            // the device's default per-block limit. Leaving ordinary functions unconfigured preserves default SM
            // L1/shared-memory partitioning and avoids breaking cluster-configured cubins.
            if requested > 0
                && i64::from(static_shared_memory_bytes) + i64::from(requested) > i64::from(default_shared_memory_limit)
            {
                self.api.check(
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
                // The module has never been published or launched. Its load context is still current.
                return Err(match self.api.check(unsafe { (self.api.module_unload())(module) }, "cuModuleUnload") {
                    Ok(()) => CudaKernelLoadError::NoModule(error),
                    Err(cleanup) => CudaKernelLoadError::Uncertain(Error::combine(vec![error, cleanup]).unwrap()),
                });
            }
        };
        Ok(CudaLoadedKernel::new(
            context,
            module,
            function,
            artifact.bytes().len(),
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
        let mut stream_id = 0;
        self.api.check(unsafe { (self.api.stream_get_id())(stream, &mut stream_id) }, "cuStreamGetId")?;
        let mut submissions = kernel.submissions.lock().unwrap_or_else(PoisonError::into_inner);
        // Events are keyed by CUDA's permanent stream ID because the caller may destroy and replace a borrowed stream.
        // The lock covers submission and record so that a later submitter cannot overwrite its stream's evidence early.
        if !submissions.events.contains_key(&stream_id) {
            submissions.reclaim_completed(&self.api)?;
            let mut event = std::ptr::null_mut();
            self.api
                .check(unsafe { (self.api.event_create())(&mut event, ffi::EVENT_DISABLE_TIMING) }, "cuEventCreate")?;
            if event.is_null() {
                return Err(Error::internal("CUDA driver returned a null completion event"));
            }
            submissions.events.insert(stream_id, event);
        }
        let launch = self.api.check(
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
            },
            "cuLaunchKernel",
        );
        // cuLaunchKernel can report an earlier asynchronous error. Record the stream even on failure so the event
        // covers any work this call may have enqueued as well as previous launches of this module on the stream.
        let event = submissions.events[&stream_id];
        if let Err(error) = self.api.check(unsafe { (self.api.event_record())(event, stream) }, "cuEventRecord") {
            submissions.completion_unknown = true;
            return Err(Error::submission(match launch {
                Ok(()) => error,
                Err(launch_error) => Error::Multiple { errors: vec![launch_error, error] },
            }));
        }
        launch.map_err(Error::submission)
    }

    fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error> {
        let mut submissions = kernel.submissions.lock().unwrap_or_else(PoisonError::into_inner);
        if submissions.completion_unknown {
            return Ok(false);
        }
        submissions.reclaim_completed(&self.api)?;
        Ok(submissions.events.is_empty())
    }

    unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel, synchronize: bool) -> Result<(), CudaUnloadError> {
        let guard = if synchronize {
            let guard = self.make_context_current(kernel.context().handle()).map_err(CudaUnloadError::Retained)?;
            if let Err(error) = self.api.check(unsafe { (self.api.context_synchronize())() }, "cuCtxSynchronize") {
                return Err(CudaUnloadError::Retained(
                    Error::combine(std::iter::once(error).chain(guard.finish().err()).collect()).unwrap(),
                ));
            }
            Some(guard)
        } else {
            // Eviction already runs in this module's context and holds fresh completion evidence.
            None
        };
        let mut failures = Vec::new();
        let mut submissions = kernel.submissions.lock().unwrap_or_else(PoisonError::into_inner);
        for (_, event) in submissions.events.drain() {
            failures.extend(self.api.check(unsafe { (self.api.event_destroy())(event) }, "cuEventDestroy").err());
        }
        let unload_error =
            self.api.check(unsafe { (self.api.module_unload())(kernel.module()) }, "cuModuleUnload").err();
        let uncertain = unload_error.is_some();
        failures.extend(unload_error);
        if let Some(guard) = guard {
            failures.extend(guard.finish().err());
        }
        match Error::combine(failures) {
            Some(error) if uncertain => Err(CudaUnloadError::Uncertain(error)),
            Some(error) => Err(CudaUnloadError::Unloaded(error)),
            None => Ok(()),
        }
    }
}

/// Completion evidence from submissions on the module's owning context.
#[derive(Debug, Default)]
struct Submissions {
    /// Latest completion event recorded on each independent live or destroyed stream.
    events: HashMap<u64, *mut ffi::CUevent_st>,

    /// Event recording failed after submission became possible. Only explicit cleanup may retire this module.
    completion_unknown: bool,
}

impl Submissions {
    /// Removes and destroys completed events, retaining unfinished events and errors for explicit cleanup.
    fn reclaim_completed(&mut self, api: &ffi::Api) -> Result<(), Error> {
        let mut errors = Vec::new();
        self.events.retain(|_, &mut event| {
            let status = unsafe { (api.event_query())(event) };
            if status == ffi::NOT_READY {
                return true;
            }
            if let Err(error) = api.check(status, "cuEventQuery") {
                errors.push(error);
                return true;
            }
            errors.extend(api.check(unsafe { (api.event_destroy())(event) }, "cuEventDestroy").err());
            false
        });
        Error::combine(errors).map_or(Ok(()), Err)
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
    /// Restores the previous context once, retaining the retry obligation when restoration fails.
    fn restore_once(&mut self) -> Result<(), Error> {
        if self.restore {
            self.driver
                .api
                .check(unsafe { (self.driver.api.context_set_current())(self.previous) }, "cuCtxSetCurrent")?;
            self.restore = false;
        }
        Ok(())
    }

    /// Retries a transient restoration failure once, returning both errors to the operation that triggered cleanup.
    fn finish(mut self) -> Result<(), Error> {
        let Err(first) = self.restore_once() else { return Ok(()) };
        let second = self.restore_once().err();
        self.restore = false;
        Err(Error::combine(std::iter::once(first).chain(second).collect()).unwrap())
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
mod tests {
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::ffi::{CStr, c_char};

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::CudaKernelAbi;
    use crate::tests::test_artifact;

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

        /// Device default, device opt-in, and kernel static shared-memory byte counts.
        shared_memory: [i32; 3],

        /// Context handles passed to the setter.
        selected_contexts: Vec<usize>,

        /// Loaded image length, where `None` denotes NUL-terminated PTX.
        image_length: Option<usize>,

        /// Bytes passed to the module loader.
        image: Vec<u8>,

        /// Module-load JIT options and option-pointer addresses.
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

        /// Function, grid, block, shared-memory, stream, parameter storage, and extra launch fields.
        launch: Option<(usize, [u32; 3], [u32; 3], u32, usize, usize, usize)>,

        /// Module handles passed to unload.
        unloaded_modules: Vec<usize>,

        /// Whether the fixture's module and function can still be passed to the native interface.
        module_live: bool,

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
                unloaded_modules: Vec::new(),
                module_live: true,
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
    fn record(operation: &'static str) -> i32 {
        STATE.with_borrow_mut(|state| {
            state.calls.push(operation);
            state.results.get_mut(operation).and_then(VecDeque::pop_front).unwrap_or(ffi::SUCCESS)
        })
    }

    /// Supplies an exact failure schedule for a test entry point.
    fn fail(operation: &'static str, results: impl IntoIterator<Item = i32>) {
        STATE.with_borrow_mut(|state| {
            state.results.insert(operation, results.into_iter().collect());
        });
    }

    /// Provides the function-table stubs for the native adapter. Launcher tests mock the driver trait directly.
    fn test_driver() -> CudaDriver {
        STATE.with_borrow_mut(|state| *state = TestDriverState::default());
        CudaDriver { api: ffi::tests::stub_api(resolve, get_error_name, get_error_string) }
    }

    /// Negotiates each test entry point with its actual CUDA function type.
    unsafe extern "C" fn resolve(
        name: *const c_char,
        function: *mut *mut c_void,
        _version: i32,
        _flags: u64,
        status: *mut i32,
    ) -> i32 {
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
            _ => return 1,
        };
        unsafe {
            *function = pointer;
            *status = 0;
        }
        ffi::SUCCESS
    }

    /// Returns a configured borrowed kernel without invoking a module load.
    fn test_kernel() -> CudaLoadedKernel {
        CudaLoadedKernel::new(
            CudaContext::new(11usize as *mut _, 123, 2),
            22usize as *mut _,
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
                state.next_event += 1;
                unsafe { *event = state.next_event as *mut ffi::CUevent_st };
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

    /// Returns a kernel's static shared-memory requirement.
    unsafe extern "C" fn function_get_attribute(value: *mut i32, attribute: i32, function: *mut ffi::CUfunc_st) -> i32 {
        let result = record("cuFuncGetAttribute");
        if !STATE.with_borrow(|state| state.module_live) {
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
        if !STATE.with_borrow(|state| state.module_live) {
            return 400;
        }
        STATE.with_borrow_mut(|state| state.function_attributes.push((function as usize, attribute, value)));
        result
    }

    /// Copies supplied PTX or cubin bytes before returning a configured module handle.
    unsafe extern "C" fn module_load_data_ex(
        module: *mut *mut ffi::CUmod_st,
        image: *const c_void,
        option_count: u32,
        options: *mut u32,
        option_values: *mut *mut c_void,
    ) -> i32 {
        let result = record("cuModuleLoadDataEx");
        STATE.with_borrow_mut(|state| unsafe {
            state.image = match state.image_length {
                Some(length) => std::slice::from_raw_parts(image.cast::<u8>(), length).to_vec(),
                None => CStr::from_ptr(image.cast()).to_bytes_with_nul().to_vec(),
            };
            state.load_options = (option_count, options as usize, option_values as usize);
            *module = state.handles[2] as *mut ffi::CUmod_st;
            if result == ffi::SUCCESS {
                state.module_live = !(*module).is_null();
            }
        });
        result
    }

    /// Records module ownership released by the driver adapter.
    unsafe extern "C" fn module_unload(module: *mut ffi::CUmod_st) -> i32 {
        let result = record("cuModuleUnload");
        STATE.with_borrow_mut(|state| {
            state.unloaded_modules.push(module as usize);
            if std::mem::replace(&mut state.module_live, false) { result } else { 400 }
        })
    }

    /// Copies the NUL-terminated kernel symbol and returns the configured function handle.
    unsafe extern "C" fn module_get_function(
        function: *mut *mut ffi::CUfunc_st,
        module: *mut ffi::CUmod_st,
        name: *const c_char,
    ) -> i32 {
        let result = record("cuModuleGetFunction");
        if !STATE.with_borrow(|state| state.module_live) {
            return 400;
        }
        STATE.with_borrow_mut(|state| unsafe {
            state.inspected_modules.push(module as usize);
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
        if !STATE.with_borrow(|state| state.module_live) {
            return 400;
        }
        STATE.with_borrow_mut(|state| {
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
    fn test_cuda_current_context_guard_restore() {
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(guard.restore_once(), Ok(()));
        assert_eq!(guard.restore_once(), Ok(()));
        drop(guard);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11]);

        // Selecting the already-current context requires no mutation or restoration.
        drop(driver.make_context_current(11usize as *mut ffi::CUctx_st).unwrap());
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11]);

        // A thread with no current context returns to that same unbound state.
        STATE.with_borrow_mut(|state| state.handles[0] = 0);
        drop(driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap());
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 0);
    }

    #[test]
    fn test_cuda_current_context_guard_restore_retry() {
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();
        fail("cuCtxSetCurrent", [701, 0]);
        assert!(matches!(
            guard.restore_once(),
            Err(Error::Driver { operation, code: 701, .. })
                if operation == "cuCtxSetCurrent",
        ));
        drop(guard);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [77, 11, 11]);
    }

    #[test]
    fn test_cuda_current_context_guard_drop_failure() {
        let _cleanup_errors_guard = crate::tests::CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();
        let mut guard = driver.make_context_current(77usize as *mut ffi::CUctx_st).unwrap();
        fail("cuCtxSetCurrent", [9_701, 9_702]);
        assert!(matches!(
            guard.restore_once(),
            Err(Error::Driver { operation, code: 9_701, .. }) if operation == "cuCtxSetCurrent",
        ));
        // A second restoration failure is recorded instead of panicking or retrying indefinitely.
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
        assert_eq!(driver.device_compute_capability(2), Ok(CudaComputeCapability::new(9, 0)));
        assert_eq!(STATE.with_borrow(|state| state.device_attributes.clone()), [(75, 2), (76, 2)]);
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

        // Requesting up to the default non-opt-in budget (49152 - 1024 = 48128) still avoids cuFuncSetAttribute,
        // while exceeding that default limit configures the exact requested opt-in allowance.
        let at_default =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 48_128).unwrap());
        let kernel = driver.load_kernel(test_kernel().context, &at_default).unwrap();
        assert_eq!(kernel.configured_dynamic_shared_memory_bytes, 48_128);
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());

        let optin =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        let kernel = driver.load_kernel(test_kernel().context, &optin).unwrap();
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
        for bytes in [ptx.to_vec(), terminated.clone()] {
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
            assert_eq!(kernel.artifact_bytes(), bytes.len());
            assert_eq!(artifact.bytes(), bytes);
            assert_eq!(STATE.with_borrow(|state| state.image.clone()), terminated);
            assert_eq!(STATE.with_borrow(|state| state.symbol.clone()), b"kernel");
        }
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
        let optin =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 65_536).unwrap());
        fail("cuFuncSetAttribute", [701]);
        let CudaKernelLoadError::NoModule(error) = driver.load_kernel(test_kernel().context, &optin).err().unwrap()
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
        for limits in [[512, 512, 1_024], [49_152, 32_768, 1_024], [-1, 98_304, 1_024], [49_152, 98_304, -1]] {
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
                    if message == "CUDA driver returned inconsistent kernel shared-memory limits",
            ));
            assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
            assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
        }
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
            Ok(())
        );
        assert_eq!(
            STATE.with_borrow(|state| state.launch),
            Some((33, [2, 3, 4], [8, 4, 2], 65_536, 44, parameters.as_ptr() as usize, 0)),
        );
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuStreamGetId", "cuEventCreate", "cuLaunchKernel", "cuEventRecord"]
        );

        // A second launch can request less memory without lowering the shared function's configured allowance.
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        assert_eq!(
            unsafe {
                driver.launch_kernel(&kernel, dimensions, 44usize as *mut ffi::CUstream_st, std::ptr::null_mut())
            },
            Ok(())
        );
        assert_eq!(STATE.with_borrow(|state| state.function_attributes.clone()), Vec::<(usize, i32, i32)>::new());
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
        fail("cuLaunchKernel", [701]);
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
        let Error::Submission { cause } = error else { panic!("missing submission failure") };
        assert!(matches!(*cause, Error::Driver { operation, code: 701, .. } if operation == "cuLaunchKernel"));
        assert_eq!(STATE.with_borrow(|state| state.recordings.clone()), [(1, 44)]);
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        unsafe { driver.unload_kernel(&kernel, false) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
        assert!(!STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_tracks_independent_stream_completion() {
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
        unsafe { driver.unload_kernel(&kernel, false) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [2, 1]);
        assert!(!STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_reused_stream_address_preserves_old_event() {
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
    fn test_cuda_driver_event_creation_failure_precedes_enqueue() {
        let driver = test_driver();
        let kernel = test_kernel();
        let dimensions = CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap();
        fail("cuEventCreate", [701]);
        let stream = 44usize as *mut ffi::CUstream_st;
        let error = unsafe { driver.launch_kernel(&kernel, dimensions, stream, std::ptr::null_mut()) }.unwrap_err();
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuEventCreate"));
        assert_eq!(driver.is_idle(&kernel), Ok(true));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), ["cuStreamGetId", "cuEventCreate"]);
    }

    #[test]
    fn test_cuda_driver_failed_event_record_needs_context_synchronization() {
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
        unsafe { driver.unload_kernel(&kernel, true) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.destroyed.clone()), [1]);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_failed_launch_and_record_preserve_both_errors() {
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
                if launch == "cuLaunchKernel" && record == "cuEventRecord"
        ));
        STATE.with_borrow_mut(|state| state.completed.push(1));
        assert_eq!(driver.is_idle(&kernel), Ok(false));
        unsafe { driver.unload_kernel(&kernel, true) }.unwrap();
        assert!(STATE.with_borrow(|state| state.calls.contains(&"cuCtxSynchronize")));
    }

    #[test]
    fn test_cuda_driver_unload_kernel() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 77);
        unsafe { driver.unload_kernel(&test_kernel(), true) }.unwrap();
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
        assert_eq!(
            STATE.with_borrow(|state| state.calls.clone()),
            ["cuCtxGetCurrent", "cuCtxSetCurrent", "cuCtxSynchronize", "cuModuleUnload", "cuCtxSetCurrent"],
        );
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [11, 77]);
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), [22]);
    }

    #[test]
    fn test_cuda_driver_unload_kernel_failures() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 77);
        fail("cuCtxSetCurrent", [700]);
        let CudaUnloadError::Retained(error) = unsafe { driver.unload_kernel(&test_kernel(), true) }.err().unwrap()
        else {
            panic!("expected Retained")
        };
        assert!(matches!(error, Error::Driver { operation, code: 700, .. } if operation == "cuCtxSetCurrent"));
        assert_eq!(STATE.with_borrow(|state| state.calls.clone()), ["cuCtxGetCurrent", "cuCtxSetCurrent"]);
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);

        fail("cuCtxSynchronize", [701]);
        let CudaUnloadError::Retained(error) = unsafe { driver.unload_kernel(&test_kernel(), true) }.err().unwrap()
        else {
            panic!("expected Retained")
        };
        assert!(matches!(error, Error::Driver { operation, code: 701, .. } if operation == "cuCtxSynchronize"));
        assert_eq!(STATE.with_borrow(|state| state.unloaded_modules.clone()), Vec::<usize>::new());
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);

        fail("cuModuleUnload", [702]);
        let CudaUnloadError::Uncertain(error) = unsafe { driver.unload_kernel(&test_kernel(), true) }.err().unwrap()
        else {
            panic!("expected Uncertain")
        };
        assert!(matches!(error, Error::Driver { operation, code: 702, .. } if operation == "cuModuleUnload"));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);

        assert!(!STATE.with_borrow(|state| state.module_live));
    }

    #[test]
    fn test_cuda_driver_unload_kernel_restoration_failure() {
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 77);
        fail("cuCtxSetCurrent", [0, 703, 0]);
        let CudaUnloadError::Unloaded(error) = unsafe { driver.unload_kernel(&test_kernel(), true) }.err().unwrap()
        else {
            panic!("expected Unloaded")
        };
        assert!(matches!(error, Error::Driver { operation, code: 703, .. } if operation == "cuCtxSetCurrent"));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 77);
    }

    #[test]
    fn test_cuda_driver_unload_kernel_combined_failure() {
        let _cleanup_errors_guard = crate::tests::CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = test_driver();
        STATE.with_borrow_mut(|state| state.handles[0] = 77);
        fail("cuModuleUnload", [701]);
        fail("cuCtxSetCurrent", [0, 702, 703]);
        let CudaUnloadError::Uncertain(error) = unsafe { driver.unload_kernel(&test_kernel(), true) }.err().unwrap()
        else {
            panic!("expected Uncertain")
        };
        let Error::Multiple { errors } = error else { panic!("missing combined failures") };
        assert!(matches!(
            &errors[..],
            [Error::Driver { code: 701, .. }, Error::Driver { code: 702, .. }, Error::Driver { code: 703, .. }],
        ));
        assert_eq!(STATE.with_borrow(|state| state.handles[0]), 11);
        assert_eq!(STATE.with_borrow(|state| state.selected_contexts.clone()), [11, 77, 77]);
        assert!(Error::take_cleanup_errors().is_empty());
    }
}
