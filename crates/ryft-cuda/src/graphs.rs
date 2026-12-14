//! Single-stream CUDA graph capture with a private set of preloaded modules and fixed launch bindings.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::drivers::{CudaContext, CudaDriver, CudaDriverApi, CudaKernelLoadError, CudaLoadedKernel, CudaUnloadError};
use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelArtifact, CudaKernelLaunch, CudaStream, CudaVersion, Error, ffi,
};

/// Whether the graph can accept more work or only finish releasing its resources.
enum State {
    /// The next submission can follow all prior submissions on the same stream.
    Ready,

    /// An attempted submission or wait failed. Only synchronization and teardown remain available.
    Failed,

    /// Every resource has been released.
    Closed,

    /// A destroy operation failed. The context owner must reclaim any remaining driver resources.
    Uncertain(Error),
}

/// A fixed sequence of CUDA kernel launches captured on one externally owned stream.
///
/// [`Self::capture`] checks the bindings, loads a private set of modules, records one command per launch,
/// instantiates the graph and waits for its upload. The [ordinary launcher](crate::CudaKernelLauncher)
/// cannot evict these modules. Neither the launch frames nor the original artifact bytes need to outlive capture.
/// The stream and all device allocations are borrowed for `'o`. Keep the owning context current on this thread.
///
/// Each [`Self::launch`] enqueues the same commands, pointers and scalar arguments. Update live metadata or state
/// **in place** in stream order. For new addresses, scalars or weights, capture another graph, stop submitting to
/// the old one and [shut it down](Self::shutdown) before reclaiming its resources. A failed replacement does not
/// modify the original graph.
///
/// Replay is asynchronous. Wait with [`Self::synchronize`] before consuming results on the host. Prefer explicit
/// shutdown, which drains outstanding work and reports errors directly. Dropping an open graph attempts the same
/// cleanup and records failures for [`Error::take_cleanup_errors`]. A failed wait never permits early module unload.
pub struct CudaKernelGraph<'o> {
    /// Owns the driver library for every retained native handle.
    driver: CudaDriver,

    /// Graph operations from the same library.
    api: ffi::GraphApi,

    /// Context and device identity checked before each interaction with the stream.
    context: CudaContext,

    /// Explicit stream used for capture, upload, replay and completion.
    stream: CudaStream<'o>,

    /// Driver identity of the stream, independent of handle reuse.
    stream_id: u64,

    /// Distinct borrowed device addresses and their allocation identities at capture.
    bindings: Vec<(CudaDevicePointer<'o>, u64)>,

    /// Functions and their owning modules, deduplicated by the ordinary launcher's content address.
    kernels: Vec<CudaLoadedKernel>,

    /// Number of kernel nodes validated after capture.
    kernel_count: usize,

    /// Captured description, if recording succeeded and destruction has not yet been attempted.
    graph: Option<NonNull<ffi::CUgraph_st>>,

    /// Executable instance, if created and not yet passed to the driver for destruction.
    executable: Option<NonNull<ffi::CUgraphExec_st>>,

    /// An upload or replay may still be using the stream and module bindings.
    pending: bool,

    /// Admission and cleanup state, including failures where retrying a destroy would be unsafe.
    state: State,
}

impl<'o> CudaKernelGraph<'o> {
    /// Captures the nonempty sequence of `launches` in order without executing their kernels. All launches
    /// must use the same explicit stream. This operation waits for the upload and any earlier work on that
    /// stream. It does not synchronize the entire context.
    ///
    /// # Errors
    ///
    /// Returns an error if the required driver or graph functions are unavailable, a launch has an invalid
    /// argument, target, stream or device allocation, or the driver fails to prepare, capture or upload the graph.
    /// The ordinary launcher and XLA provider still reject externally capturing streams.
    ///
    /// # Safety
    ///
    /// The caller supplies external CUDA resources. Uphold the image, ABI and argument requirements of
    /// [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch) for each command. Use a single live,
    /// exclusively controlled non-default stream and device allocations from its context. Exclude competing
    /// capture, stream submissions and context teardown throughout capture. Do not use managed, peer or
    /// host-mapped memory. The driver checks identities but cannot verify pointer bounds or kernel behavior.
    ///
    /// Keep the context, stream and allocations alive until successful shutdown or successful destruction,
    /// including after any submission error. Keep the context current and exclude concurrent stream capture
    /// when releasing the graph, including on drop. If cleanup cannot establish completion or destroy a graph,
    /// retain the affected resources until the external owner tears down the context. This includes failures
    /// reported during rollback or by [`Error::take_cleanup_errors`].
    pub unsafe fn capture(
        cuda_version: CudaVersion,
        launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)],
    ) -> Result<Self, Error> {
        let stream = Self::validate_launches(launches)?;
        let driver = CudaDriver::load(cuda_version)?;
        // SAFETY: The caller supplies the live stream, bindings and executable contracts for the validated launches.
        unsafe { Self::capture_with_driver(driver, stream, launches) }
    }

    /// Validates all frame metadata before loading a driver or touching any stream.
    fn validate_launches(launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)]) -> Result<CudaStream<'o>, Error> {
        let Some((_, first)) = launches.first() else {
            return Err(Error::invalid_argument("a CUDA kernel graph requires at least one launch"));
        };
        let stream = first.stream();
        for (artifact, launch) in launches {
            if launch.stream() != stream {
                return Err(Error::invalid_argument("all CUDA graph launches must use the same stream"));
            }
            launch.validate(artifact)?;
        }
        Ok(stream)
    }

    /// Prepares a graph on a validated driver, including rollback of partially initialized resources.
    ///
    /// # Safety
    ///
    /// The caller must uphold [`Self::capture`]'s contract and validate the frames with [`Self::validate_launches`].
    unsafe fn capture_with_driver(
        driver: CudaDriver,
        stream: CudaStream<'o>,
        launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)],
    ) -> Result<Self, Error> {
        let api = driver.api().graph_api()?;
        // SAFETY: The caller retains the stream and context through graph teardown.
        let handle = unsafe { stream.to_c_api() }.cast();
        // SAFETY: The stream is live and externally controlled throughout preparation.
        let context = unsafe { driver.context_for_stream(handle)? };
        // SAFETY: The live stream has just been checked against the current context.
        let stream_id = unsafe { driver.stream_id(handle)? };
        let capability = driver.device_compute_capability(context.device())?;
        let mut graph = Self {
            driver,
            api,
            context,
            stream,
            stream_id,
            bindings: Vec::new(),
            kernels: Vec::new(),
            kernel_count: launches.len(),
            graph: None,
            executable: None,
            pending: false,
            state: State::Ready,
        };
        let mut bindings = HashMap::new();
        for (artifact, launch) in launches {
            artifact.validate_device_compatibility(context.device(), capability)?;
            for argument in launch.arguments() {
                if let CudaKernelArgument::DevicePointer(pointer) = argument
                    && let Entry::Vacant(entry) = bindings.entry(*pointer)
                {
                    entry.insert(graph.allocation_id(*pointer)?);
                }
            }
        }
        graph.bindings = bindings.into_iter().collect();

        // SAFETY: All targets and bindings have been validated. The caller controls the stream and kernel ABI.
        if let Err(error) = unsafe { graph.record(launches) } {
            return Err(match graph.shutdown() {
                Ok(()) => error,
                Err(cleanup) => Error::Multiple { errors: vec![error, cleanup] },
            });
        }
        Ok(graph)
    }

    /// Returns the permanent allocation ID after verifying that the address belongs to this graph's device
    /// and context. CUDA can return zeroed attributes for an address it does not recognize.
    fn allocation_id(&self, pointer: CudaDevicePointer<'o>) -> Result<u64, Error> {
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
        // SAFETY: The caller retains the address and context. Each attribute has an output slot with the
        // matching CUDA type and both arrays outlive the driver call.
        let result = unsafe {
            (self.api.pointer_get_attributes)(
                attributes.len() as u32,
                attributes.as_mut_ptr(),
                outputs.as_mut_ptr(),
                pointer.to_c_api().addr() as u64,
            )
        };
        self.driver.api().validate_status(result, "cuPointerGetAttributes")?;
        if context != self.context.handle()
            || device != self.context.device()
            || memory_type != ffi::MEMORY_TYPE_DEVICE
            || managed != 0
        {
            return Err(Error::invalid_argument(
                "CUDA graph pointer must address device memory in the current context",
            ));
        }
        Ok(id)
    }

    /// Records only the prepared launches, then instantiates and uploads the graph.
    ///
    /// # Safety
    ///
    /// All frames, bindings and devices must have passed capture validation. The current context and stream
    /// must stay under exclusive control through the end of capture.
    unsafe fn record(&mut self, launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)]) -> Result<(), Error> {
        let mut modules = HashMap::new();
        let mut prepared = Vec::with_capacity(launches.len());
        for (artifact, launch) in launches {
            let index = match modules.entry(artifact.content_address()) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let kernel = self.driver.load_kernel(self.context, artifact).map_err(|error| match error {
                        CudaKernelLoadError::NoModule(error) | CudaKernelLoadError::Uncertain(error) => error,
                    })?;
                    self.kernels.push(kernel);
                    *entry.insert(self.kernels.len() - 1)
                }
            };
            let parameters = launch.arguments().iter().map(CudaKernelArgument::parameter_pointer).collect::<Vec<_>>();
            prepared.push((index, artifact.launch_dimensions(), parameters));
        }

        let stream = self.checked_stream()?;
        let mut captured = ptr::null_mut();
        let mut result = ffi::SUCCESS;
        // SAFETY: The caller exclusively controls this validated, non-capturing stream on the current thread.
        let begin = unsafe { (self.api.stream_begin_capture)(stream, ffi::STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        self.driver.api().validate_status(begin, "cuStreamBeginCapture")?;
        // Always end capture, including after the first failed submission. Defer diagnostics, allocation and
        // resource release until the stream has left capture mode.
        for (index, dimensions, parameters) in &mut prepared {
            let arguments = if parameters.is_empty() { ptr::null_mut() } else { parameters.as_mut_ptr() };
            // SAFETY: Each index came from the retained module set. Its content address includes the configured
            // shared memory size. The launch frames own the parameter values throughout this synchronous copy.
            result = unsafe { self.driver.submit(&self.kernels[*index], *dimensions, stream, arguments) };
            if result != ffi::SUCCESS {
                break;
            }
        }
        // SAFETY: This thread began the capture and supplies a valid output slot, including on invalidation.
        let end = unsafe { (self.api.stream_end_capture)(stream, &mut captured) };
        if end == ffi::SUCCESS {
            self.graph = NonNull::new(captured);
        }
        let api = self.driver.api();
        let errors = [api.validate_status(result, "cuLaunchKernel"), api.validate_status(end, "cuStreamEndCapture")];
        if let Some(error) = Error::combine(errors.into_iter().filter_map(Result::err).collect()) {
            return Err(error);
        }
        let graph = self.graph.ok_or_else(|| Error::internal("CUDA driver returned a null captured graph"))?;
        let mut count = 0;
        // SAFETY: Capture produced a live graph. A null node array requests just the node count.
        let status = unsafe { (self.api.graph_get_nodes)(graph.as_ptr(), ptr::null_mut(), &mut count) };
        api.validate_status(status, "cuGraphGetNodes")?;
        if count != self.kernel_count {
            return Err(Error::internal(format!(
                "CUDA graph captured {count} nodes for {} kernel launches",
                self.kernel_count,
            )));
        }

        let mut executable = ptr::null_mut();
        // SAFETY: The graph and output slot are live. Zero flags request ordinary host-initiated replay.
        let status = unsafe { (self.api.graph_instantiate)(&mut executable, graph.as_ptr(), 0) };
        api.validate_status(status, "cuGraphInstantiateWithFlags")?;
        let executable =
            NonNull::new(executable).ok_or_else(|| Error::internal("CUDA driver returned a null executable graph"))?;
        self.executable = Some(executable);
        self.pending = true;
        // SAFETY: The executable belongs to this context, and the stream has finished capture.
        let status = unsafe { (self.api.graph_upload)(executable.as_ptr(), stream) };
        api.validate_status(status, "cuGraphUpload")?;
        self.drain(stream)
    }

    /// Returns the live, non-capturing stream after checking the full captured context and stream identities.
    fn checked_stream(&self) -> Result<*mut ffi::CUstream_st, Error> {
        // SAFETY: The capture contract keeps this stream and its owning context alive through release.
        let stream = unsafe { self.stream.to_c_api() }.cast();
        // SAFETY: The borrowed stream is live. The driver checks its context before reading its permanent ID.
        let context = unsafe { self.driver.context_for_stream(stream)? };
        // SAFETY: The stream belongs to the current context and passed the capture check.
        if context != self.context || unsafe { self.driver.stream_id(stream)? } != self.stream_id {
            return Err(Error::invalid_argument("the CUDA graph context or stream identity has changed"));
        }
        Ok(stream)
    }

    /// CUDA queries can report asynchronous failures from a previous submission. If work is pending, a
    /// driver failure during preflight therefore forbids another launch, even before reaching a stream wait.
    /// A local rejection (e.g., an active external capture) can be retried after its cause is resolved.
    fn preflight(&mut self, check_bindings: bool) -> Result<*mut ffi::CUstream_st, Error> {
        let result = self.checked_stream().and_then(|stream| {
            if check_bindings {
                for &(pointer, id) in &self.bindings {
                    if self.allocation_id(pointer)? != id {
                        return Err(Error::invalid_argument("a captured CUDA graph allocation has been replaced"));
                    }
                }
            }
            Ok(stream)
        });
        if self.pending && matches!(result, Err(Error::Driver { .. })) {
            self.state = State::Failed;
        }
        result
    }

    /// Returns the number of captured kernel commands, counting repeated uses of the same module separately.
    pub fn kernel_count(&self) -> usize {
        self.kernel_count
    }

    /// Enqueues one replay on the captured stream. Repeated launches are ordered on that stream, including
    /// when they update the same state. No module cache, completion event or workspace is allocated on replay.
    ///
    /// # Errors
    ///
    /// Returns an error before submission for a closed or failed graph, a capturing or mismatched stream, or
    /// changed allocation identities. [`Error::Submission`] means the graph may have executed. Retrying could
    /// duplicate writes, so subsequent launches of that graph are rejected. A driver error during preflight
    /// with earlier work outstanding likewise disables replay, since it may report an asynchronous failure.
    ///
    /// # Safety
    ///
    /// The caller controls the external stream and allocations. All [`Self::capture`] obligations still apply.
    /// Ensure that the current contents of all device buffers, including indirect indices and lengths, satisfy
    /// the kernels' access requirements, and order conflicting accesses against this submission.
    pub unsafe fn launch(&mut self) -> Result<(), Error> {
        match self.state {
            State::Ready => {}
            State::Failed => return Err(Error::unavailable("a failed CUDA kernel graph cannot be replayed")),
            State::Closed | State::Uncertain(_) => {
                return Err(Error::unavailable("CUDA kernel graph has been shut down"));
            }
        }
        let stream = self.preflight(true)?;
        let executable = self.executable.expect("a ready CUDA graph must have a live executable");
        self.pending = true;
        // SAFETY: The executable, modules and bindings are retained until completion and the stream is current.
        let result = unsafe { (self.api.graph_launch)(executable.as_ptr(), stream) };
        if let Err(error) = self.driver.api().validate_status(result, "cuGraphLaunch") {
            self.state = State::Failed;
            return Err(Error::submission(error));
        }
        Ok(())
    }

    /// Waits for outstanding submissions on this graph's stream without synchronizing the entire context.
    ///
    /// # Errors
    ///
    /// Returns an error if the stream is unavailable or the wait fails. A failed wait leaves the submission
    /// outstanding. Retry synchronization or shutdown to establish completion before releasing the bindings.
    pub fn synchronize(&mut self) -> Result<(), Error> {
        if self.pending {
            let stream = self.preflight(false)?;
            self.drain(stream)?;
        }
        Ok(())
    }

    /// Waits for this stream, preserving the completion obligation on failure.
    fn drain(&mut self, stream: *mut ffi::CUstream_st) -> Result<(), Error> {
        // SAFETY: Only a previously checked stream can reach this method. Capture has ended.
        let status = unsafe { (self.api.stream_synchronize)(stream) };
        if let Err(error) = self.driver.api().validate_status(status, "cuStreamSynchronize") {
            self.state = State::Failed;
            return Err(error);
        }
        self.pending = false;
        Ok(())
    }

    /// Stops replay, waits for submitted work, destroys the executable and source graph, then releases the
    /// modules. Repeated calls after successful shutdown are harmless.
    ///
    /// # Errors
    ///
    /// A failure before destruction leaves all resources available for a later shutdown attempt. A failed
    /// destroy or unload is terminal. No uncertain handle is used again, and the external context owner must
    /// reclaim the remaining native resources. Calling shutdown again returns the same terminal error.
    pub fn shutdown(&mut self) -> Result<(), Error> {
        match &self.state {
            State::Closed => return Ok(()),
            State::Uncertain(error) => return Err(error.clone()),
            State::Ready | State::Failed => {}
        }
        if self.executable.is_some() || self.graph.is_some() || !self.kernels.is_empty() {
            let stream = self.preflight(false)?;
            if self.pending {
                self.drain(stream)?;
            }
            if let Err(error) = self.destroy() {
                self.state = State::Uncertain(error.clone());
                return Err(error);
            }
        }
        self.state = State::Closed;
        Ok(())
    }

    /// Retires each handle once. An uncertain graph may still reference every module, so stop before unloading.
    fn destroy(&mut self) -> Result<(), Error> {
        if let Some(executable) = self.executable.take() {
            // SAFETY: Upload and all submissions are complete. Only this graph owns the executable.
            let result = unsafe { (self.api.graph_exec_destroy)(executable.as_ptr()) };
            self.driver.api().validate_status(result, "cuGraphExecDestroy")?;
        }
        if let Some(graph) = self.graph.take() {
            // SAFETY: No executable depends on the graph and the handle has never been passed to destroy.
            let result = unsafe { (self.api.graph_destroy)(graph.as_ptr()) };
            self.driver.api().validate_status(result, "cuGraphDestroy")?;
        }
        let mut errors = Vec::new();
        for kernel in self.kernels.drain(..) {
            // SAFETY: Neither graph handles nor pending work refer to these privately loaded modules.
            if let Err(CudaUnloadError::Unloaded(error) | CudaUnloadError::Uncertain(error)) =
                unsafe { self.driver.unload_kernel(&kernel) }
            {
                errors.push(error);
            }
        }
        Error::combine(errors).map_or(Ok(()), Err)
    }
}

impl Drop for CudaKernelGraph<'_> {
    fn drop(&mut self) {
        if !matches!(self.state, State::Closed | State::Uncertain(_))
            && let Err(error) = self.shutdown()
        {
            error.record_cleanup_error();
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::RefCell;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::{calls, fail, graph_driver, record, set_stream};
    use crate::tests::{CLEANUP_ERROR_TEST_LOCK, test_artifact};
    use crate::{CudaKernelParameterType, CudaScalarType};

    use super::*;

    /// Native responses for graph entry points. The ordinary driver fixture supplies the owning context,
    /// stream, kernel, error details and all recorded call order.
    struct Responses {
        context: usize,
        device: i32,
        memory: u32,
        managed: u32,
        allocation: u64,
        nodes: usize,
        graph: usize,
        executable: usize,
    }

    impl Default for Responses {
        fn default() -> Self {
            Self {
                context: 11,
                device: 2,
                memory: ffi::MEMORY_TYPE_DEVICE,
                managed: 0,
                allocation: 71,
                nodes: 2,
                graph: 81,
                executable: 82,
            }
        }
    }

    thread_local! {
        static RESPONSES: RefCell<Responses> = RefCell::new(Responses::default());
    }

    /// Extends the regular driver fixture with the exact CUDA graph symbols used by the optional resolver.
    pub(crate) fn resolve(name: &[u8]) -> Option<*mut c_void> {
        Some(match name {
            b"cuPointerGetAttributes" => pointer_get_attributes as *mut c_void,
            b"cuStreamBeginCapture" => stream_begin_capture as *mut c_void,
            b"cuStreamEndCapture" => stream_end_capture as *mut c_void,
            b"cuGraphGetNodes" => graph_get_nodes as *mut c_void,
            b"cuGraphInstantiateWithFlags" => graph_instantiate as *mut c_void,
            b"cuGraphUpload" => graph_upload as *mut c_void,
            b"cuGraphLaunch" => graph_launch as *mut c_void,
            b"cuStreamSynchronize" => stream_synchronize as *mut c_void,
            b"cuGraphExecDestroy" => graph_exec_destroy as *mut c_void,
            b"cuGraphDestroy" => graph_destroy as *mut c_void,
            _ => return None,
        })
    }

    unsafe extern "C" fn pointer_get_attributes(
        count: u32,
        attributes: *mut i32,
        outputs: *mut *mut c_void,
        address: u64,
    ) -> i32 {
        if count != 5 || address != 100 {
            return 1;
        }
        RESPONSES.with_borrow(|responses| {
            // SAFETY: The checked attribute sequence fixes the output types supplied by allocation_id.
            unsafe {
                if std::slice::from_raw_parts(attributes, 5) != [1, 2, 9, 7, 8] {
                    return 1;
                }
                *(*outputs).cast::<*mut ffi::CUctx_st>() = responses.context as *mut _;
                *(*outputs.add(1)).cast::<u32>() = responses.memory;
                *(*outputs.add(2)).cast::<i32>() = responses.device;
                *(*outputs.add(3)).cast::<u64>() = responses.allocation;
                *(*outputs.add(4)).cast::<u32>() = responses.managed;
            }
            record("cuPointerGetAttributes")
        })
    }

    unsafe extern "C" fn stream_begin_capture(stream: *mut ffi::CUstream_st, mode: i32) -> i32 {
        if stream.addr() != 42 || mode != 1 {
            return 1;
        }
        let result = record("cuStreamBeginCapture");
        if result == ffi::SUCCESS {
            set_stream(1, 0);
        }
        result
    }

    unsafe extern "C" fn stream_end_capture(stream: *mut ffi::CUstream_st, graph: *mut *mut ffi::CUgraph_st) -> i32 {
        if stream.addr() != 42 {
            return 1;
        }
        set_stream(0, 0);
        let status = record("cuStreamEndCapture");
        if status == ffi::SUCCESS {
            // SAFETY: Capture supplies the output slot for the source graph.
            unsafe { *graph = RESPONSES.with_borrow(|responses| responses.graph as *mut _) };
        }
        status
    }

    unsafe extern "C" fn graph_get_nodes(
        graph: *mut ffi::CUgraph_st,
        nodes: *mut *mut ffi::CUgraphNode_st,
        count: *mut usize,
    ) -> i32 {
        if graph.addr() != 81 || !nodes.is_null() {
            return 1;
        }
        // SAFETY: A null node list requests only the count, with storage supplied by the caller.
        unsafe { *count = RESPONSES.with_borrow(|responses| responses.nodes) };
        record("cuGraphGetNodes")
    }

    unsafe extern "C" fn graph_instantiate(
        executable: *mut *mut ffi::CUgraphExec_st,
        graph: *mut ffi::CUgraph_st,
        flags: u64,
    ) -> i32 {
        if graph.addr() != 81 || flags != 0 {
            return 1;
        }
        // SAFETY: The caller supplies an output slot for the instantiated graph.
        unsafe { *executable = RESPONSES.with_borrow(|responses| responses.executable as *mut _) };
        record("cuGraphInstantiateWithFlags")
    }

    unsafe extern "C" fn graph_upload(executable: *mut ffi::CUgraphExec_st, stream: *mut ffi::CUstream_st) -> i32 {
        if executable.addr() != 82 || stream.addr() != 42 {
            return 1;
        }
        record("cuGraphUpload")
    }

    unsafe extern "C" fn graph_launch(executable: *mut ffi::CUgraphExec_st, stream: *mut ffi::CUstream_st) -> i32 {
        if executable.addr() != 82 || stream.addr() != 42 {
            return 1;
        }
        record("cuGraphLaunch")
    }

    unsafe extern "C" fn stream_synchronize(stream: *mut ffi::CUstream_st) -> i32 {
        if stream.addr() != 42 {
            return 1;
        }
        record("cuStreamSynchronize")
    }

    unsafe extern "C" fn graph_exec_destroy(executable: *mut ffi::CUgraphExec_st) -> i32 {
        if executable.addr() != 82 {
            return 1;
        }
        record("cuGraphExecDestroy")
    }

    unsafe extern "C" fn graph_destroy(graph: *mut ffi::CUgraph_st) -> i32 {
        if graph.addr() != 81 {
            return 1;
        }
        record("cuGraphDestroy")
    }

    /// Records two different scalar commands against the same device allocation and module.
    fn capture(inject: impl FnOnce(&mut Responses)) -> Result<CudaKernelGraph<'static>, Error> {
        let artifact = test_artifact(vec![
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::Scalar(CudaScalarType::U32),
        ]);
        let driver = graph_driver(artifact.bytes().len());
        RESPONSES.with_borrow_mut(|responses| {
            *responses = Responses::default();
            inject(responses);
        });
        // SAFETY: Only the thread-local driver stubs observe these synthetic handles.
        let stream = unsafe { CudaStream::from_c_api(42 as *mut c_void) }.unwrap();
        let pointer = unsafe { CudaDevicePointer::from_c_api(100 as *mut c_void) }.unwrap();
        let first = CudaKernelLaunch::new(stream, [pointer.into(), 3u32.into()]);
        let second = CudaKernelLaunch::new(stream, [pointer.into(), 4u32.into()]);
        let launches = [(&artifact, &first), (&artifact, &second)];
        let stream = CudaKernelGraph::validate_launches(&launches)?;
        // SAFETY: No kernel executes. Both validated launch frames remain live throughout recording.
        unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) }
    }

    #[test]
    fn test_cuda_kernel_graph_capture() {
        let mut graph = capture(|_| {}).unwrap();
        let trace = calls();
        let begin = trace.iter().position(|name| *name == "cuStreamBeginCapture").unwrap();
        assert_eq!(
            &trace[begin..],
            [
                "cuStreamBeginCapture",
                "cuLaunchKernel",
                "cuLaunchKernel",
                "cuStreamEndCapture",
                "cuGraphGetNodes",
                "cuGraphInstantiateWithFlags",
                "cuGraphUpload",
                "cuStreamSynchronize",
            ],
        );
        for name in ["cuPointerGetAttributes", "cuModuleLoadDataEx", "cuModuleGetFunction"] {
            assert_eq!(trace.iter().filter(|&&call| call == name).count(), 1);
        }
        assert!(!trace.contains(&"cuEventCreate"));
        assert!(!trace.contains(&"cuCtxSynchronize"));
        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_invalid_frames() {
        let artifact = test_artifact(vec![]);
        // SAFETY: Every case fails frame validation before any driver handles are accessed.
        unsafe {
            let stream = CudaStream::from_c_api(42 as *mut c_void).unwrap();
            let other = CudaStream::from_c_api(43 as *mut c_void).unwrap();
            let first = CudaKernelLaunch::new(stream, []);
            let second = CudaKernelLaunch::new(other, []);
            let wrong = CudaKernelLaunch::new(stream, [7u32.into()]);
            let version = CudaVersion::CUDA_12_0;
            assert!(matches!(
                CudaKernelGraph::capture(version, &[]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "a CUDA kernel graph requires at least one launch"
            ));
            assert!(matches!(
                CudaKernelGraph::capture(version, &[(&artifact, &first), (&artifact, &second)]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "all CUDA graph launches must use the same stream"
            ));
            assert!(matches!(
                CudaKernelGraph::capture(version, &[(&artifact, &wrong)]),
                Err(Error::InvalidArgument { message, .. }) if message.contains("test_kernel")
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_graph_capture_incompatible_allocations() {
        for (context, device, memory, managed) in
            [(12, 2, 2, 0), (11, 3, 2, 0), (11, 2, 1, 0), (11, 2, 2, 1), (0, 0, 0, 0)]
        {
            let graph = capture(|responses| {
                responses.context = context;
                responses.device = device;
                responses.memory = memory;
                responses.managed = managed;
            });
            assert!(matches!(
                graph,
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA graph pointer must address device memory in the current context"
            ));
            assert!(!calls().contains(&"cuModuleLoadDataEx"));
        }
        let graph = capture(|_| set_stream(1, 0));
        assert!(matches!(
            graph,
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported"
        ));
        assert!(!calls().contains(&"cuModuleLoadDataEx"));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_invalid_outputs() {
        for (graph, executable, nodes, expected) in [
            (0, 82, 2, "CUDA driver returned a null captured graph"),
            (81, 0, 2, "CUDA driver returned a null executable graph"),
            (81, 82, 3, "CUDA graph captured 3 nodes for 2 kernel launches"),
        ] {
            let result = capture(|responses| {
                responses.graph = graph;
                responses.executable = executable;
                responses.nodes = nodes;
            });
            assert!(matches!(result, Err(Error::Internal { message, .. }) if message == expected));
            let trace = calls();
            assert_eq!(trace.contains(&"cuGraphDestroy"), graph != 0);
            assert!(!trace.contains(&"cuGraphExecDestroy"));
            assert_eq!(trace.last(), Some(&"cuModuleUnload"));
        }
    }

    #[test]
    fn test_cuda_kernel_graph_capture_rollback() {
        for operation in [
            "cuPointerGetAttributes",
            "cuModuleGetFunction",
            "cuStreamBeginCapture",
            "cuLaunchKernel",
            "cuStreamEndCapture",
            "cuGraphGetNodes",
            "cuGraphInstantiateWithFlags",
            "cuGraphUpload",
            "cuStreamSynchronize",
        ] {
            let graph = capture(|_| fail(operation, [703]));
            assert!(
                matches!(graph, Err(Error::Driver { operation: ref name, code: 703, .. }) if name == operation),
                "{operation}",
            );
            let trace = calls();
            if operation == "cuPointerGetAttributes" {
                assert!(!trace.contains(&"cuModuleLoadDataEx"));
                continue;
            }
            assert_eq!(trace.last(), Some(&"cuModuleUnload"));
            assert!(!trace.contains(&"cuGraphLaunch"));
            if operation == "cuLaunchKernel" {
                let start = trace.iter().position(|name| *name == "cuStreamBeginCapture").unwrap();
                assert_eq!(&trace[start..start + 3], ["cuStreamBeginCapture", "cuLaunchKernel", "cuStreamEndCapture"]);
            }
            if matches!(operation, "cuGraphUpload" | "cuStreamSynchronize") {
                assert!(trace.ends_with(&[
                    "cuStreamSynchronize",
                    "cuGraphExecDestroy",
                    "cuGraphDestroy",
                    "cuModuleUnload",
                ]));
            }
        }

        let graph = capture(|_| {
            fail("cuLaunchKernel", [0, 701]);
            fail("cuStreamEndCapture", [901]);
        });
        assert!(matches!(
            graph,
            Err(Error::Multiple { errors }) if matches!(
                errors.as_slice(),
                [Error::Driver { code: 701, .. }, Error::Driver { code: 901, .. }]
            )
        ));
        assert_eq!(calls().last(), Some(&"cuModuleUnload"));
    }

    #[test]
    fn test_cuda_kernel_graph_kernel_count() {
        let graph = capture(|_| {}).unwrap();
        assert_eq!(graph.kernel_count(), 2);
        assert_eq!(graph.kernels.len(), 1);
        assert_eq!(graph.bindings.len(), 1);
    }

    #[test]
    fn test_cuda_kernel_graph_launch() {
        let mut graph = capture(|_| {}).unwrap();
        let start = calls().len();
        for _ in 0..3 {
            // SAFETY: The captured graph and bindings are all owned by this thread's stub driver.
            assert_eq!(unsafe { graph.launch() }, Ok(()));
        }
        let trace = calls();
        let replay = &trace[start..];
        assert_eq!(replay.iter().filter(|&&call| call == "cuGraphLaunch").count(), 3);
        assert_eq!(replay.iter().filter(|&&call| call == "cuPointerGetAttributes").count(), 3);
        for operation in ["cuModuleLoadDataEx", "cuLaunchKernel", "cuEventCreate", "cuStreamSynchronize"] {
            assert!(!replay.contains(&operation));
        }
        assert_eq!(graph.synchronize(), Ok(()));
        assert_eq!(calls().last(), Some(&"cuStreamSynchronize"));
    }

    #[test]
    fn test_cuda_kernel_graph_launch_identity_changes() {
        let mut graph = capture(|_| {}).unwrap();
        set_stream(1, 0);
        // SAFETY: These simulated identity changes affect only the stub driver. No device access occurs.
        assert!(matches!(unsafe { graph.launch() }, Err(Error::Unavailable { .. })));
        assert!(matches!(graph.shutdown(), Err(Error::Unavailable { .. })));
        set_stream(0, 1);
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA graph context or stream identity has changed"
        ));
        set_stream(0, 0);
        let context = graph.context;
        graph.context = CudaContext::new(context.handle(), context.id() + 1, context.device());
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA graph context or stream identity has changed"
        ));
        graph.context = context;
        RESPONSES.with_borrow_mut(|responses| responses.allocation += 1);
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "a captured CUDA graph allocation has been replaced"
        ));
        assert!(!calls().contains(&"cuGraphLaunch"));
        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_graph_launch_uncertain_submission() {
        let mut graph = capture(|_| {}).unwrap();
        fail("cuGraphLaunch", [712]);
        // SAFETY: The stub simulates an uncertain submission without launching any device code.
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Submission { cause }) if matches!(*cause, Error::Driver { code: 712, .. })
        ));
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. }) if message == "a failed CUDA kernel graph cannot be replayed"
        ));
        assert_eq!(graph.shutdown(), Ok(()));
        let trace = calls();
        assert_eq!(trace.iter().filter(|&&call| call == "cuGraphLaunch").count(), 1);
        assert!(trace.ends_with(&["cuStreamSynchronize", "cuGraphExecDestroy", "cuGraphDestroy", "cuModuleUnload"]));
    }

    #[test]
    fn test_cuda_kernel_graph_launch_driver_error_before_submission() {
        let mut graph = capture(|_| {}).unwrap();
        fail("cuStreamGetId", [701]);
        // SAFETY: These simulated failures happen before this graph has submitted any work.
        assert!(matches!(unsafe { graph.launch() }, Err(Error::Driver { code: 701, .. })));
        set_stream(1, 0);
        assert!(matches!(unsafe { graph.launch() }, Err(Error::Unavailable { .. })));
        set_stream(0, 0);
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(graph.shutdown(), Ok(()));
        assert_eq!(calls().iter().filter(|&&call| call == "cuGraphLaunch").count(), 1);
    }

    #[test]
    fn test_cuda_kernel_graph_launch_asynchronous_preflight_failures() {
        for (action, operation) in [
            ("launch", "cuStreamGetId"),
            ("launch", "cuPointerGetAttributes"),
            ("synchronize", "cuStreamGetId"),
            ("shutdown", "cuStreamGetId"),
        ] {
            let mut graph = capture(|_| {}).unwrap();
            // SAFETY: The first replay uses the complete stub fixture. Later calls see an asynchronous failure.
            unsafe { graph.launch() }.unwrap();
            fail(operation, [701]);
            let result = match action {
                "launch" => unsafe { graph.launch() },
                "synchronize" => graph.synchronize(),
                "shutdown" => graph.shutdown(),
                _ => unreachable!(),
            };
            assert!(matches!(result, Err(Error::Driver { operation: ref name, code: 701, .. }) if name == operation));
            assert!(matches!(
                unsafe { graph.launch() },
                Err(Error::Unavailable { message, .. }) if message == "a failed CUDA kernel graph cannot be replayed"
            ));
            assert_eq!(graph.shutdown(), Ok(()));
            let trace = calls();
            assert_eq!(trace.iter().filter(|&&call| call == "cuGraphLaunch").count(), 1);
            assert!(trace.ends_with(&[
                "cuStreamSynchronize",
                "cuGraphExecDestroy",
                "cuGraphDestroy",
                "cuModuleUnload",
            ]));
        }
    }

    #[test]
    fn test_cuda_kernel_graph_synchronize() {
        let mut graph = capture(|_| {}).unwrap();
        let start = calls().len();
        assert_eq!(graph.synchronize(), Ok(()));
        assert_eq!(calls().len(), start);
        // SAFETY: The graph operates only on stub driver handles.
        unsafe { graph.launch() }.unwrap();
        fail("cuStreamSynchronize", [704, 705]);
        assert!(matches!(graph.synchronize(), Err(Error::Driver { code: 704, .. })));
        assert!(matches!(graph.shutdown(), Err(Error::Driver { code: 705, .. })));
        let trace = calls();
        for operation in ["cuGraphExecDestroy", "cuGraphDestroy", "cuModuleUnload", "cuCtxSynchronize"] {
            assert!(!trace.contains(&operation));
        }
        assert_eq!(graph.synchronize(), Ok(()));
        assert!(matches!(unsafe { graph.launch() }, Err(Error::Unavailable { .. })));
        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_graph_shutdown() {
        let mut graph = capture(|_| {}).unwrap();
        assert_eq!(graph.shutdown(), Ok(()));
        let trace = calls();
        assert!(trace.ends_with(&["cuGraphExecDestroy", "cuGraphDestroy", "cuModuleUnload"]));
        assert_eq!(graph.shutdown(), Ok(()));
        // SAFETY: A closed graph must reject the call without using any driver handles.
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel graph has been shut down"
        ));
        drop(graph);
        assert_eq!(calls(), trace);
    }

    #[test]
    fn test_cuda_kernel_graph_shutdown_uncertain_release() {
        for operation in ["cuGraphExecDestroy", "cuGraphDestroy", "cuModuleUnload"] {
            let mut graph = capture(|_| {}).unwrap();
            fail(operation, [709]);
            let error = graph.shutdown().unwrap_err();
            assert!(matches!(error, Error::Driver { operation: ref name, code: 709, .. } if name == operation));
            let trace = calls();
            assert_eq!(trace.last(), Some(&operation));
            assert_eq!(graph.shutdown(), Err(error));
            drop(graph);
            assert_eq!(calls(), trace);
        }
    }

    #[test]
    fn test_cuda_kernel_graph_drop() {
        let _guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        let mut graph = capture(|_| {}).unwrap();
        // SAFETY: The graph and all native handles belong to the synchronous test driver.
        unsafe { graph.launch() }.unwrap();
        drop(graph);
        assert!(calls().ends_with(&["cuStreamSynchronize", "cuGraphExecDestroy", "cuGraphDestroy", "cuModuleUnload"]));

        let mut graph = capture(|_| {}).unwrap();
        unsafe { graph.launch() }.unwrap();
        fail("cuStreamSynchronize", [777]);
        drop(graph);
        let trace = calls();
        assert_eq!(trace.last(), Some(&"cuStreamSynchronize"));
        assert!(!trace.contains(&"cuGraphExecDestroy"));
        assert!(!trace.contains(&"cuModuleUnload"));
        assert!(matches!(
            Error::take_cleanup_errors().as_slice(),
            [Error::Driver { operation, code: 777, .. }] if operation == "cuStreamSynchronize"
        ));
    }
}
