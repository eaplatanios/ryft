//! Single-stream CUDA graph capture and replay.
//!
//! [`CudaKernelGraph::capture`] records a sequence of [`CudaKernelLaunch`] frames with fixed bindings and private
//! modules. [`CudaKernelGraph::launch`] replays that sequence asynchronously. The caller keeps the stream, context and
//! device allocations alive through [`CudaKernelGraph::shutdown`].

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ptr::{self, NonNull};

use crate::drivers::{CudaContext, CudaDriver, CudaDriverApi, CudaKernelLoadError, CudaLoadedKernel, CudaUnloadError};
use crate::launches::CudaLaunchParameters;
use crate::{CudaDevicePointer, CudaKernelArtifact, CudaKernelLaunch, CudaStream, CudaVersion, Error, ffi};

/// A fixed sequence of CUDA kernel launches captured on one externally owned stream.
///
/// [`Self::capture`] checks the bindings, loads a private set of modules, records the launches and any input copies,
/// instantiates the graph and waits for its upload. The [ordinary launcher](crate::CudaKernelLauncher) cannot evict
/// these modules. Neither the launch frames nor the original artifact bytes need to outlive capture. The stream and
/// caller-supplied device allocations are borrowed for `'o`, including the arrays that
/// [tensor maps](crate::CudaTensorMap) address. Keep the owning context current on this thread. The graph owns any
/// temporary storage needed to preserve partially overlapping inputs.
///
/// Each [`Self::launch`] enqueues the same commands, pointers, scalars and tensor maps. You can update metadata, state
/// and weights in place on the captured stream. To change a device address or an argument passed by value, capture a
/// replacement graph. Stop submitting to the old graph and [shut it down](Self::shutdown) before reclaiming its
/// resources. A failed replacement leaves the original graph intact.
///
/// Replay is asynchronous. Wait with [`Self::synchronize`] before consuming results on the host. Prefer explicit
/// shutdown, which drains outstanding work and reports errors directly. Dropping an open graph attempts the same
/// cleanup and records failures for [`Error::take_cleanup_errors`]. A failed wait never permits early module unload.
///
/// Nsight Systems records a correlation identifier of zero for every kernel of an uploaded graph. To separate the
/// kernels of a node-level trace, use the graph and node identifiers.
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

    /// Private storage shared by the stream-ordered input copies of all launches.
    scratch: Option<u64>,

    /// Number of logical launches supplied to capture.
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
    /// Captures the non-empty sequence of `launches` in order without executing their kernels. All launches must use
    /// the same explicit stream. This operation waits for the upload and any earlier work on that stream. It does not
    /// synchronize the entire context.
    ///
    /// When an automatically split map needs input snapshots, capture reserves temporary device storage once and
    /// records each copy immediately before the corresponding kernel. Every replay reads the current input values,
    /// including updates made by preceding kernels. [`Self::kernel_count`] counts each supplied launch once, even if
    /// capture records several sections and copies for it.
    ///
    /// # Errors
    ///
    /// Returns an error if the required driver or graph functions are unavailable, a launch has an invalid argument,
    /// target, stream or device allocation, or the driver fails to prepare, capture or upload the graph. Each loaded
    /// function must also support its launch as described on
    /// [`CudaKernelLauncher::resources`](crate::CudaKernelLauncher::resources).
    /// The ordinary launcher and XLA provider still reject externally capturing streams.
    ///
    /// # Safety
    ///
    /// The caller supplies external CUDA resources. Uphold the image, ABI and argument requirements of
    /// [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch) for each command. Use a single live,
    /// exclusively controlled non-default stream and device allocations from its context. Exclude competing capture,
    /// stream submissions and context teardown throughout capture. Do not use managed, peer or host-mapped memory.
    /// The driver checks identities but cannot verify pointer bounds or kernel behavior.
    ///
    /// Keep the context, stream and allocations alive until successful shutdown or successful destruction, including
    /// after any submission error. Keep the context current and exclude concurrent stream capture when releasing the
    /// graph, including on drop. If cleanup cannot establish completion or destroy a graph, retain the affected
    /// resources until the external owner tears down the context. This includes failures reported during rollback
    /// or by [`Error::take_cleanup_errors`].
    ///
    /// # Examples
    ///
    /// Capture a gather followed by an update that reads the gathered values and adds them to a running total. Both
    /// replays use the same buffers. The second update sees the total written by the first. The caller must uphold the
    /// capture and [replay](Self::launch) contracts for both steps, including on early return.
    ///
    /// ```no_run
    /// use ryft_cuda::{CudaKernelArtifact, CudaKernelGraph, CudaKernelLaunch, CudaVersion, Error};
    ///
    /// unsafe fn accumulate_twice<'o>(
    ///     version: CudaVersion,
    ///     gather: &CudaKernelArtifact,
    ///     read: &CudaKernelLaunch<'o>,
    ///     update: &CudaKernelArtifact,
    ///     write: &CudaKernelLaunch<'o>,
    /// ) -> Result<(), Error> {
    ///     // SAFETY: The caller supplies trusted kernels and matching frames on one exclusive stream.
    ///     let mut graph = unsafe { CudaKernelGraph::capture(version, &[(gather, read), (update, write)]) }?;
    ///
    ///     // SAFETY: The caller retains valid bindings for both steps. Stream order protects the shared total.
    ///     unsafe {
    ///         graph.launch()?;
    ///         graph.launch()?;
    ///     }
    ///
    ///     graph.shutdown()
    /// }
    /// ```
    pub unsafe fn capture(
        cuda_version: CudaVersion,
        launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)],
    ) -> Result<Self, Error> {
        let stream = Self::validate_launches(launches)?;
        let driver = CudaDriver::load(cuda_version)?;

        // SAFETY: The caller supplies the live stream, bindings and executable contracts for the validated launches.
        unsafe { Self::capture_with_driver(driver, stream, launches) }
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
            scratch: None,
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
                // A tensor map embeds the address of its array, so every replay also accesses that array.
                if let Some(pointer) = argument.device_pointer()
                    && let Entry::Vacant(entry) = bindings.entry(pointer)
                {
                    entry.insert(graph.allocation_id(pointer)?);
                }
            }
        }

        graph.bindings = bindings.into_iter().collect();

        // SAFETY: All targets and bindings have been validated. The caller controls the stream and guarantees
        // trusted images and matching kernel signatures.
        if let Err(error) = unsafe { graph.record(launches) } {
            return Err(match graph.shutdown() {
                Ok(()) => error,
                Err(cleanup) => Error::combine(vec![error, cleanup]).unwrap(),
            });
        }

        Ok(graph)
    }

    /// Returns the number of launches supplied to capture. A map split into sections counts as one launch.
    pub fn kernel_count(&self) -> usize {
        self.kernel_count
    }

    /// Enqueues one replay on the captured stream. Repeated launches are ordered on that stream, including when they
    /// update the same state. No module cache, completion event or workspace is allocated on replay.
    ///
    /// # Errors
    ///
    /// Returns an error before submission for a closed or failed graph, a capturing or mismatched stream, or changed
    /// allocation identities. [`Error::Submission`] means the graph may have executed. Retrying could duplicate writes,
    /// so subsequent launches of that graph are rejected. A driver error during preflight with earlier work outstanding
    /// likewise disables replay, since it may report an asynchronous failure.
    ///
    /// # Safety
    ///
    /// The caller controls the external stream and allocations. All [`Self::capture`] obligations still apply. Ensure
    /// that the current contents of all device buffers, including indirect indices and lengths, satisfy the kernels'
    /// access requirements, and order conflicting accesses against this submission.
    pub unsafe fn launch(&mut self) -> Result<(), Error> {
        match self.state {
            State::Ready => {}
            State::Failed => return Err(Error::unavailable("a failed CUDA kernel graph cannot be replayed")),
            State::Closed | State::Uncertain(_) => {
                return Err(Error::unavailable("CUDA kernel graph has been shut down"));
            }
        }

        let stream = self.preflight(true)?;
        let executable = self.executable.unwrap();
        self.pending = true;

        // SAFETY: The executable, modules and bindings are retained until completion and the stream is current.
        let result = unsafe { (self.api.graph_launch())(executable.as_ptr(), stream) };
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

    /// Stops replay, waits for submitted work, destroys the executable and source graph, then releases the temporary
    /// storage and modules. Repeated calls after successful shutdown are harmless.
    ///
    /// # Errors
    ///
    /// A failure before destruction leaves all resources available for a later shutdown attempt. A failed destroy,
    /// release or unload is terminal. No uncertain handle is used again, and the external context owner must reclaim
    /// the remaining native resources. Calling shutdown again returns the same terminal error.
    pub fn shutdown(&mut self) -> Result<(), Error> {
        match &self.state {
            State::Ready | State::Failed => {}
            State::Closed => return Ok(()),
            State::Uncertain(error) => return Err(error.clone()),
        }

        if self.executable.is_some() || self.graph.is_some() || !self.kernels.is_empty() {
            let stream = self.preflight(false)?;
            if self.pending {
                self.drain(stream)?;
            }

            if let Err(error) = self.destroy(stream) {
                self.state = State::Uncertain(error.clone());
                return Err(error);
            }
        }

        self.state = State::Closed;
        Ok(())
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

    /// Returns the permanent allocation ID after verifying that the address belongs to this graph's device and context.
    /// CUDA can return zeroed attributes for an address it does not recognize.
    fn allocation_id(&self, pointer: CudaDevicePointer<'o>) -> Result<u64, Error> {
        // SAFETY: The caller keeps every borrowed graph allocation live through shutdown.
        let address = unsafe { pointer.to_c_api() }.addr() as u64;
        self.driver.allocation_id(&self.api, self.context, address)?.ok_or_else(|| {
            Error::invalid_argument("CUDA graph pointer must address device memory in the current context")
        })
    }

    /// Records the prepared copies and launches, then instantiates and uploads the graph.
    ///
    /// # Safety
    ///
    /// All frames, bindings and devices must have passed capture validation. The image and ABI requirements of
    /// [`Self::capture`] apply. The current context and stream must stay under exclusive control through capture.
    unsafe fn record(&mut self, launches: &[(&CudaKernelArtifact, &CudaKernelLaunch<'o>)]) -> Result<(), Error> {
        let mut modules = HashMap::new();
        let mut prepared = Vec::with_capacity(launches.len());
        let mut scratch_bytes = 0;
        let mut nodes = 0;

        for (artifact, launch) in launches {
            let index = match modules.entry(artifact.content_address()) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    // SAFETY: The caller supplies complete, trusted images. The context is current and capture
                    // does not begin until every module has loaded.
                    let kernel =
                        unsafe { self.driver.load_kernel(self.context, artifact) }.map_err(|error| match error {
                            CudaKernelLoadError::NoModule(error) | CudaKernelLoadError::Uncertain(error) => error,
                        })?;

                    self.kernels.push(kernel);
                    *entry.insert(self.kernels.len() - 1)
                }
            };

            // Variants of one image share its module but can request different blocks or clusters.
            self.kernels[index].resources(artifact)?;

            let parameters = CudaLaunchParameters::new(artifact, launch)?;
            scratch_bytes = scratch_bytes.max(parameters.scratch_bytes());
            prepared.push((index, artifact.launch_dimensions(), parameters));
        }

        let stream = self.checked_stream()?;
        if scratch_bytes != 0 {
            // Every kernel finishes before the next one's input copies on this stream. Allocate once before
            // capture so graph replays only refresh the data and never allocate.
            // SAFETY: The validated stream stays live through graph destruction and scratch release.
            self.scratch = Some(unsafe { self.driver.allocate_scratch(stream, scratch_bytes)? });
        }

        let mut captured = ptr::null_mut();
        let mut result = Ok(());

        // SAFETY: The caller exclusively controls this validated, non-capturing stream on the current thread.
        let begin = unsafe { (self.api.stream_begin_capture())(stream, ffi::STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        self.driver.api().validate_status(begin, "cuStreamBeginCapture")?;

        // Always end capture, including after the first failed submission. Defer diagnostics, allocation and
        // resource release until the stream has left capture mode.
        for (index, dimensions, parameters) in &mut prepared {
            // SAFETY: Each module is retained, each frame was validated and this stream orders all uses
            // of the shared allocation. Every replay refreshes each input after any preceding writes.
            let submission = unsafe {
                self.driver
                    .submit(&self.kernels[*index], *dimensions, stream, parameters, self.scratch.unwrap_or(0))
            };

            match submission {
                Ok(count) => nodes += count,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            }
        }

        // SAFETY: This thread began the capture and supplies a valid output slot, including on invalidation.
        let end = unsafe { (self.api.stream_end_capture())(stream, &mut captured) };
        if end == ffi::SUCCESS {
            self.graph = NonNull::new(captured);
        }

        let api = self.driver.api();
        let errors = [result.map_err(|error| error.into_error(api)), api.validate_status(end, "cuStreamEndCapture")];
        if let Some(error) = Error::combine(errors.into_iter().filter_map(Result::err).collect()) {
            return Err(error);
        }

        let graph = self.graph.ok_or_else(|| Error::internal("CUDA driver returned a null captured graph"))?;
        let mut count = 0;

        // SAFETY: Capture produced a live graph. A null node array requests just the node count.
        let status = unsafe { (self.api.graph_get_nodes())(graph.as_ptr(), ptr::null_mut(), &mut count) };
        api.validate_status(status, "cuGraphGetNodes")?;

        if count != nodes {
            return Err(Error::internal(format!("CUDA graph captured {count} nodes but expected {nodes}")));
        }

        let mut executable = ptr::null_mut();

        // SAFETY: The graph and output slot are live. Zero flags request ordinary host-initiated replay.
        let status = unsafe { (self.api.graph_instantiate())(&mut executable, graph.as_ptr(), 0) };
        api.validate_status(status, "cuGraphInstantiateWithFlags")?;

        let executable =
            NonNull::new(executable).ok_or_else(|| Error::internal("CUDA driver returned a null executable graph"))?;
        self.executable = Some(executable);
        self.pending = true;

        // SAFETY: The executable belongs to this context, and the stream has finished capture.
        let status = unsafe { (self.api.graph_upload())(executable.as_ptr(), stream) };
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

    /// CUDA queries can report asynchronous failures from a previous submission. If work is pending, a driver failure
    /// during preflight therefore forbids another launch, even before reaching a stream wait. A local rejection (e.g.,
    /// an active external capture) can be retried after its cause is resolved.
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

    /// Waits for this stream, preserving the completion obligation on failure.
    fn drain(&mut self, stream: *mut ffi::CUstream_st) -> Result<(), Error> {
        // SAFETY: Only a previously checked stream can reach this function. Capture has ended.
        let status = unsafe { self.api.stream_synchronize()(stream) };
        if let Err(error) = self.driver.api().validate_status(status, "cuStreamSynchronize") {
            self.state = State::Failed;
            return Err(error);
        }

        self.pending = false;
        Ok(())
    }

    /// Retires each handle once. An uncertain graph may still reference every module, so stop before unloading.
    fn destroy(&mut self, stream: *mut ffi::CUstream_st) -> Result<(), Error> {
        if let Some(executable) = self.executable.take() {
            // SAFETY: Upload and all submissions are complete. Only this graph owns the executable.
            let result = unsafe { self.api.graph_exec_destroy()(executable.as_ptr()) };
            self.driver.api().validate_status(result, "cuGraphExecDestroy")?;
        }

        if let Some(graph) = self.graph.take() {
            // SAFETY: No executable depends on the graph and the handle has never been passed to destroy.
            let result = unsafe { self.api.graph_destroy()(graph.as_ptr()) };
            self.driver.api().validate_status(result, "cuGraphDestroy")?;
        }

        let mut errors = Vec::new();
        if let Some(scratch) = self.scratch.take() {
            // SAFETY: The allocation belongs to this stream and no executable can use it again.
            errors.extend(unsafe { self.driver.free_scratch(stream, scratch) }.err());
        }

        for kernel in self.kernels.drain(..) {
            // SAFETY: Neither graph handles nor pending work refer to these privately loaded modules.
            if let Err(CudaUnloadError::Uncertain(error) | CudaUnloadError::Unloaded(error)) =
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

#[cfg(test)]
pub(super) mod tests {
    use std::cell::RefCell;
    use std::ffi::c_void;

    #[cfg(feature = "cutile")]
    use std::time::Instant;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "cutile")]
    use ryft_core::{Array, ArrayType, DataType};
    #[cfg(feature = "cutile")]
    use ryft_kernels::{KernelDefinition, KernelSchedule};
    #[cfg(feature = "cutile")]
    use ryft_macros::kernel;

    use crate::drivers::tests::{calls, captured_scalars, fail, graph_driver, record, set_stream};
    use crate::launches::tests::{test_device_pointer, test_stream, test_tensor_map};
    use crate::tests::{CLEANUP_ERROR_TEST_LOCK, test_artifact};
    use crate::{CudaKernelParameterType, CudaScalarType};

    #[cfg(feature = "cutile")]
    use crate::kernels::cutile::tests::{fixture_output_for, split_copy};
    #[cfg(feature = "cutile")]
    use crate::kernels::cutile::{CompiledKernel, Compiler, Options, Target};
    #[cfg(feature = "cutile")]
    use crate::launchers::tests::TestContext;
    #[cfg(feature = "cutile")]
    use crate::launches::tests::{shifted_copy, shifted_sum};
    #[cfg(feature = "cutile")]
    use crate::{CudaKernelArgument, CudaKernelLauncher, CudaKernelParameterBinding};

    use super::*;

    /// Native responses for graph entry points. The ordinary driver fixture supplies the owning context, stream,
    /// kernel, error details and all recorded call order.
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
            b"cuPointerGetAttributes" => pointer_get_attributes as ffi::CuPointerGetAttributes as *mut c_void,
            b"cuStreamBeginCapture" => stream_begin_capture as ffi::CuStreamBeginCapture as *mut c_void,
            b"cuStreamEndCapture" => stream_end_capture as ffi::CuStreamEndCapture as *mut c_void,
            b"cuGraphGetNodes" => graph_get_nodes as ffi::CuGraphGetNodes as *mut c_void,
            b"cuGraphInstantiateWithFlags" => graph_instantiate as ffi::CuGraphInstantiateWithFlags as *mut c_void,
            b"cuGraphUpload" => graph_upload as ffi::CuGraphUpload as *mut c_void,
            b"cuGraphLaunch" => graph_launch as ffi::CuGraphLaunch as *mut c_void,
            b"cuStreamSynchronize" => stream_synchronize as ffi::CuStreamSynchronize as *mut c_void,
            b"cuGraphExecDestroy" => graph_exec_destroy as ffi::CuGraphExecDestroy as *mut c_void,
            b"cuGraphDestroy" => graph_destroy as ffi::CuGraphDestroy as *mut c_void,
            _ => return None,
        })
    }

    /// Returns a synthetic allocation's attributes in the order requested by [`CudaDriver::allocation_id`].
    ///
    /// # Safety
    ///
    /// `attributes` and `outputs` must each contain `count` entries. Each output must point to writable storage of the
    /// type selected by its corresponding CUDA attribute.
    unsafe extern "C" fn pointer_get_attributes(
        count: u32,
        attributes: *mut i32,
        outputs: *mut *mut c_void,
        address: u64,
    ) -> i32 {
        if count != 5 || !matches!(address, 100 | 0x1000000 | 0x1000010 | 0x1000020 | 0x1200000 | 0x1600000 | 0x1600010)
        {
            return 1;
        }

        RESPONSES.with_borrow(|responses| {
            // SAFETY: The caller supplies an array with exactly the five entries checked above.
            if unsafe { std::slice::from_raw_parts(attributes, 5) } != [1, 2, 9, 7, 8] {
                return 1;
            }

            // SAFETY: The checked attribute order fixes the types of the five output slots.
            unsafe {
                *(*outputs).cast::<*mut ffi::CUctx_st>() = responses.context as *mut _;
                *(*outputs.add(1)).cast::<u32>() = responses.memory;
                *(*outputs.add(2)).cast::<i32>() = responses.device;
                *(*outputs.add(3)).cast::<u64>() = responses.allocation;
                *(*outputs.add(4)).cast::<u32>() = responses.managed;
            }
            record("cuPointerGetAttributes")
        })
    }

    /// Starts capture on the simulated stream in thread-local mode.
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

    /// Ends capture, including on failure, and supplies the source graph on success.
    ///
    /// # Safety
    ///
    /// `graph` must point to a writable source graph handle.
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

    /// Checks that only the node count was requested and returns the simulated count.
    ///
    /// # Safety
    ///
    /// `count` must point to a writable node count.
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

    /// Returns the simulated executable for the captured source graph.
    ///
    /// # Safety
    ///
    /// `executable` must point to a writable executable graph handle.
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

    /// Records an upload on the simulated stream.
    unsafe extern "C" fn graph_upload(executable: *mut ffi::CUgraphExec_st, stream: *mut ffi::CUstream_st) -> i32 {
        if executable.addr() != 82 || stream.addr() != 42 {
            return 1;
        }
        record("cuGraphUpload")
    }

    /// Records a replay on the simulated stream.
    unsafe extern "C" fn graph_launch(executable: *mut ffi::CUgraphExec_st, stream: *mut ffi::CUstream_st) -> i32 {
        if executable.addr() != 82 || stream.addr() != 42 {
            return 1;
        }
        record("cuGraphLaunch")
    }

    /// Records a wait on the simulated stream.
    unsafe extern "C" fn stream_synchronize(stream: *mut ffi::CUstream_st) -> i32 {
        if stream.addr() != 42 {
            return 1;
        }
        record("cuStreamSynchronize")
    }

    /// Records destruction of the simulated executable.
    unsafe extern "C" fn graph_exec_destroy(executable: *mut ffi::CUgraphExec_st) -> i32 {
        if executable.addr() != 82 {
            return 1;
        }
        record("cuGraphExecDestroy")
    }

    /// Records destruction of the simulated source graph.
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
        let driver = graph_driver(&artifact);
        RESPONSES.with_borrow_mut(|responses| {
            *responses = Responses::default();
            inject(responses);
        });

        let stream = test_stream(42);
        let pointer = test_device_pointer(100);
        let first = CudaKernelLaunch::new(stream, [pointer.into(), 3u32.into()]);
        let second = CudaKernelLaunch::new(stream, [pointer.into(), 4u32.into()]);
        let launches = [(&artifact, &first), (&artifact, &second)];
        let stream = CudaKernelGraph::validate_launches(&launches)?;

        // SAFETY: No kernel executes. Both validated launch frames remain live throughout recording.
        unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) }
    }

    /// Four rows of 128 integers in each of the weight, intermediate and state buffers.
    #[cfg(feature = "cutile")]
    const WORDS: usize = 4 * 128;

    #[cfg(feature = "cutile")]
    impl TestContext {
        /// Returns device-wide free bytes. Changes also include module loads and unrelated device activity.
        fn free_bytes(&self) -> usize {
            let (mut free, mut total) = (0, 0);

            // SAFETY: Both output slots hold a native size and the fixture's context is current.
            unsafe {
                let info = self.load::<unsafe extern "C" fn(*mut usize, *mut usize) -> i32>(c"cuMemGetInfo_v2");
                assert_eq!(info(&mut free, &mut total), 0);
            }

            free
        }

        /// Uses the compiler's physical argument order, including any scalar descriptors.
        pub(crate) fn frame<'o>(
            &'o self,
            kernel: &CompiledKernel,
            arrays: &[CudaDevicePointer<'o>],
        ) -> CudaKernelLaunch<'o> {
            assert_eq!(kernel.parameter_types().len(), arrays.len());
            let arguments = kernel.arguments().iter().map(|binding| match *binding {
                CudaKernelParameterBinding::Array(index) => CudaKernelArgument::from(arrays[index]),
                CudaKernelParameterBinding::Scalar(value) => CudaKernelArgument::from(value),
                CudaKernelParameterBinding::TensorMap { .. } => unreachable!(),
            });
            CudaKernelLaunch::new(self.stream(), arguments.collect::<Vec<_>>())
        }

        /// External capture must prevent both replay and destruction without invalidating the graph.
        fn check_capture_rejection(&self, graph: &mut CudaKernelGraph<'_>) {
            // SAFETY: This test has exclusive use of the live stream and ends capture on the initiating thread.
            unsafe {
                let begin = self.load::<unsafe extern "C" fn(*mut c_void, i32) -> i32>(c"cuStreamBeginCapture_v2");
                let end =
                    self.load::<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>(c"cuStreamEndCapture");
                let destroy = self.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuGraphDestroy");

                let mut external = std::ptr::null_mut();
                assert_eq!(begin(self.stream().to_c_api(), ffi::STREAM_CAPTURE_MODE_THREAD_LOCAL), 0);
                let launch = graph.launch();
                let shutdown = graph.shutdown();

                // End capture before asserting or dropping any CUDA resources.
                assert_eq!(end(self.stream().to_c_api(), &mut external), 0);
                assert_eq!(destroy(external), 0);

                for result in [launch, shutdown] {
                    assert!(matches!(
                        result,
                        Err(Error::Unavailable { message, .. })
                            if message == "CUDA kernel launches on capturing streams are unsupported",
                    ));
                }
            }
        }
    }

    /// Returns a gather controlled by resident row indices and an in-place update of the running state.
    #[cfg(feature = "cutile")]
    fn definitions() -> [KernelDefinition; 2] {
        #[kernel(crate = "ryft_kernels", grid(i = 4))]
        fn gather(
            #[input(data_type = I32, rank = 1, block = [1], index = [i])] rows: &Array,
            #[input(data_type = I32, rank = 2)] weights: &Array,
            #[output(data_type = I32, shape = [4, 128], block = [1, 128], index = [i, 0])] output: &mut Array,
        ) {
            let row = rows.index(0, 0).load();
            output.index(0, 0).store(weights.dynamic_index(0, row).load());
        }

        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn update(
            #[input(data_type = I32, rank = 2, block = [2, 128], index = [i, 0])] values: &Array,
            #[inout(data_type = I32, rank = 2, block = [2, 128], index = [i, 0])] state: &mut Array,
        ) {
            state.store(state.load() + values.load());
        }

        let rows = ArrayType::new_static(DataType::I32, [4]);
        let matrix = ArrayType::new_static(DataType::I32, [4, 128]);
        [gather::definition(&rows, &matrix).unwrap(), update::definition(&matrix, &matrix).unwrap()]
    }

    /// Changes row indices and includes two readers of the same row.
    #[cfg(feature = "cutile")]
    fn routes(step: usize) -> [i32; 4] {
        let row = (step % 4) as i32;
        [row, 3 - row, row, (row + 1) % 4]
    }

    /// Distinguishes every row, column and weight generation using exactly representable values.
    #[cfg(feature = "cutile")]
    fn weights(generation: i32) -> [i32; WORDS] {
        std::array::from_fn(|index| generation * 1000 + index as i32)
    }

    /// Computes the reference without using the kernel bodies or a device readback.
    #[cfg(feature = "cutile")]
    fn advance(state: &mut [i32; WORDS], weights: &[i32; WORDS], rows: [i32; 4]) {
        for (index, value) in state.iter_mut().enumerate() {
            *value += weights[rows[index / 128] as usize * 128 + index % 128];
        }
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
        assert_eq!(captured_scalars(), [3, 4]);
        assert!(!trace.contains(&"cuEventCreate"));
        assert!(!trace.contains(&"cuCtxSynchronize"));

        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_tensor_map() {
        let artifact = test_artifact(vec![
            CudaKernelParameterType::TensorMap,
            CudaKernelParameterType::Scalar(CudaScalarType::U32),
        ]);
        let launch = CudaKernelLaunch::new(test_stream(42), [test_tensor_map(100).into(), 3u32.into()]);
        let launches = [(&artifact, &launch)];
        let stream = CudaKernelGraph::validate_launches(&launches).unwrap();
        let driver = graph_driver(&artifact);
        RESPONSES.with_borrow_mut(|responses| *responses = Responses { nodes: 1, ..Responses::default() });

        // SAFETY: Only the mock driver receives this validated synthetic frame.
        let mut graph = unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) }.unwrap();
        assert_eq!(captured_scalars(), [3]);
        assert_eq!(unsafe { graph.launch() }, Ok(()));

        // Replacing the allocation that the descriptor addresses invalidates the graph.
        RESPONSES.with_borrow_mut(|responses| responses.allocation += 1);
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "a captured CUDA graph allocation has been replaced",
        ));
        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_cluster() {
        let artifact = test_artifact(Vec::new()).with_cluster([2, 1, 1]).unwrap();
        let launch = CudaKernelLaunch::new(test_stream(42), []);
        let launches = [(&artifact, &launch)];
        let stream = CudaKernelGraph::validate_launches(&launches).unwrap();
        let driver = graph_driver(&artifact);

        // SAFETY: The mock driver loads a function without clusters, so nothing is ever enqueued.
        assert!(matches!(
            unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) },
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `test_kernel` declares a cluster of [2, 1, 1] blocks, but its loaded function \
                     requires [1, 1, 1]",
        ));
        assert!(!calls().contains(&"cuStreamBeginCapture"));
        assert_eq!(calls().last(), Some(&"cuModuleUnload"));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_kernel_graph_capture_shifted_copy() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let right = shifted_copy(1 << 20, 0x1000000, 0x1000010);
        let left = shifted_copy(1 << 20, 0x1000010, 0x1000000);
        let distant = shifted_copy(1 << 20, 0x1000000, 0x1200000);
        let launches = [(artifact, &right), (artifact, &left), (artifact, &distant)];
        let stream = CudaKernelGraph::validate_launches(&launches).unwrap();

        RESPONSES.with_borrow_mut(|responses| *responses = Responses { nodes: 20, ..Responses::default() });
        let driver = graph_driver(artifact);

        // SAFETY: Only the mock driver receives these validated synthetic frames.
        let mut graph = unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) }.unwrap();
        assert_eq!(graph.kernel_count(), 3);
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(graph.shutdown(), Ok(()));

        let trace = calls();
        let start = trace.iter().position(|name| *name == "cuMemAllocAsync").unwrap();

        // Both short shifts share the allocation. The final shift can run all four sections without copies.
        let mut expected = vec!["cuMemAllocAsync", "cuStreamBeginCapture"];
        expected.extend(["cuMemcpyDtoDAsync", "cuLaunchKernel"].repeat(8));
        expected.extend(["cuLaunchKernel"; 4]);
        expected.push("cuStreamEndCapture");
        assert_eq!(&trace[start..start + expected.len()], expected);
        assert_eq!(trace.iter().filter(|&&call| call == "cuMemAllocAsync").count(), 1);
        assert!(trace.ends_with(&["cuGraphExecDestroy", "cuGraphDestroy", "cuMemFreeAsync", "cuModuleUnload"]));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_kernel_graph_capture_second_copy_failure() {
        let (output, launch) = shifted_sum();
        let launches = [(output.artifact(), &launch)];
        let stream = CudaKernelGraph::validate_launches(&launches).unwrap();

        RESPONSES.with_borrow_mut(|responses| *responses = Responses::default());
        let driver = graph_driver(output.artifact());
        fail("cuMemcpyDtoDAsync", [ffi::SUCCESS, 703]);

        // SAFETY: The mock driver receives a validated frame and never dereferences the device addresses.
        let result = unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) };
        assert!(matches!(result, Err(Error::Driver { operation, code: 703, .. }) if operation == "cuMemcpyDtoDAsync"));

        // The first copy is already recorded. Close capture before rolling back the graph and its shared allocation.
        let trace = calls();
        let start = trace.iter().position(|name| *name == "cuStreamBeginCapture").unwrap();
        assert_eq!(
            &trace[start..start + 4],
            ["cuStreamBeginCapture", "cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync", "cuStreamEndCapture"],
        );
        assert!(!trace.contains(&"cuLaunchKernel"));
        assert_eq!(trace.iter().filter(|&&call| call == "cuMemFreeAsync").count(), 1);
        assert!(trace.ends_with(&["cuGraphDestroy", "cuMemFreeAsync", "cuModuleUnload"]));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_invalid_frames() {
        let artifact = test_artifact(vec![]);
        let first = CudaKernelLaunch::new(test_stream(42), []);
        let second = CudaKernelLaunch::new(test_stream(43), []);
        let wrong = CudaKernelLaunch::new(first.stream(), [7u32.into()]);
        let version = CudaVersion::CUDA_12_0;

        // SAFETY: Every case fails frame validation before any driver handles are accessed.
        unsafe {
            assert!(matches!(
                CudaKernelGraph::capture(version, &[]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "a CUDA kernel graph requires at least one launch",
            ));
            assert!(matches!(
                CudaKernelGraph::capture(version, &[(&artifact, &first), (&artifact, &second)]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "all CUDA graph launches must use the same stream",
            ));
            assert!(matches!(
                CudaKernelGraph::capture(version, &[(&artifact, &wrong)]),
                Err(Error::InvalidArgument { message, .. })
                    if message == "invalid argument count for CUDA kernel `test_kernel`: expected 0, got 1",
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
                    if message == "CUDA graph pointer must address device memory in the current context",
            ));
            assert!(!calls().contains(&"cuModuleLoadDataEx"));
        }

        let graph = capture(|_| set_stream(1, 0));
        assert!(matches!(
            graph,
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
        assert!(!calls().contains(&"cuModuleLoadDataEx"));
    }

    #[test]
    fn test_cuda_kernel_graph_capture_invalid_outputs() {
        for (graph, executable, nodes, expected) in [
            (0, 82, 2, "CUDA driver returned a null captured graph"),
            (81, 0, 2, "CUDA driver returned a null executable graph"),
            (81, 82, 3, "CUDA graph captured 3 nodes but expected 2"),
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
            fail("cuModuleUnload", [709]);
        });
        assert!(matches!(
            graph,
            Err(Error::Multiple { errors }) if matches!(
                errors.as_slice(),
                [Error::Driver { code: 701, .. }, Error::Driver { code: 901, .. }, Error::Driver { code: 709, .. }],
            ),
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
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
        assert!(matches!(
            graph.shutdown(),
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));

        set_stream(0, 1);
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA graph context or stream identity has changed",
        ));

        set_stream(0, 0);
        let context = graph.context;
        graph.context = CudaContext::new(context.handle(), context.id() + 1, context.device());
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA graph context or stream identity has changed",
        ));
        graph.context = context;

        RESPONSES.with_borrow_mut(|responses| responses.allocation += 1);
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "a captured CUDA graph allocation has been replaced",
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
            Err(Error::Submission { cause }) if matches!(*cause, Error::Driver { code: 712, .. }),
        ));
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. }) if message == "a failed CUDA kernel graph cannot be replayed",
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
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));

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
                Err(Error::Unavailable { message, .. }) if message == "a failed CUDA kernel graph cannot be replayed",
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

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_kernel_graph_launch_interpreted_workload() {
        let [gather, update] = definitions();
        let first = fixture_output_for(&gather.verify().unwrap());
        let second = fixture_output_for(&update.verify().unwrap());
        assert_eq!(first.artifact().launch_dimensions().grid(), [4, 1, 1]);
        assert_eq!(second.artifact().launch_dimensions().grid(), [2, 1, 1]);

        let weights = weights(1);
        let matrix = Array::matrix(4, 128, weights.to_vec()).unwrap();
        let mut state = Array::matrix(4, 128, vec![0i32; WORDS]).unwrap();
        let mut expected = [0; WORDS];

        for step in 0..4 {
            let rows = routes(step);
            let inputs = vec![Array::vector(rows.to_vec()).unwrap(), matrix.clone()];
            let values = gather.interpret(inputs, 4).unwrap().remove(0);
            state = update.interpret(vec![values, state], 2).unwrap().remove(0);

            advance(&mut expected, &weights, rows);
            assert_eq!(state.elements::<i32>().unwrap(), expected.to_vec());
        }
    }

    // Compare a captured gather followed by an ordinary update to a graph of both kernels and to the uncaptured
    // pair. The grids distinguish the kernels in device traces even though their entry point names are identical.
    #[cfg(feature = "cutile")]
    #[test]
    #[ignore = "requires a CUDA device and tileiras"]
    fn test_cuda_kernel_graph_launch_gpu() {
        /// Device storage of one fixed-size integer array, owned until every graph that borrows it has retired.
        struct Buffer<'o, const N: usize> {
            /// Isolated CUDA context that owns this allocation.
            context: &'o TestContext,

            /// Device address returned by `cuMemAlloc_v2`.
            address: u64,
        }

        impl<'o, const N: usize> Buffer<'o, N> {
            /// Allocates one array in the fixture's current context.
            fn new(context: &'o TestContext) -> Self {
                let mut address = 0;

                // SAFETY: The context is current and the output slot holds a CUDA device address.
                unsafe {
                    let allocate = context.load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(c"cuMemAlloc_v2");
                    assert_eq!(allocate(&mut address, size_of::<[i32; N]>()), 0);
                }

                Self { context, address }
            }

            /// Borrows this allocation for an explicit launch or capture.
            fn pointer(&self) -> CudaDevicePointer<'_> {
                // SAFETY: The fixture owns this allocation through every use of the borrowed pointer.
                unsafe { CudaDevicePointer::from_c_api(self.address as usize as *mut c_void) }.unwrap()
            }

            /// Writes between completed steps. Wait for any staged copy on the default stream before submitting work on
            /// the fixture's independent non-blocking stream.
            fn write(&self, values: &[i32; N]) {
                // SAFETY: Both arrays have exactly N elements and remain live through synchronization.
                unsafe {
                    let copy =
                        self.context.load::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(c"cuMemcpyHtoD_v2");
                    assert_eq!(copy(self.address, values.as_ptr().cast(), size_of_val(values)), 0);

                    let wait = self.context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize");
                    assert_eq!(wait(std::ptr::null_mut()), 0);
                }
            }

            /// Reads a prefix only after the stream has completed. Distinct short copies bracket trace intervals.
            fn read(&self, words: usize) -> Vec<i32> {
                assert!(words <= N);
                let mut values = vec![0i32; words];

                // SAFETY: The length check bounds the copy and the stream query confirms device completion.
                unsafe {
                    let query = self.context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamQuery");
                    assert_eq!(query(self.context.stream().to_c_api()), 0);

                    let copy =
                        self.context.load::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(c"cuMemcpyDtoH_v2");
                    assert_eq!(copy(values.as_mut_ptr().cast(), self.address, size_of_val(values.as_slice())), 0);
                }

                values
            }
        }

        impl<const N: usize> Drop for Buffer<'_, N> {
            fn drop(&mut self) {
                // The fixture destroys the context and its allocations on panic, including on a sticky CUDA error.
                if !std::thread::panicking() {
                    // SAFETY: The fixture completed all launches and released every graph using this allocation.
                    unsafe {
                        let free = self.context.load::<unsafe extern "C" fn(u64) -> i32>(c"cuMemFree_v2");
                        assert_eq!(free(self.address), 0);
                    }
                }
            }
        }

        let _guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());

        let context = TestContext::new().expect("CUDA device required for the graph execution test");
        let target = Target::new(context.capability() / 10, context.capability() % 10).unwrap();
        let compiler = Compiler::from_env();
        let [gather, update] = definitions().map(|definition| {
            definition
                .verify()
                .unwrap()
                .compile(&compiler, &target, &Options::default(), &KernelSchedule::default())
                .unwrap()
        });

        let version = CudaVersion::CUDA_12_0;
        let mut launcher = CudaKernelLauncher::new(version).unwrap();

        // SAFETY: The signature matches the CUDA stream wait and the context outlives all timed submissions.
        let wait = unsafe { context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize") };

        // Keep both generations live so the allocator cannot recycle any of the original addresses.
        let rows = [0, 1].map(|_| Buffer::<4>::new(&context));
        let matrices = [0, 1].map(|_| Buffer::<WORDS>::new(&context));
        let values = [0, 1].map(|_| Buffer::<WORDS>::new(&context));
        let states = [0, 1].map(|_| Buffer::<WORDS>::new(&context));
        let mut previous: Option<CudaKernelGraph<'_>> = None;
        let mut retired_state = [0; WORDS];

        println!("replay_mode native replay");
        for (phase, marker, captured, generation) in
            [("uncaptured", 257, 0, 0), ("segmented", 258, 1, 0), ("whole", 259, 2, 0), ("replacement", 260, 2, 1)]
        {
            let rows = &rows[generation];
            let matrix = &matrices[generation];
            let values = &values[generation];
            let state = &states[generation];
            let weights = weights(generation as i32 + 1);
            let mut expected = [0; WORDS];
            rows.write(&routes(0));
            matrix.write(&weights);
            state.write(&expected);

            let first = context.frame(&gather, &[rows.pointer(), matrix.pointer(), values.pointer()]);
            let second = context.frame(&update, &[values.pointer(), state.pointer()]);
            let commands = [(gather.artifact(), &first), (update.artifact(), &second)];

            // The original launcher and the graph must own separate module lifetimes. Warm the ordinary
            // cache before measuring capture, then clear it between two whole-region replays.
            for (artifact, _) in commands {
                assert_eq!(unsafe { launcher.preload(artifact, context.stream()) }, Ok(()));
            }

            println!("replay_begin native {phase} {} 20", marker * size_of::<i32>());
            assert_eq!(state.read(marker), expected[..marker]);
            let before = context.free_bytes();
            let start = Instant::now();

            // SAFETY: Both frames follow the verified definitions and physical compiler bindings. The
            // context, stream and four distinct arrays per generation outlive all replays and graph cleanup.
            let mut graph =
                (captured > 0).then(|| unsafe { CudaKernelGraph::capture(version, &commands[..captured]).unwrap() });
            let capture_ns = if captured > 0 { start.elapsed().as_nanos() } else { 0 };
            let after = context.free_bytes();

            if let Some(graph) = &graph {
                assert_eq!(graph.kernel_count(), captured);
            }

            if let Some(mut previous) = previous.take() {
                assert_eq!(previous.shutdown(), Ok(()));
                assert_eq!(previous.shutdown(), Ok(()));
                assert!(matches!(
                    unsafe { previous.launch() },
                    Err(Error::Unavailable { message, .. }) if message == "CUDA kernel graph has been shut down",
                ));
            }

            // Warm up once, time 16 completed steps with changing metadata, then queue three more steps
            // without waiting or changing bindings. Exclude host copies and reference work from the timings.
            let mut samples = Vec::with_capacity(16);
            for step in 0..20 {
                let routes = routes(step.min(16));
                if step <= 16 {
                    rows.write(&routes);
                }

                let start = Instant::now();
                if let Some(graph) = &mut graph {
                    assert_eq!(unsafe { graph.launch() }, Ok(()));
                }
                for (artifact, frame) in &commands[captured..] {
                    assert_eq!(unsafe { launcher.launch(artifact, frame) }, Ok(()));
                }

                if step <= 16 {
                    if captured == 2 {
                        assert_eq!(graph.as_mut().unwrap().synchronize(), Ok(()));
                    } else {
                        assert_eq!(unsafe { wait(context.stream().to_c_api()) }, 0);
                    }
                    if step != 0 {
                        samples.push(start.elapsed().as_nanos());
                    }
                }

                advance(&mut expected, &weights, routes);
                if step <= 16 {
                    assert_eq!(state.read(WORDS), expected.to_vec());
                }

                if step == 0 && captured == 2 {
                    assert_eq!(unsafe { launcher.clear() }, Ok(()));
                }
            }

            match phase {
                "uncaptured" => assert_eq!(unsafe { wait(context.stream().to_c_api()) }, 0),
                "segmented" => {
                    assert_eq!(graph.as_mut().unwrap().shutdown(), Ok(()));
                    assert_eq!(unsafe { wait(context.stream().to_c_api()) }, 0);
                }
                "whole" => {
                    assert_eq!(graph.as_mut().unwrap().synchronize(), Ok(()));
                    retired_state = expected;
                    previous = graph.take();
                }
                "replacement" => {
                    // Destructor cleanup must drain the outstanding graph launches. The following read checks
                    // readiness with a stream query before issuing any transfer or synchronization.
                    drop(graph);
                    assert!(Error::take_cleanup_errors().is_empty());
                }
                _ => unreachable!(),
            }

            assert_eq!(state.read(WORDS), expected.to_vec());
            assert_eq!(state.read(marker), expected[..marker]);

            println!("replay_end native {phase}");
            println!("replay_ns native {phase} {samples:?}");
            println!(
                "native_graph phase={phase} generation={generation} capture_ns={capture_ns} free_before={before} \
                 free_after={after} binding_bytes={} artifact_bytes={}",
                (3 * WORDS + 4) * size_of::<i32>(),
                gather.artifact().bytes().len() + update.artifact().bytes().len(),
            );

            if let Some(graph) = &mut previous {
                context.check_capture_rejection(graph);
            }
        }

        assert!(previous.is_none());
        assert_eq!(states[0].read(WORDS), retired_state.to_vec());
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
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
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::Unavailable { message, .. }) if message == "a failed CUDA kernel graph cannot be replayed",
        ));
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
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel graph has been shut down",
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

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_kernel_graph_shutdown_scratch_release_failure() {
        let (output, launch) = shifted_sum();
        let launches = [(output.artifact(), &launch)];
        let stream = CudaKernelGraph::validate_launches(&launches).unwrap();

        RESPONSES.with_borrow_mut(|responses| *responses = Responses { nodes: 3, ..Responses::default() });
        let driver = graph_driver(output.artifact());

        // SAFETY: Only the mock driver receives the validated frame and synthetic handles.
        let mut graph = unsafe { CudaKernelGraph::capture_with_driver(driver, stream, &launches) }.unwrap();

        // SAFETY: Replay uses the same mock stream and bindings retained through shutdown.
        assert_eq!(unsafe { graph.launch() }, Ok(()));

        fail("cuMemFreeAsync", [709]);
        let error = graph.shutdown().unwrap_err();
        assert!(matches!(error, Error::Driver { ref operation, code: 709, .. } if operation == "cuMemFreeAsync"));

        // Drain the replay before release. The module can still be unloaded, but the failed free must never retry.
        let trace = calls();
        assert!(trace.ends_with(&[
            "cuStreamSynchronize",
            "cuGraphExecDestroy",
            "cuGraphDestroy",
            "cuMemFreeAsync",
            "cuModuleUnload",
        ]));

        assert_eq!(graph.shutdown(), Err(error));
        drop(graph);
        assert_eq!(calls(), trace);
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
