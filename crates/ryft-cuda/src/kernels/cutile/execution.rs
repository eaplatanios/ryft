//! Direct execution of a standalone cuTile kernel on resident XLA [arrays](Array).
//!
//! [`CuTileBinding`] retains its inputs and one allocation per result. After its private stream finishes, it publishes
//! a fresh PJRT view of each result. PJRT keeps the allocation pinned until the view and all of its aliases are
//! released. A subsequent call replaces any allocation still in use. Ordinary XLA programs, including programs with
//! cuTile custom calls, still require their whole PJRT execution fence.

use std::cell::OnceCell;
use std::ptr;
use std::sync::Arc;

use ryft_core::{ArrayType, Typed};
use ryft_kernels::{KernelEffects, KernelPending, VerifiedKernel};
use ryft_pjrt::{Buffer, BufferSpecification, Device};
use ryft_xla::{Array, ArrayTypeExtension, ToPjrt};

use crate::drivers::{CudaDriver, CudaDriverApi, CudaKernelLoadError, CudaLoadedKernel, CudaUnloadError};
use crate::ffi::{CUctx_st, CUstream_st, CollectiveApi};
use crate::kernels::cutile::CompiledKernel;
use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::launches::CudaLaunchParameters;
use crate::xla::ClientExtension;
use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaKernelParameterBinding, CudaStream, CudaVersion, Error,
};

/// A single-device cuTile program with immutable inputs. Each submission returns independent XLA [arrays](Array).
/// Wait for one call before submitting the next. Use [`Self::shutdown`] to observe cleanup errors.
///
/// This path accepts a trusted [`CompiledKernel`] directly for repeated execution between XLA programs. It does
/// not execute any surrounding XLA instructions or implement the ordering of effects across programs. Use
/// [`ryft_xla::LoadedKernel::bind`] for execution through PJRT, including ordered assertions and input aliases.
///
/// Keep both results or drop the first before submitting the second to permit storage reuse.
///
/// ```no_run
/// use ryft_cuda::kernels::cutile::{CompiledKernel, CuTileBinding};
/// use ryft_kernels::{KernelDefinition, KernelPending};
/// use ryft_xla::Array;
///
/// # unsafe fn run(definition: &KernelDefinition, image: CompiledKernel, inputs: Vec<Array>)
/// #     -> Result<(Vec<Array>, Vec<Array>), Box<dyn std::error::Error>> {
/// let verified = definition.verify()?;
///
/// // SAFETY: The caller supplies a trusted local image with valid accesses, fully written outputs and
/// // immutable inputs. The PJRT primary context stays live without capture or reset.
/// let mut binding = unsafe { CuTileBinding::new(&verified, image, inputs)? };
/// let first = binding.submit()?.r#await()?;
/// let second = binding.submit()?.r#await()?;
/// binding.shutdown()?;
/// # Ok((first, second))
/// # }
/// ```
pub struct CuTileBinding {
    /// All owners move together if stream completion cannot be established.
    resources: Option<Box<Resources>>,
}

impl CuTileBinding {
    /// Waits for the input producers, pins their device storage and loads the compiled kernel on a private stream.
    /// The first input determines the output session, mesh and device. The client must support uninitialized
    /// device allocations, external references and views of existing device memory.
    ///
    /// # Errors
    ///
    /// Requires matching verified and compiled kernels, no effects other than runtime checks, disjoint input and output
    /// parameters, no scalar prefetch and at least one input and one output. Compilation has already proven each check
    /// or [limited its index](crate::kernels::cutile::Options::with_clamped_indices), so the launch reports no failed
    /// checks. All inputs must be dense, unsharded arrays on the same CUDA device. Propagates producer, PJRT and driver
    /// failures.
    ///
    /// # Safety
    ///
    /// The driver loads the caller's image and receives device pointers borrowed from PJRT. This permits reuse
    /// of compiled artifacts without a second compilation through XLA. Ryft cannot check native code or indirect
    /// addresses. Supply a trusted image implementing the verified kernel, including its ABI and alignment.
    /// All accesses must be in bounds for these inputs and every output must be fully initialized. The CUDA PJRT
    /// client must use the device's primary context. Exclude context reset and capture for the binding's lifetime.
    /// Do not delete, donate, mutate or change the external reference counts of the input buffers while bound.
    pub unsafe fn new<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        compiled: CompiledKernel,
        inputs: Vec<Array>,
    ) -> Result<Self, Error> {
        validate(kernel, &compiled, inputs.iter().map(|array| array.r#type().into_owned()))?;

        let first = &inputs[0];
        let client = first.client();
        let driver = CudaDriver::load(CudaVersion::new(client.cuda_version()?.major(), 0)?)?;
        let device = client
            .lookup_device(buffer(first)?.device().map_err(Error::integration)?.id().map_err(Error::integration)?)
            .map_err(Error::integration)?;
        let ordinal = device
            .local_hardware_id()
            .map_err(Error::integration)?
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| Error::invalid_argument("expected a local CUDA device"))?;

        compiled
            .artifact()
            .validate_device_compatibility(ordinal, driver.device_compute_capability(ordinal)?)?;

        let operation = kernel.definition().operation();
        let slots = operation.parameter_slots().collect();
        let mut pinned = Vec::with_capacity(inputs.len());
        for input in inputs {
            input.block_until_ready().map_err(Error::integration)?;
            let storage = buffer(&input)?;
            let spec = storage.specification().map_err(Error::integration)?;
            let expected = specification(&input.r#type());

            if !storage.is_owned_by(client)
                || storage.device().map_err(Error::integration)?.id().map_err(Error::integration)?
                    != device.id().map_err(Error::integration)?
                || storage.memory().map_err(Error::integration)?.id().map_err(Error::integration)?
                    != device.default_memory().map_err(Error::integration)?.id().map_err(Error::integration)?
                || spec.element_type != expected.element_type
                || spec.dimensions != expected.dimensions
                || spec.layout != expected.layout
                || storage.on_device_size_in_bytes().map_err(Error::integration)?
                    < input.r#type().dense_size_in_bytes().map_err(Error::integration)?
            {
                return Err(Error::invalid_argument("expected a dense resident input on the selected CUDA device"));
            }

            pinned.push(Pinned::new(input)?);
        }

        let outputs = operation
            .parameter_output_types()
            .map(|output| Pinned::allocate(pinned[0].array(), &device, output))
            .collect::<Result<Vec<_>, _>>()?;

        let mut resources = Box::new(Resources {
            cuda: driver.api().collective_api()?,
            driver,
            ordinal,
            device,
            context: ptr::null_mut(),
            stream: ptr::null_mut(),
            module: None,
            compiled,
            slots,
            inputs: pinned,
            outputs,
            pending: false,
        });

        if let Err(error) = resources.initialize() {
            return Err(match resources.release() {
                Ok(()) => error,
                Err(cleanup) => Error::Multiple { errors: vec![error, cleanup] },
            });
        }

        Ok(Self { resources: Some(resources) })
    }

    /// Enqueues one call. An output whose previous PJRT view or any of its aliases is still live gets a new
    /// allocation before launch. Dropping the submission waits and discards its outputs.
    ///
    /// # Errors
    ///
    /// Returns allocation or launch failures. A forgotten submission or uncertain execution prevents reuse.
    pub fn submit(&mut self) -> Result<CuTileSubmission<'_>, Error> {
        let resources = self.resources.as_deref_mut().unwrap();
        if resources.pending {
            return Err(Error::unavailable("a cuTile submission is still outstanding"));
        }

        for output in &mut resources.outputs {
            // The only other owner is the PJRT deletion callback. It can run on another thread after the last
            // consumer finishes. Never infer availability from the lifetime of the returned Rust array alone.
            if Arc::get_mut(output).is_none() {
                *output = Pinned::allocate(resources.inputs[0].array(), &resources.device, &output.array().r#type())?;
            }
        }

        resources.pending = true;
        resources.launch().map_err(|error| match error {
            Error::Submission { .. } => error,
            error => Error::submission(error),
        })?;

        Ok(CuTileSubmission { resources, result: OnceCell::new(), finished: false })
    }

    /// Drains outstanding work and releases the pinned inputs, module, stream and primary context reference.
    /// Published views retain their own storage independently of the binding.
    ///
    /// # Errors
    ///
    /// Reports cleanup failures. If completion remains uncertain, retains all owners until process exit.
    pub fn shutdown(mut self) -> Result<(), Error> {
        self.close()
    }

    /// Keeps all owners alive when the stream can still access their storage.
    fn close(&mut self) -> Result<(), Error> {
        let Some(resources) = self.resources.take() else { return Ok(()) };
        if resources.pending
            && let Err(error) = resources.wait()
        {
            std::mem::forget(resources);
            return Err(error);
        }
        resources.release()
    }
}

impl Drop for CuTileBinding {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            error.record_cleanup_error();
        }
    }
}

/// Exclusive access to a single invocation. [`KernelPending::r#await`](<KernelPending::await>) returns its outputs
/// after CUDA completes.
#[must_use = "await the submission to obtain its outputs"]
pub struct CuTileSubmission<'a> {
    /// Retains all buffers, including when the caller forgets the submission.
    resources: &'a mut Resources,

    /// First terminal poll, including any asynchronous error.
    result: OnceCell<Result<(), Error>>,

    /// Avoid a second wait when returning an error from the first one.
    finished: bool,
}

impl CuTileSubmission<'_> {
    /// Permits reuse only after a successful wait or poll.
    fn finish(&mut self) -> Result<(), Error> {
        self.finished = true;
        self.result.take().unwrap_or_else(|| self.resources.wait())?;
        self.resources.pending = false;
        Ok(())
    }
}

impl KernelPending for CuTileSubmission<'_> {
    type Output = Vec<Array>;
    type Error = Error;

    fn is_ready(&self) -> Result<bool, Error> {
        let resources = &self.resources;
        if let Some(result) = self.result.get() {
            return result.clone().map(|()| true);
        }

        let result = resources.with_context(|| resources.driver.is_idle(resources.module.as_ref().unwrap()));
        let result = match result {
            Ok(false) => return Ok(false),
            Ok(true) => Ok(()),
            Err(error) => Err(Error::submission(error)),
        };

        self.result.get_or_init(|| result).clone().map(|()| true)
    }

    fn r#await(mut self) -> Result<Vec<Array>, Error> {
        self.finish()?;
        let device = &self.resources.device;
        self.resources.outputs.iter().map(|output| output.publish(device)).collect()
    }

    fn cancel(mut self) -> Result<(), Error> {
        self.finish()
    }
}

impl Drop for CuTileSubmission<'_> {
    fn drop(&mut self) {
        if !self.finished
            && let Err(error) = self.finish()
        {
            error.record_cleanup_error();
        }
    }
}

/// Everything needed to launch one program. The stream and module belong to the retained primary context.
struct Resources {
    /// Keeps the driver library available through cleanup.
    driver: CudaDriver,

    /// Primary context and stream entry points.
    cuda: CollectiveApi,

    /// Local CUDA ordinal, independent of the global PJRT device ID.
    ordinal: i32,

    /// PJRT device used for every output allocation.
    device: Device<'static>,

    /// Retained primary context, null before acquisition.
    context: *mut CUctx_st,

    /// Non-blocking stream, null before acquisition.
    stream: *mut CUstream_st,

    /// Module loaded once in the primary context.
    module: Option<CudaLoadedKernel>,

    /// Original artifact and physical ABI.
    compiled: CompiledKernel,

    /// Input and output positions in logical parameter order.
    slots: Vec<(Option<usize>, Option<usize>)>,

    /// Producer-complete arrays retained for every submission.
    inputs: Vec<Pinned>,

    /// One allocation per result, shared with PJRT only after the last write completes.
    outputs: Vec<Arc<Pinned>>,

    /// Set before launch and cleared only by a successful wait or poll followed by collection.
    pending: bool,
}

impl Resources {
    /// Acquire handles in order so a partial failure can use the same cleanup as a completed binding.
    fn initialize(&mut self) -> Result<(), Error> {
        const NON_BLOCKING: u32 = 1;
        let api = self.driver.api();
        self.driver.with_saved_context(|| {
            // SAFETY: The device belongs to the live PJRT client. Each successful acquisition transfers one handle.
            unsafe {
                let mut context = ptr::null_mut();

                api.validate_status((self.cuda.retain())(&mut context, self.ordinal), "cuDevicePrimaryCtxRetain")?;

                if context.is_null() {
                    return Err(Error::internal("cuDevicePrimaryCtxRetain returned a null context"));
                }

                self.context = context;

                api.validate_status((api.context_set_current())(context), "cuCtxSetCurrent")?;

                let mut stream = ptr::null_mut();

                api.validate_status((self.cuda.stream_create())(&mut stream, NON_BLOCKING), "cuStreamCreate")?;

                if stream.is_null() {
                    return Err(Error::internal("cuStreamCreate returned a null stream"));
                }

                self.stream = stream;
                let current = self.driver.context_for_stream(stream)?;

                self.module =
                    Some(self.driver.load_kernel(current, self.compiled.artifact()).map_err(|error| match error {
                        CudaKernelLoadError::NoModule(error) | CudaKernelLoadError::Uncertain(error) => error,
                    })?);
            }

            Ok(())
        })
    }

    /// Selects the retained primary context and restores the caller's previous binding on every return.
    fn with_context<T>(&self, operation: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        self.driver.with_saved_context(|| {
            // SAFETY: The retained context outlives every use of this helper.
            self.driver.api().validate_status(
                unsafe { (self.driver.api().context_set_current())(self.context) },
                "cuCtxSetCurrent",
            )?;
            operation()
        })
    }

    /// Bind the pinned parameters to the physical ABI in declaration order.
    fn launch(&self) -> Result<(), Error> {
        self.with_context(|| {
            let mut arguments = Vec::with_capacity(self.compiled.arguments().len());
            for binding in self.compiled.arguments() {
                arguments.push(match *binding {
                    CudaKernelParameterBinding::Scalar(value) => CudaKernelArgument::Scalar(value),
                    CudaKernelParameterBinding::Array(index) => {
                        let pinned = match self.slots[index] {
                            (Some(input), None) => &self.inputs[input],
                            (None, Some(output)) => self.outputs[output].as_ref(),
                            _ => unreachable!(),
                        };

                        // SAFETY: The external reference keeps this address stable through stream completion.
                        unsafe { CudaDevicePointer::from_c_api(pinned.pointer as *mut _)? }.into()
                    }

                    // Compiled kernels only receive the addresses of tensor maps.
                    CudaKernelParameterBinding::TensorMap { .. } => unreachable!(),
                });
            }

            // SAFETY: The stream is private, current and retained along with all pointers and the module.
            let stream = unsafe { CudaStream::from_c_api(self.stream.cast())? };

            let launch = CudaKernelLaunch::new(stream, arguments);

            let artifact = self.compiled.artifact();
            launch.validate(artifact)?;

            let mut parameters = CudaLaunchParameters::new(artifact, &launch)?;

            // SAFETY: The verified ABI, fresh outputs and trusted image fulfill the launch contract. Failure keeps
            // the pins in the binding until shutdown proves the stream is idle.
            unsafe {
                self.driver.launch(
                    self.module.as_ref().unwrap(),
                    artifact.launch_dimensions(),
                    self.stream,
                    &mut parameters,
                )
            }
        })
    }

    /// Synchronizes only this binding's stream.
    fn wait(&self) -> Result<(), Error> {
        self.with_context(|| {
            // SAFETY: The private stream remains live in its retained context.
            self.driver
                .api()
                .validate_status(unsafe { (self.cuda.stream_synchronize())(self.stream) }, "cuStreamSynchronize")
        })
        .map_err(Error::submission)
    }

    /// Attempts every independent release after initialization failure or confirmed stream completion.
    fn release(self) -> Result<(), Error> {
        let mut errors = Vec::new();
        if !self.context.is_null() {
            let api = self.driver.api();
            if let Err(error) = self.with_context(|| {
                // SAFETY: No stream work remains and only successful acquisitions populated the handle slots.
                unsafe {
                    if let Some(module) = &self.module
                        && let Err(CudaUnloadError::Uncertain(error) | CudaUnloadError::Unloaded(error)) =
                            self.driver.unload_kernel(module)
                    {
                        errors.push(error);
                    }

                    if !self.stream.is_null()
                        && let Err(error) =
                            api.validate_status((self.cuda.stream_destroy())(self.stream), "cuStreamDestroy")
                    {
                        errors.push(error);
                    }
                }
                Ok(())
            }) {
                errors.push(error);
            }

            // SAFETY: This releases only the binding's primary context reference.
            let status = unsafe { (self.cuda.release())(self.ordinal) };
            if let Err(error) = api.validate_status(status, "cuDevicePrimaryCtxRelease") {
                errors.push(error);
            }
        }

        for array in self.inputs.into_iter().chain(self.outputs.into_iter().filter_map(Arc::into_inner)) {
            if let Err(error) = array.release() {
                errors.push(error);
            }
        }

        Error::combine(errors).map_or(Ok(()), Err)
    }
}

/// A single PJRT external reference paired with its owner.
struct Pinned {
    /// Present until the reference has been returned to PJRT.
    array: Option<Array>,

    /// Opaque CUDA address valid while this pin is held.
    pointer: usize,
}

impl Pinned {
    /// Holds the pin in a guard before querying the address so a failed query also releases it.
    fn new(array: Array) -> Result<Self, Error> {
        // SAFETY: Binding construction excludes concurrent reference changes. Output buffers are private.
        unsafe { buffer(&array)?.increase_external_reference_count() }.map_err(Error::integration)?;
        let mut pinned = Self { array: Some(array), pointer: 0 };

        // SAFETY: The pin keeps the address stable. No device access precedes the input or allocation wait.
        pinned.pointer = unsafe { buffer(pinned.array())?.as_ptr() }.map_err(Error::integration)? as usize;
        Ok(pinned)
    }

    /// The pin owns its array until explicit release or drop.
    fn array(&self) -> &Array {
        self.array.as_ref().unwrap()
    }

    /// Allocate only at bind time or when a previous result still owns the current slot.
    fn allocate(input: &Array, device: &Device<'static>, output: &ArrayType) -> Result<Arc<Self>, Error> {
        let storage = input
            .client()
            .uninitialized_buffer(specification(output), device.clone())
            .map_err(Error::integration)?;
        storage.ready().map_err(Error::integration)?.r#await().map_err(Error::integration)?;
        let array =
            Array::from_addressable_buffers(input.session(), output.clone(), input.mesh().clone(), None, vec![storage])
                .map_err(Error::integration)?;
        Ok(Arc::new(Self::new(array)?))
    }

    /// Creates a fresh PJRT view. Its deletion callback owns the backing allocation until every use has finished,
    /// even if the binding has since replaced the slot or shut down.
    fn publish(self: &Arc<Self>, device: &Device<'static>) -> Result<Array, Error> {
        let array = self.array();
        let owner = Arc::clone(self);

        // SAFETY: The stream has already completed all writes, so there is no readiness stream to import. The view
        // matches this allocation exactly. The binding cannot write again while the callback owns its reference.
        let view = unsafe {
            array.client().borrowed_on_device_buffer(
                self.pointer as *mut _,
                move || drop(owner),
                specification(&array.r#type()),
                device.clone(),
                None,
            )
        }
        .map_err(Error::integration)?;

        array.with_addressable_buffers(vec![view]).map_err(Error::integration)
    }

    /// Returns the external reference before dropping the device allocation.
    fn release(mut self) -> Result<(), Error> {
        Self::unpin(&self.array.take().unwrap())
    }

    /// Balances one successful external reference acquisition.
    fn unpin(array: &Array) -> Result<(), Error> {
        // SAFETY: Each owner releases once, after the last device use and any PJRT view deletion.
        unsafe { buffer(array)?.decrease_external_reference_count() }.map_err(Error::integration)
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if let Some(array) = self.array.take()
            && let Err(error) = Self::unpin(&array)
        {
            error.record_cleanup_error();
        }
    }
}

/// Requires exactly one shard with a local device buffer.
fn buffer(array: &Array) -> Result<&Buffer<'static>, Error> {
    if let [shard] = array.shards()
        && let Some(buffer) = shard.buffer()
    {
        Ok(buffer)
    } else {
        Err(Error::invalid_argument("expected one addressable cuTile input buffer"))
    }
}

/// The cuTile compiler has already checked static, non-empty, dense row-major array types.
fn specification(array: &ArrayType) -> BufferSpecification<Vec<u64>> {
    let dimensions = array.static_dimensions().unwrap().into_iter().map(|extent| extent as u64).collect::<Vec<_>>();
    BufferSpecification::new(array.data_type().to_pjrt(), dimensions)
}

/// Check logical slots before using them to bind the compiled physical argument sequence.
fn validate<E: CuTileExtension>(
    kernel: &VerifiedKernel<'_, E>,
    compiled: &CompiledKernel,
    inputs: impl Iterator<Item = ArrayType>,
) -> Result<(), Error> {
    let operation = kernel.definition().operation();

    // The lowering rejects every check that it can neither prove nor replace by a clamped index. A compiled kernel
    // therefore cannot fail a check, even if its definition still declares an ordered assertion.
    if !matches!(KernelEffects::from(kernel.effects()), KernelEffects::Local | KernelEffects::OrderedAssertion)
        || !operation.prefetch_types().is_empty()
        || !operation.aliases().is_empty()
        || operation.parameter_input_types().next().is_none()
        || operation.parameter_output_types().next().is_none()
        || compiled.parameter_types().iter().any(|array| array.sharding().is_some())
    {
        return Err(Error::invalid_argument("expected a local cuTile kernel with separate inputs and outputs"));
    }

    if compiled.semantic_key() != kernel.definition().semantic_key().map_err(Error::integration)?
        || operation
            .parameters()
            .iter()
            .map(|parameter| parameter.r#type().into_owned())
            .ne(compiled.parameter_types().iter().cloned())
        || inputs.ne(operation.parameter_input_types().cloned())
    {
        return Err(Error::invalid_argument("cuTile definition, compiled parameter types or inputs differ"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-13")]
    use std::env;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "cuda-13")]
    use pretty_assertions::assert_ne;

    use ryft_core::DataType;

    #[cfg(feature = "cuda-13")]
    use ryft_core::{Array as CoreArray, bf16};
    #[cfg(feature = "cuda-13")]
    use ryft_kernels::{KernelCompiler, KernelDefinition, KernelSchedule};
    #[cfg(feature = "cuda-13")]
    use ryft_macros::kernel;
    #[cfg(feature = "cuda-13")]
    use ryft_xla::Session;

    use crate::kernels::cutile::Options;
    use crate::kernels::cutile::tests::{
        fixture_output, fixture_output_for, fixture_output_with_options, selected_rows, split_copy,
    };
    use crate::launches::tests::split_sum;

    #[cfg(feature = "cuda-13")]
    use crate::kernels::cutile::Target;
    #[cfg(feature = "cuda-13")]
    use crate::kernels::cutile::compiler::Compiler;
    #[cfg(feature = "cuda-13")]
    use crate::xla::DeviceExtension;
    #[cfg(feature = "cuda-13")]
    use crate::xla::tests::cuda_client;

    use super::*;

    /// Binds a copy of eight integers on the configured CUDA integration client.
    #[cfg(feature = "cuda-13")]
    fn binding() -> Option<CuTileBinding> {
        let bytes = (0..8i64).flat_map(i64::to_ne_bytes).collect::<Vec<_>>();
        binding_for(&split_copy(8), &Options::default(), vec![bytes])
    }

    /// Compiles `definition` with the local assembler and binds it to `inputs` on the configured CUDA client. Returns
    /// [`None`] if the environment does not enable these tests.
    #[cfg(feature = "cuda-13")]
    fn binding_for(definition: &KernelDefinition, options: &Options, inputs: Vec<Vec<u8>>) -> Option<CuTileBinding> {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").as_deref() != Ok("1") {
            return None;
        }

        let (_, client) = cuda_client().unwrap()?;
        let session = Session::builder().client(client).build().unwrap();
        let capability = client.addressable_devices().unwrap()[0].cuda_compute_capability().unwrap();
        let target = Target::new(capability.major(), capability.minor()).unwrap();

        let verified = definition.verify().unwrap();
        let compiled = Compiler::from_env().compile(&verified, &target, options, &KernelSchedule::default()).unwrap();
        let inputs = definition
            .operation()
            .parameter_input_types()
            .zip(inputs)
            .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type.clone(), None, None, bytes).unwrap())
            .collect();

        // SAFETY: The local compiler generated a kernel that writes its whole output. The test owns the only inputs and
        // excludes capture, donation and device resets throughout all submissions.
        Some(unsafe { CuTileBinding::new(&verified, compiled, inputs) }.unwrap())
    }

    #[test]
    fn test_cu_tile_binding_new() {
        let definition = split_copy(8);
        let verified = definition.verify().unwrap();
        let compiled = fixture_output_for(&verified);
        let input = ArrayType::new_static(DataType::I64, [8]);
        assert_eq!(validate(&verified, &compiled, [input].into_iter()), Ok(()));
        let wrong = ArrayType::new_static(DataType::I64, [4, 2]);
        for invalid in [vec![wrong], Vec::new()] {
            assert!(matches!(
                validate(&verified, &compiled, invalid.into_iter()),
                Err(Error::InvalidArgument { message, .. })
                    if message == "cuTile definition, compiled parameter types or inputs differ",
            ));
        }
    }

    #[test]
    fn test_cu_tile_binding_new_clamped_indices() {
        let definition = selected_rows();
        let verified = definition.verify().unwrap();
        assert_eq!(KernelEffects::from(verified.effects()), KernelEffects::OrderedAssertion);

        let compiled = fixture_output_with_options(&verified, &Options::default().with_clamped_indices(true));
        let inputs = definition.operation().parameter_input_types().cloned();
        assert_eq!(validate(&verified, &compiled, inputs), Ok(()));
    }

    #[test]
    fn test_cu_tile_binding_new_rejects_aliases() {
        let (definition, compiled) = fixture_output();
        let inputs = definition.operation().parameter_input_types().cloned();
        assert!(matches!(
            validate(&definition.verify().unwrap(), &compiled, inputs),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected a local cuTile kernel with separate inputs and outputs",
        ));
    }

    #[test]
    fn test_cu_tile_binding_new_rejects_different_body() {
        let sum = split_sum(1 << 20, true);
        let copy = split_sum(1 << 20, false);
        let compiled = fixture_output_for(&sum.verify().unwrap());
        let inputs = copy.operation().parameter_input_types().cloned();
        assert!(matches!(
            validate(&copy.verify().unwrap(), &compiled, inputs),
            Err(Error::InvalidArgument { message, .. })
                if message == "cuTile definition, compiled parameter types or inputs differ",
        ));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_cu_tile_binding_submit() {
        let Some(mut binding) = binding() else { return };
        binding.submit().unwrap().cancel().unwrap();

        // Dropping a pending submission must also make the binding reusable.
        drop(binding.submit().unwrap());

        let first = binding.submit().unwrap().r#await().unwrap();
        let alias = first[0].clone();

        // Keep only the alias alive while the next launch needs an output allocation.
        drop(first);
        let second = binding.submit().unwrap().r#await().unwrap();
        binding.shutdown().unwrap();

        let left = Pinned::new(alias.clone()).unwrap();
        let right = Pinned::new(second[0].clone()).unwrap();
        assert_ne!(left.pointer, right.pointer);
        let expected = (0..8i64).flat_map(i64::to_ne_bytes).collect::<Vec<_>>();
        assert_eq!(alias.copy_to_host().unwrap().logical_bytes(), expected);
        assert_eq!(second[0].copy_to_host().unwrap().logical_bytes(), expected);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_cu_tile_binding_submit_clamped_indices() {
        let definition = selected_rows();
        let options = Options::default().with_clamped_indices(true);
        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();

        // The table has two complete tiles, so invalid indices select the first or the last one.
        for (index, start) in [(0i32, 0), (1, 8), (2, 8), (i32::MIN, 0)] {
            let bytes = values.iter().copied().flat_map(f32::to_ne_bytes).collect();
            let inputs = vec![index.to_ne_bytes().to_vec(), bytes];
            let Some(mut binding) = binding_for(&definition, &options, inputs) else { return };

            let output = binding.submit().unwrap().r#await().unwrap();
            assert_eq!(output[0].copy_to_host().unwrap().elements::<f32>(), Ok(values[start..start + 8].to_vec()));
            binding.shutdown().unwrap();
        }
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_cu_tile_binding_submit_independent_sums() {
        #[kernel(crate = "ryft_kernels")]
        fn sum_products(
            #[input(data_type = BF16, rank = 2)] first_left: &Array,
            #[input(data_type = BF16, rank = 2)] first_right: &Array,
            #[input(data_type = BF16, rank = 2)] second_left: &Array,
            #[input(data_type = BF16, rank = 2)] second_right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = BF16, shape = [64, 512])] first: &mut Array,
            #[output(data_type = BF16, shape = [64, 512])] second: &mut Array,
        ) {
            let first_rows = first_left.tiles([64, 16]);
            let first_columns = first_right.tiles([16, 512]);
            let second_rows = second_left.tiles([64, 16]);
            let second_columns = second_right.tiles([16, 512]);
            let count = limit.load();
            let mut first_sum = zeros::<f32>([64, 512]);
            let mut second_sum = zeros::<f32>([64, 512]);
            let mut index = 0u32;

            #[bound(2)]
            while index < count {
                second_sum += second_rows.load([index, 0]).dot::<f32>(second_columns.load([index, 0]));
                first_sum += first_rows.load([index, 0]).dot::<f32>(first_columns.load([index, 0]));
                index += 1u32;
            }

            first.store(first_sum as bf16);
            second.store(second_sum as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [32, 512]);
        let limit = ArrayType::scalar(DataType::U32);
        let definition = sum_products::definition(&left, &right, &left, &right, &limit).unwrap();

        // On a B200, an earlier kernel mixed the two sums in columns 256 through 511 of the second output. Vary the
        // first product by iteration and the second by column. The sums are exactly 48 and either −32 or −64.
        let values = [bf16::ONE, bf16::from_f32(2.0)];
        let inputs = vec![
            CoreArray::from_fn_elements(left.clone(), |_| Ok(bf16::ONE)).unwrap(),
            CoreArray::from_fn_elements(right.clone(), |index| Ok(values[index / (16 * 512)])).unwrap(),
            CoreArray::from_fn_elements(left, |_| Ok(bf16::NEG_ONE)).unwrap(),
            CoreArray::from_fn_elements(right, |index| Ok(values[index % 512 / 256])).unwrap(),
            CoreArray::scalar(2u32).unwrap(),
        ];

        let bytes = inputs.iter().map(CoreArray::logical_bytes).collect();
        let Some(mut binding) = binding_for(&definition, &Options::default(), bytes) else { return };

        let expected = definition.interpret(inputs, 1).unwrap();
        let outputs = binding.submit().unwrap().r#await().unwrap();
        assert_eq!(outputs.len(), expected.len());
        for (output, (actual, expected)) in outputs.iter().zip(expected).enumerate() {
            let actual = actual.copy_to_host().unwrap();
            assert_eq!(actual.r#type(), expected.r#type(), "output {output}");

            let actual = actual.elements::<bf16>().unwrap();
            let expected = expected.elements::<bf16>().unwrap();
            for (index, value) in actual.into_iter().enumerate() {
                assert_eq!(value, expected[index], "output {output}, row {}, column {}", index / 512, index % 512);
            }
        }

        binding.shutdown().unwrap();
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_cu_tile_binding_shutdown() {
        let Some(mut binding) = binding() else { return };
        std::mem::forget(binding.submit().unwrap());
        assert!(matches!(
            binding.submit(),
            Err(Error::Unavailable { message, .. }) if message == "a cuTile submission is still outstanding",
        ));
        binding.shutdown().unwrap();
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_cu_tile_submission_is_ready() {
        let Some(mut binding) = binding() else { return };
        let pending = binding.submit().unwrap();
        let start = std::time::Instant::now();
        while !pending.is_ready().unwrap() {
            assert!(start.elapsed().as_secs() < 30);
            std::thread::yield_now();
        }
        assert_eq!(pending.is_ready(), Ok(true));
        let result = pending.r#await().unwrap();
        assert_eq!(
            result[0].copy_to_host().unwrap().logical_bytes(),
            (0..8i64).flat_map(i64::to_ne_bytes).collect::<Vec<_>>()
        );
        binding.shutdown().unwrap();
    }
}
