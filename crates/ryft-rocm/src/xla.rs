//! XLA integration of ROCm artifacts, including custom call construction, payload reconstruction, and execution.
//!
//! [`RocmKernelCustomCallAdapter`] builds XLA custom calls from validated HSACO [`RocmKernelArtifact`]s. The versioned
//! payload records each artifact and its pointer bindings. [`RocmKernelCustomCallAdapter::from_custom_call`] reads and
//! validates the payload before native loading. Hosts without HIP can build and validate these calls.
//!
//! Calls with the [`ROCM_KERNEL_CUSTOM_CALL_TARGET`] target require the ROCm kernel runtime, which loads the HIP
//! runtime, registers the shared native handler with the PJRT plugin, and launches artifacts on the invocation's
//! stream. Sessions do not install it by default. Add [`runtime_provider`] to the session's runtime extensions:
//!
//! ```no_run
//! # use ryft_pjrt::Client;
//! # use ryft_xla::{Error, RuntimeExtensions, Session};
//! # unsafe fn trusted_session(client: &'static Client<'static>) -> Result<Session, Error> {
//! // SAFETY: The caller controls every submitted native image and its buffer ABI, and excludes graph capture
//! // in the shared device contexts through session teardown.
//! let provider = unsafe { ryft_rocm::xla::runtime_provider() };
//! let extensions = RuntimeExtensions::new().with_provider(provider)?;
//! Session::builder().client(client).runtime_extensions(extensions).build()
//! # }
//! ```
//!
//! AMD hardware execution of this runtime remains unqualified.

use std::sync::Arc;

use ryft_core::{
    CustomCallAttribute, CustomCallOperation, DataType, DeviceMesh, EffectClass, Memory, Operation, Typed,
};
use ryft_kernels::{GridExecution, KernelEffects, KernelExtension, KernelParameterAccess, VerifiedKernel};
use ryft_pjrt::Client;
use ryft_pjrt::extensions::ffi::{
    FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput,
    FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_xla::{
    ClientKernelExtension, CustomCallOperationExtension, CustomCallOperationKernelExtension, Error as XlaError,
    ExecutionResources, FfiCallFrameExtension, KernelCallError, KernelCallOperationExtension, KernelCustomCallAdapter,
    RuntimeError, RuntimeExtension, RuntimeProvider, RuntimeRequirement, ToPjrt, encode_bounded_metadata,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, RocmDevicePointer, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions, RocmKernelLauncher,
    RocmStream,
};

// TODO(eaplatanios): Review this module.

/// Custom call target for the built-in ROCm artifact handler.
pub const ROCM_KERNEL_CUSTOM_CALL_TARGET: &str = "ryft.kernel.rocm";

// Preserve concrete ROCm errors as platform errors.
impl From<Error> for KernelCallError {
    fn from(error: Error) -> Self {
        Self::Platform(Arc::new(error))
    }
}

impl From<Error> for FfiError {
    fn from(error: Error) -> Self {
        match error {
            Error::InvalidArgument { message } => Self::invalid_argument(message),
            Error::Unavailable { message } => Self::unavailable(message),
            error @ (Error::Driver { .. } | Error::Internal { .. }) => Self::internal(error.to_string()),
        }
    }
}

impl From<Error> for XlaError {
    fn from(error: Error) -> Self {
        Self::custom(error)
    }
}

/// Adapts a validated HSACO artifact with one pointer per canonical logical parameter.
///
/// CPU hosts can build and validate custom calls without loading the HIP runtime. Select
/// [`ROCM_KERNEL_CUSTOM_CALL_TARGET`] and add [`runtime_provider`] to the session's runtime extensions to use the
/// built-in native handler, whose runtime loads HIP when the session initializes it for a ROCm client. Other target
/// names select explicitly registered handlers with the same payload contract.
///
/// Buffers use dense row-major layouts and canonical declaration order. Read-only parameters use operands and
/// write-only parameters use result buffers. The adapter rejects read-write aliases and scalar prefetch. Only
/// [`KernelEffects::Local`] is supported because the handler cannot carry an assertion token for a check in the
/// body or a window mapping. The session owns native modules until every submitted fence over a whole execution
/// completes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmKernelCustomCallAdapter {
    /// Explicitly selected registered handler.
    target_name: String,
}

impl RocmKernelCustomCallAdapter {
    /// Selects an existing handler. The built-in handler is [`ROCM_KERNEL_CUSTOM_CALL_TARGET`].
    pub fn new(target_name: String) -> Self {
        Self { target_name }
    }

    /// Reconstructs an artifact and validates its redundant payload and logical signature before loading native code.
    /// The digest detects corruption, but it does not authenticate executable code from an untrusted producer.
    pub fn from_custom_call<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        operation: &CustomCallOperation,
    ) -> Result<(Self, RocmKernelArtifact), KernelCallError> {
        let attribute = |name: &str| {
            let values = operation.attributes().iter().filter(|(key, _)| key == name).collect::<Vec<_>>();
            match values.as_slice() {
                [(_, CustomCallAttribute::String(value))] => Ok(value.as_str()),
                _ => {
                    Err(KernelCallError::Invalid { message: format!("expected exactly one string attribute `{name}`") })
                }
            }
        };
        let payload = attribute("ryft.rocm.payload")?;
        if payload.len() > RocmEnvelope::MAXIMUM_PAYLOAD_BYTES
            || hex::encode(Sha256::digest(payload.as_bytes())) != attribute("ryft.rocm.sha256")?
        {
            return Err(KernelCallError::Invalid {
                message: "rocm payload exceeds its size limit or has an invalid digest".into(),
            });
        }
        operation.validate_kernel_identity(kernel, None)?;
        let envelope: RocmEnvelope = serde_json::from_str(payload)?;
        let artifact = envelope.artifact()?;
        let adapter = Self::new(operation.target_name().to_owned());
        let expected = adapter.custom_call(kernel, &artifact)?;
        let inputs = kernel.definition().operation().parameter_input_types().cloned().collect::<Vec<_>>();
        if !operation.input_layouts().is_empty() && operation.input_layouts().len() != inputs.len() {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call signature differs from its verified kernel".into(),
            });
        }
        for (index, array) in inputs.iter().enumerate() {
            let declared = array.clone().with_layout(operation.input_layouts().get(index).cloned().flatten());
            if !declared.has_contiguous_row_major_layout() {
                return Err(KernelCallError::Invalid {
                    message: "rocm custom call signature differs from its verified kernel".into(),
                });
            }
        }
        if operation.effect_class() != expected.effect_class()
            || operation.output_types() != expected.output_types()
            || operation.input_output_aliases() != expected.input_output_aliases()
            || operation.batching() != expected.batching()
            || expected.attributes().iter().any(|attribute| !operation.attributes().contains(attribute))
        {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call signature differs from its verified kernel".into(),
            });
        }
        operation.infer_output_types(&inputs, &[])?;
        Ok((adapter, artifact))
    }
}

impl<Extension: KernelExtension> KernelCustomCallAdapter<RocmKernelArtifact, Extension>
    for RocmKernelCustomCallAdapter
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(serde_json::to_vec(&(1u32, &self.target_name))?)
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        artifact: &RocmKernelArtifact,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        match KernelEffects::from(kernel.effects()) {
            KernelEffects::Local => {}
            KernelEffects::OrderedAssertion => {
                return Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion });
            }
            KernelEffects::DeferredWork => {
                return Err(KernelCallError::Invalid {
                    message: "kernel has unresolved transformation obligations".into(),
                });
            }
            KernelEffects::Unsupported(effect) => return Err(KernelCallError::UnsupportedEffect { effect }),
        }
        if logical.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel) {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call adapter requires a static parallel grid".into(),
            });
        }
        let parallel = logical.grid().parallel_count().ok_or_else(|| KernelCallError::Invalid {
            message: "rocm custom call adapter requires a static parallel grid".into(),
        })?;
        if parallel > i32::MAX as usize {
            return Err(KernelCallError::Invalid {
                message: "rocm grid exceeds the signed native launch range".into(),
            });
        }
        if artifact.launch_dimensions().grid() != [parallel.max(1) as u32, 1, 1] {
            return Err(KernelCallError::Invalid {
                message: "rocm artifact grid differs from the verified parallel grid".into(),
            });
        }

        if !logical.prefetch_types().is_empty() || !logical.aliases().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call adapter requires specialized prefetch and no read-write aliases".into(),
            });
        }
        if artifact.parameter_count() != logical.parameters().len() {
            return Err(KernelCallError::Invalid {
                message: "rocm artifact argument count differs from the logical signature".into(),
            });
        }
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut bindings = Vec::new();
        let mut parameter_types = Vec::new();
        for parameter in logical.parameters() {
            let r#type = parameter.r#type();
            let Some(shape) = r#type.static_shape() else {
                return Err(KernelCallError::Invalid {
                    message: "rocm pointer arguments require static F32 device arrays".into(),
                });
            };
            if r#type.memory() != Memory::Device || r#type.data_type() != DataType::F32 {
                return Err(KernelCallError::Invalid {
                    message: "rocm pointer arguments require static F32 device arrays".into(),
                });
            }
            if shape.dimensions().contains(&0) {
                return Err(KernelCallError::Invalid {
                    message: "rocm pointer arguments require non-empty arrays".into(),
                });
            }
            parameter_types.push((r#type.data_type().to_pjrt().to_string(), shape.dimensions().to_vec()));
            match parameter.access() {
                KernelParameterAccess::ReadOnly => {
                    bindings.push(RocmKernelBufferBinding::Input(inputs.len()));
                    inputs.push(r#type.into_owned());
                }
                KernelParameterAccess::WriteOnly => {
                    bindings.push(RocmKernelBufferBinding::Output(outputs.len()));
                    outputs.push(r#type.into_owned());
                }
                KernelParameterAccess::ReadWrite => unreachable!(),
            }
        }
        logical.validate_dense_row_major_buffers("rocm kernel")?;
        let launch = artifact.launch_dimensions();
        let envelope = RocmEnvelope {
            version: 1,
            image: artifact.image().to_vec(),
            symbol: artifact.entry_name().to_owned(),
            architecture: artifact.target().to_owned(),
            grid: launch.grid(),
            block: launch.block(),
            shared_memory_bytes: launch.dynamic_shared_memory_bytes(),
            argument_bindings: bindings,
            parameter_types,
            input_count: inputs.len(),
            output_count: outputs.len(),
        };
        let payload = encode_bounded_metadata(&envelope, RocmEnvelope::MAXIMUM_PAYLOAD_BYTES)?
            .ok_or_else(|| KernelCallError::Invalid { message: "rocm payload exceeds its size limit".into() })?;
        let operation = CustomCallOperation::new(self.target_name.clone(), outputs)
            .with_input_layouts(inputs.iter().map(|array| array.layout().cloned()))
            .with_attribute("ryft.rocm.sha256", hex::encode(Sha256::digest(payload.as_bytes())))
            .with_attribute("ryft.rocm.payload", payload);
        if self.target_name == ROCM_KERNEL_CUSTOM_CALL_TARGET {
            return operation
                .with_runtime_requirements([RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET)])
                .map_err(|error| KernelCallError::Invalid { message: error.to_string() });
        }
        Ok(operation)
    }
}

/// Returns the [`RuntimeProvider`] of the ROCm kernel runtime (i.e., `ryft.kernel.rocm`), which calls with the
/// [`ROCM_KERNEL_CUSTOM_CALL_TARGET`] target require. Creating it loads neither HIP nor a PJRT plugin.
///
/// Sessions do not install this provider by default. Add it to their runtime extensions with
/// [`RuntimeExtensions::with_provider`](ryft_xla::RuntimeExtensions::with_provider), starting from
/// [`RuntimeExtensions::new`](ryft_xla::RuntimeExtensions::new) to keep the built-in providers, and pass those to
/// [`SessionBuilder::runtime_extensions`](ryft_xla::SessionBuilder::runtime_extensions). A session initializes the
/// runtime only when a program requires it, at which point the provider rejects a client whose platform is not ROCm,
/// loads the HIP runtime, and registers the shared native handler with the PJRT plugin.
///
/// # Safety
///
/// The caller must control every program submitted by every session and session clone using this provider, including
/// restored executables and handwritten custom calls. Sharing this provider or an initialized extension returned by
/// [`RuntimeProvider::initialize`] grants its recipient the same capability and safety obligations. Each native image
/// must implement its declared ABI and satisfy the allocation bounds, alignment, access, aliasing, and ordering
/// requirements of [`RocmKernelLauncher::launch`]. Keep externally owned buffers and other native resources that the
/// kernel references live through device completion. Coordinate all users of shared device contexts to exclude graph
/// capture during launch and module cleanup, including final session teardown. Each context must outlive its cached
/// modules and no graph may retain them.
pub unsafe fn runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(RocmRuntimeProvider)
}

/// Name of the native type through which the built-in ROCm artifact handler recovers its session runtime.
const ROCM_RUNTIME_TYPE_NAME: &str = "ryft.kernel.rocm.runtime";

/// Explicit native type ID registered under [`ROCM_RUNTIME_TYPE_NAME`] and used to look up the session runtime.
const ROCM_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(ROCM_RUNTIME_TYPE_NAME);

/// Custom call buffer supplying one physical HIP pointer argument.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum RocmKernelBufferBinding {
    /// Read-only custom call operand at the specified index.
    Input(usize),

    /// Write-only custom call result at the specified index.
    Output(usize),
}

/// Persistent HIP artifact metadata, reconstructed through the canonical artifact validator.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RocmEnvelope {
    /// Supported payload version.
    version: u32,

    /// Complete HSACO bytes.
    image: Vec<u8>,

    /// Entry symbol.
    symbol: String,

    /// Exact AMD architecture.
    architecture: String,

    /// Physical launch grid.
    grid: [u32; 3],

    /// Physical block dimensions.
    block: [u32; 3],

    /// Dynamic shared memory required by the compiler.
    shared_memory_bytes: u32,

    /// Canonical logical parameter order mapped to FFI buffers.
    argument_bindings: Vec<RocmKernelBufferBinding>,

    /// Element type and static shape checked before native submission.
    parameter_types: Vec<(String, Vec<usize>)>,

    /// Exact operand count.
    input_count: usize,

    /// Exact result count.
    output_count: usize,
}

impl RocmEnvelope {
    /// Bounds JSON expansion before decoding a persisted executable payload.
    const MAXIMUM_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

    /// Validates canonical argument ordering and reconstructs native metadata before loading.
    fn artifact(&self) -> Result<RocmKernelArtifact, KernelCallError> {
        if self.version != 1
            || self.argument_bindings.len() != self.parameter_types.len()
            || self.input_count.checked_add(self.output_count) != Some(self.parameter_types.len())
        {
            return Err(KernelCallError::Invalid {
                message: "invalid rocm custom call schema or parameter count".into(),
            });
        }
        let mut inputs = 0;
        let mut outputs = 0;
        for binding in &self.argument_bindings {
            let valid = match binding {
                RocmKernelBufferBinding::Input(index) => {
                    let valid = *index == inputs;
                    inputs += 1;
                    valid
                }
                RocmKernelBufferBinding::Output(index) => {
                    let valid = *index == outputs;
                    outputs += 1;
                    valid
                }
            };
            if !valid {
                return Err(KernelCallError::Invalid {
                    message: "rocm buffer bindings do not follow canonical declaration order".into(),
                });
            }
        }
        if inputs != self.input_count || outputs != self.output_count {
            return Err(KernelCallError::Invalid {
                message: "rocm buffer counts differ from the declared signature".into(),
            });
        }
        if self.parameter_types.iter().any(|(element_type, _)| element_type != "f32") {
            return Err(KernelCallError::Invalid {
                message: "rocm pointer arguments require static F32 device arrays".into(),
            });
        }
        if self.parameter_types.iter().any(|(_, dimensions)| dimensions.contains(&0)) {
            return Err(KernelCallError::Invalid { message: "rocm pointer arguments require non-empty arrays".into() });
        }
        Ok(RocmKernelArtifact::new(
            Arc::from(self.image.clone()),
            self.symbol.clone(),
            self.architecture.clone(),
            self.parameter_types.len(),
            RocmKernelLaunchDimensions::new(self.grid, self.block, self.shared_memory_bytes)?,
        )?)
    }
}

/// Stable session allocation borrowed by XLA until all fences over whole executions complete.
struct RocmKernelRuntime {
    /// PJRT client against which this runtime validates invocation meshes.
    client: &'static Client<'static>,

    /// Concrete bounded HIP module owner.
    launcher: RocmKernelLauncher,
}

impl RocmKernelRuntime {
    /// Creates the HIP owner and idempotently registers the concrete ROCm handler.
    fn new(client: &'static Client<'static>) -> Result<Self, XlaError> {
        let launcher = RocmKernelLauncher::new()?;
        client.register_ffi_type(ROCM_RUNTIME_TYPE_NAME, ROCM_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
        client.register_ffi_handler(
            ROCM_KERNEL_CUSTOM_CALL_TARGET,
            "ROCM",
            FfiHandler::from(rocm_kernel_handler as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?;
        Ok(Self { client, launcher })
    }
}

impl RuntimeExtension for RocmKernelRuntime {
    fn validate(&self, mesh: &DeviceMesh) -> Result<(), XlaError> {
        self.client.validate_kernel_participants(mesh)?;
        Ok(())
    }

    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
        if !std::ptr::eq(self.client, resources.client()) {
            return Err(RuntimeError::InvalidConfiguration {
                identifier: ROCM_KERNEL_CUSTOM_CALL_TARGET.into(),
                reason: "runtime was initialized for another PJRT client".into(),
            }
            .into());
        }
        // SAFETY: The session owns this stable instance and retains its invocation lease until the whole launch
        // completes, and the handler reads the data only as a `RocmKernelRuntime` under `ROCM_RUNTIME_TYPE_ID`.
        let data = (self as *const Self).cast_mut().cast();
        unsafe { resources.add_ffi_user_data(FfiUserData::new(ROCM_RUNTIME_TYPE_ID, data)) }
    }
}

/// Lazily initializes HIP launch support for a selected PJRT client.
struct RocmRuntimeProvider;

impl RuntimeProvider for RocmRuntimeProvider {
    fn identifier(&self) -> &str {
        ROCM_KERNEL_CUSTOM_CALL_TARGET
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, XlaError> {
        requirement.validate_builtin(self.identifier())?;
        let platform = client.platform_name()?;
        if !platform.eq_ignore_ascii_case("rocm") {
            return Err(RuntimeError::UnsupportedPlatform {
                identifier: self.identifier().to_owned(),
                platform: platform.into_owned(),
            }
            .into());
        }
        Ok(Arc::new(RocmKernelRuntime::new(client)?))
    }
}

/// Decodes and validates the invocation before borrowing HIP buffer and stream handles.
fn launch_rocm_kernel(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let mut payload = None;
    let mut digest = None;
    for attribute in frame.attributes() {
        let (name, attribute) = attribute?;
        if name == "ryft.rocm.payload" || name == "ryft.rocm.sha256" {
            let Some(string) = attribute.string() else {
                return Err(FfiError::invalid_argument("rocm payload attributes must be strings"));
            };
            let slot = if name == "ryft.rocm.payload" { &mut payload } else { &mut digest };
            if slot.replace(string).is_some() {
                return Err(FfiError::invalid_argument("duplicate rocm payload attribute"));
            }
        }
    }
    let payload = payload.ok_or_else(|| FfiError::invalid_argument("missing rocm payload"))?;
    if payload.len() > RocmEnvelope::MAXIMUM_PAYLOAD_BYTES
        || digest != Some(hex::encode(Sha256::digest(payload.as_bytes())).as_str())
    {
        return Err(FfiError::invalid_argument("rocm payload exceeds its size limit or has an invalid digest"));
    }
    let envelope: RocmEnvelope =
        serde_json::from_str(payload).map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    let artifact = envelope.artifact().map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    if frame.input_count() != envelope.input_count || frame.output_count() != envelope.output_count {
        return Err(FfiError::invalid_argument("rocm frame buffer counts differ from the declared signature"));
    }
    let (context, data) = frame.session_runtime_data(ROCM_RUNTIME_TYPE_ID, "ROCm")?;
    // SAFETY: The runtime preparation hook inserts this pointer. Its session retains the stable instance through
    // completion.
    let runtime = unsafe { &*data.cast::<RocmKernelRuntime>() };
    // Each raw buffer pointer stays valid for the duration of this handler call, because XLA owns the operand and
    // result buffers of the invocation until the handler returns and the launch below is enqueued on its stream.
    let mut arguments = Vec::new();
    for (binding, (_, dimensions)) in envelope.argument_bindings.iter().zip(&envelope.parameter_types) {
        let buffer = match *binding {
            RocmKernelBufferBinding::Input(index) => {
                let FfiInput::Buffer { buffer } = frame.input(index)?;
                buffer
            }
            RocmKernelBufferBinding::Output(index) => {
                let FfiOutput::Buffer { buffer } = frame.output(index)?;
                buffer
            }
        };
        buffer.validate_type_and_shape(FfiBufferType::F32, dimensions, "ROCm")?;
        arguments.push(
            // SAFETY: XLA owns this device buffer for the duration of the invocation, as explained above.
            unsafe { RocmDevicePointer::from_raw(buffer.data()) }.map_err(FfiError::from)?,
        );
    }
    // SAFETY: XLA supplies the ordering of the current stream and owns the buffers of the primary context. The HIP
    // owner validates capture, device, artifact resources, and module lifetime, and the session retains its existing
    // execution fence.
    let stream = unsafe { RocmStream::from_raw(context.stream()?) }.map_err(FfiError::from)?;
    // SAFETY: The same ownership of the stream and buffers covers the launch, which the session fence outlives.
    unsafe { runtime.launcher.launch(&artifact, &RocmKernelLaunch::new(stream, arguments)) }.map_err(FfiError::from)
}

/// Concrete XLA FFI entry point for the HIP artifact owner.
unsafe extern "C" fn rocm_kernel_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA supplies a call frame that outlives this invocation.
    unsafe {
        FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |frame| match frame.stage() {
            FfiExecutionStage::Execution => launch_rocm_kernel(frame),
            _ => Ok(()),
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrValue, ArrayOperation, ArrayType, CustomCallBatching, EffectClasses, Layout, Placeholder,
        ProgramBuilder, ReferenceRead, ReferenceWrite, StridedLayout, TiledLayout,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelDefinition, KernelOperation, KernelParameter,
        MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_xla::{KernelCustomCall, Platform, RuntimeExtensions};

    use super::*;

    /// Uses the same public portable macro and pointer order as the native vector fixture.
    #[kernel(crate = "ryft_kernels")]
    fn vector(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [256])] output: &mut Array,
    ) {
        output.store(left.load() + right.load());
    }

    /// A scalar identity with a functional read-write alias and no external reference slot.
    fn definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Shares the compiler-produced HSACO fixture validated by this crate's artifact tests.
    fn artifact() -> RocmKernelArtifact {
        RocmKernelArtifact::new(
            Arc::from(include_bytes!("fixtures/vector-gfx942.hsaco").as_slice()),
            "ryft_kernel",
            "gfx942",
            3,
            RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn test_kernel_call_error_from_error() {
        let error = KernelCallError::from(Error::Unavailable { message: "missing HIP runtime".into() });
        assert_eq!(error.to_string(), "missing HIP runtime");
        assert!(matches!(
            error,
            KernelCallError::Platform(error) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::Unavailable { message }) if message == "missing HIP runtime",
            ),
        ));
    }

    #[test]
    fn test_ffi_error_from_error() {
        assert!(matches!(
            FfiError::from(Error::invalid_argument("invalid launch dimensions")),
            FfiError::InvalidArgument { message, .. } if message == "invalid launch dimensions",
        ));
        assert!(matches!(
            FfiError::from(Error::unavailable("rocm graph capture is unsupported")),
            FfiError::Unavailable { message, .. } if message == "rocm graph capture is unsupported",
        ));
        assert!(matches!(
            FfiError::from(Error::Driver { operation: "hipModuleLaunchKernel", code: 700 }),
            FfiError::Internal { message, .. }
                if message == "hip function `hipModuleLaunchKernel` failed with error code `700`",
        ));
        assert!(matches!(
            FfiError::from(Error::internal("invalid stream device")),
            FfiError::Internal { message, .. } if message == "invalid stream device",
        ));
    }

    #[test]
    fn test_xla_error_from_error() {
        let error = XlaError::from(Error::Unavailable { message: "missing HIP runtime".into() });
        assert_eq!(error.to_string(), "missing HIP runtime");
        assert!(matches!(
            error.downcast_custom::<Error>(),
            Some(Error::Unavailable { message }) if message == "missing HIP runtime",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_new() {
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned());
        assert_eq!(adapter.target_name, ROCM_KERNEL_CUSTOM_CALL_TARGET);
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let vector_definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = vector_definition.verify().unwrap();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned());
        let artifact = artifact();
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let (decoded, restored) = RocmKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
        assert_eq!(decoded, adapter);
        assert_eq!(restored.image(), artifact.image());
        assert_eq!(restored.launch_dimensions(), artifact.launch_dimensions());
        assert_eq!(decoded.custom_call(&verified, &restored).unwrap().to_string(), operation.to_string());

        // Compiler-annotated calls pass when their identity matches `verified` and fail when mismatched or incomplete.
        let custom_call = KernelCustomCall::from_output(&verified, b"configuration", &artifact, &adapter).unwrap();
        assert_eq!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap().0,
            adapter
        );
        let incomplete = operation.clone().with_attribute("ryft.kernel.schema", 1i64);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &incomplete),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));
        let other = definition();
        let other_verified = other.verify().unwrap();
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&other_verified, custom_call.operation()),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));

        // Equivalent dense row-major input layouts pass, while mismatched counts, non-row-major layouts, and changed
        // batching policies are rejected.
        let equivalent = operation
            .clone()
            .with_input_layouts([Some(Layout::Tiled(TiledLayout::new(vec![0], Vec::new()))), None]);
        assert_eq!(RocmKernelCustomCallAdapter::from_custom_call(&verified, &equivalent).unwrap().0, adapter);
        assert_eq!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &operation.clone().with_input_layouts(Vec::new()))
                .unwrap()
                .0,
            adapter,
        );
        let wrong_layout_count = operation.clone().with_input_layouts([None]);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &wrong_layout_count),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call signature differs from its verified kernel",
        ));
        let non_contiguous =
            operation.clone().with_input_layouts([Some(Layout::Strided(StridedLayout::new(vec![8]))), None]);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &non_contiguous),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call signature differs from its verified kernel",
        ));
        let changed_batching = operation.clone().with_batching(CustomCallBatching::BroadcastAll);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &changed_batching),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call signature differs from its verified kernel",
        ));

        let mut corrupted = CustomCallOperation::new(operation.target_name(), operation.output_types().to_vec());
        for (name, value) in operation.attributes() {
            if name != "ryft.rocm.sha256" {
                corrupted = corrupted.with_attribute(name, value.clone());
            }
        }
        let corrupted = corrupted.with_attribute("ryft.rocm.sha256", "corrupted");
        assert!(matches!(RocmKernelCustomCallAdapter::from_custom_call(&verified, &corrupted),
            Err(KernelCallError::Invalid { message })
                if message == "rocm payload exceeds its size limit or has an invalid digest"));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_configuration_key() {
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned());
        assert_eq!(
            <RocmKernelCustomCallAdapter as KernelCustomCallAdapter<RocmKernelArtifact>>::configuration_key(&adapter)
                .unwrap(),
            br#"[1,"ryft.kernel.rocm"]"#
        );
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        let operation = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
            .custom_call(&verified, &artifact())
            .unwrap();
        assert_eq!(operation.target_name(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(
            operation.runtime_requirements().unwrap(),
            vec![RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET)]
        );
        assert_eq!(operation.output_types(), &[r#type]);
        assert!(operation.input_output_aliases().is_empty());
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_empty_grid() {
        // An empty parallel axis after large extents flattens to zero programs (`[1, 1, 1]`) without overflowing.
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![
                GridAxis::parallel(32_768usize),
                GridAxis::parallel(65_536usize),
                GridAxis::parallel(0usize),
            ])
            .unwrap(),
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (r#type, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        let operation = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
            .custom_call(&verified, &artifact())
            .unwrap();
        assert!(operation.output_types().is_empty());
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_empty_arrays() {
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(empty, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
                .custom_call(&verified, &artifact()),
            Err(KernelCallError::Invalid { message })
                if message == "rocm pointer arguments require non-empty arrays",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_changed_grid() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let artifact = artifact()
            .with_launch_dimensions(RocmKernelLaunchDimensions::new([2, 1, 1], [256, 1, 1], 0).unwrap())
            .unwrap();
        assert!(matches!(RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
            .custom_call(&definition.verify().unwrap(), &artifact),
            Err(KernelCallError::Invalid { message })
                if message == "rocm artifact grid differs from the verified parallel grid"));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_effects() {
        for effect in [
            EffectClass::OrderedIo,
            EffectClass::DeviceOrderedIo,
            EffectClass::UnorderedIo,
            EffectClass::OrderedState,
            EffectClass::OrderedAssertion,
        ] {
            let logical = definition().operation().clone();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            builder.add_input(logical.parameters()[0].body_type());
            builder
                .add_instruction(
                    ArrayOperation::<Array>::CustomCall(
                        CustomCallOperation::new("test.external", vec![]).with_effect_class(effect),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap();
            let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
            let definition = KernelDefinition::new(logical, body).unwrap();
            let verified = definition.verify().unwrap();
            let result = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
                .custom_call(&verified, &artifact());
            assert!(matches!(result,
                Err(KernelCallError::UnsupportedEffect { effect: actual }) if actual == effect));
        }

        // Boundary assertions are also rejected even when the body itself has no assertion effect.
        let coordinate = MappingExpression::GridCoordinate(0);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        let boundary_assertion: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert_eq!(boundary_assertion.body().effects().classes(), EffectClasses::NONE);
        let verified = boundary_assertion.verify().unwrap();
        assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert!(matches!(
            RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned())
                .custom_call(&verified, &artifact()),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_aliases() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET.to_owned());
        assert!(matches!(adapter.custom_call(&verified, &artifact()), Err(KernelCallError::Invalid { message })
            if message == "rocm custom call adapter requires specialized prefetch and no read-write aliases"));
    }

    #[test]
    fn test_runtime_provider() {
        // SAFETY: This test only inspects the provider or requests initialization on the CPU.
        let provider = unsafe { runtime_provider() };
        assert_eq!(provider.identifier(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        assert!(extensions.identifiers().any(|identifier| identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_runtime_provider_initialize() {
        let client = Platform::Cpu.client(None).unwrap();
        // SAFETY: This test only inspects the provider or requests initialization on the CPU.
        let provider = unsafe { runtime_provider() };
        assert!(matches!(
            provider.initialize(client, &RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET)),
            Err(XlaError::Runtime(RuntimeError::UnsupportedPlatform { identifier, platform }))
                if identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET && platform == "cpu",
        ));
        let requirement = RuntimeRequirement::new(ROCM_KERNEL_CUSTOM_CALL_TARGET, 2).unwrap();
        assert!(matches!(provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_rocm_envelope_artifact_rejects_invalid_bindings() {
        let mut envelope = RocmEnvelope {
            version: 1,
            image: vec![],
            symbol: "ryft_kernel".into(),
            architecture: "gfx942".into(),
            grid: [1; 3],
            block: [256, 1, 1],
            shared_memory_bytes: 0,
            argument_bindings: vec![RocmKernelBufferBinding::Input(1)],
            parameter_types: vec![("f32".into(), vec![256])],
            input_count: 1,
            output_count: 0,
        };
        assert!(matches!(envelope.artifact(), Err(KernelCallError::Invalid { message })
            if message == "rocm buffer bindings do not follow canonical declaration order"));
        envelope.argument_bindings = vec![RocmKernelBufferBinding::Input(0)];
        for invalid_type in ["F32", "i32"] {
            envelope.parameter_types = vec![(invalid_type.into(), vec![256])];
            assert!(matches!(envelope.artifact(), Err(KernelCallError::Invalid { message })
                if message == "rocm pointer arguments require static F32 device arrays"));
        }
        envelope.parameter_types = vec![("f32".into(), vec![0])];
        assert!(matches!(envelope.artifact(), Err(KernelCallError::Invalid { message })
            if message == "rocm pointer arguments require non-empty arrays"));
        envelope.parameter_types = vec![("f32".into(), vec![256])];
        envelope.version = 2;
        assert!(matches!(envelope.artifact(), Err(KernelCallError::Invalid { message })
            if message == "invalid rocm custom call schema or parameter count"));
    }
}
