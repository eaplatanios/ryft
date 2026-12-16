//! XLA integration of ROCm artifacts, including custom call construction, payload reconstruction, and execution.
//!
//! [`RocmKernelCustomCallAdapter`] builds XLA custom calls from validated HSACO [`RocmKernelArtifact`]s. The versioned
//! payload records each artifact and its pointer bindings. [`RocmKernelCustomCallAdapter::from_custom_call`] reads and
//! validates the payload before native loading. Hosts without HIP can build and validate these calls.
//!
//! Calls with the [`ROCM_KERNEL_CUSTOM_CALL_TARGET`] target require the ROCm kernel runtime. It loads HIP, registers
//! a typed GPU handler with the PJRT plugin and launches artifacts on the invocation's stream. The Triton compiler
//! binding supplies this runtime automatically for locally compiled kernels. For trusted raw calls and executables
//! restored from bytes, add [`runtime_provider`] to the session's runtime extensions.
//!
//! ```no_run
//! # use ryft_pjrt::Client;
//! # use ryft_xla::{Error, RuntimeExtensions, Session};
//! # unsafe fn trusted_session(client: &'static Client<'static>) -> Result<Session, Error> {
//! // SAFETY: The caller controls the code and ABI and excludes capture. PJRT shares the launcher's HIP runtime,
//! // preserves buffers through completion even on error and allows progress during initialization and cleanup.
//! let provider = unsafe { ryft_rocm::xla::runtime_provider() };
//! let extensions = RuntimeExtensions::new().with_provider(provider)?;
//! Session::builder().client(client).runtime_extensions(extensions).build()
//! # }
//! ```
//!
//! AMD hardware execution of this runtime remains unqualified.

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{
    CustomCallAttribute, CustomCallOperation, DataType, DeviceMesh, EffectClass, EffectsSummary, Memory, Operation,
    Typed,
};
use ryft_kernels::{GridExecution, KernelEffects, KernelExtension, KernelParameterAccess, VerifiedKernel};
use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiInput, FfiOutput, FfiTypeId,
    FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_pjrt::{Client, Error as PjrtError};
use ryft_xla::{
    ClientKernelExtension, CustomCallOperationExtension, CustomCallOperationKernelExtension, Error as XlaError,
    ExecutionResources, FfiCallFrameExtension, KernelCallError, KernelCallOperationExtension, KernelCustomCallAdapter,
    RuntimeError, RuntimeExtension, RuntimeProvider, RuntimeRequirement, ToPjrt, encode_bounded_metadata,
};

use crate::artifacts::MAXIMUM_PARAMETER_COUNT;
use crate::{
    Error, RocmDevicePointer, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions, RocmKernelLauncher,
    RocmStream,
};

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
            error @ (Error::Driver { .. } | Error::Submission { .. } | Error::Internal { .. }) => {
                Self::internal(error.to_string())
            }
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
/// Parameters must be non-empty, static [`DataType::F32`] device arrays in dense row-major layouts. Each read-only
/// parameter supplies an input and each write-only parameter an output, in declaration order. Specialize scalar
/// prefetch before verifying the kernel. Read-write aliases and effects other than [`KernelEffects::Local`] are
/// unsupported. In particular, the handler cannot carry an assertion token for a check in the body or a window mapping.
///
/// The grid must be static and parallel. The compiler must flatten it onto the first physical axis and mask the single
/// physical program emitted for an empty grid. The image and the complete JSON payload each have a separate 64 MiB
/// limit. Encoding the image as decimal bytes can exceed the payload limit even for a valid artifact.
///
/// Only use trusted compiler output with [`runtime_provider`]. Neither a payload digest nor a matching pointer
/// signature proves that the native image implements the verified kernel or uses the declared launch geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmKernelCustomCallAdapter {
    /// Explicitly selected registered handler.
    target_name: String,
}

impl RocmKernelCustomCallAdapter {
    /// Version of the adapter configuration key.
    const CONFIGURATION_KEY_VERSION: u32 = 1;

    /// Version of the serialized ROCm custom call payload. Compiler adapters include it in their configuration keys.
    pub const ENVELOPE_VERSION: u32 = 1;

    /// Selects an existing handler. The built-in handler is [`ROCM_KERNEL_CUSTOM_CALL_TARGET`].
    #[inline]
    pub fn new(target_name: impl Into<String>) -> Self {
        Self { target_name: target_name.into() }
    }

    /// Reconstructs an adapter and artifact from a custom call and checks the payload and logical signature before
    /// loading native code. If the call has `ryft.kernel.*` identity annotations, the semantic digest must match the
    /// verified kernel. Only the format of the configuration digest is checked here. To verify its value, pass the
    /// original producer and adapter keys to [`CustomCallOperationKernelExtension::validate_kernel_identity`].
    ///
    /// The adapter does not validate producer-specific annotations (e.g., `ryft.triton.*`). Keep the original operation
    /// to preserve those annotations and any runtime requirements declared by an external handler.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] for a corrupt or oversized payload, invalid runtime requirements or kernel identity
    /// annotations, an unsupported kernel, or a signature that differs from the verified kernel.
    pub fn from_custom_call<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        operation: &CustomCallOperation,
    ) -> Result<(Self, RocmKernelArtifact), KernelCallError> {
        let envelope = RocmEnvelope::from_operation(operation)?;
        let artifact = envelope.artifact()?;

        operation.validate_kernel_identity(kernel, None)?;
        let requirements = operation
            .runtime_requirements()
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;

        let adapter = Self::new(operation.target_name());
        let (expected_envelope, expected) = adapter.signature(kernel, &artifact)?;
        let inputs = kernel.definition().operation().parameter_input_types().cloned().collect::<Vec<_>>();

        // XLA accepts either implicit or explicit dense row-major layouts on both sides of the call.
        let layouts = operation.input_layouts();
        let inputs_match = layouts.is_empty()
            || (layouts.len() == inputs.len()
                && inputs.iter().zip(layouts).all(|(input, layout)| {
                    input.clone().with_layout(layout.clone()).has_contiguous_row_major_layout()
                }));

        let outputs = operation.output_types();
        let outputs_match = outputs.len() == expected.output_types().len()
            && outputs.iter().zip(expected.output_types()).all(|(actual, expected)| {
                actual.has_contiguous_row_major_layout()
                    && actual.clone().with_layout(None) == expected.clone().with_layout(None)
            });

        // External handlers may declare their own requirements. The built-in handler needs exactly its runtime.
        if envelope != expected_envelope
            || !inputs_match
            || !outputs_match
            || operation.effect_class() != expected.effect_class()
            || operation.input_output_aliases() != expected.input_output_aliases()
            || operation.batching() != expected.batching()
            || (adapter.target_name == ROCM_KERNEL_CUSTOM_CALL_TARGET
                && requirements != [RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET)])
        {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call signature differs from its verified kernel".into(),
            });
        }

        operation.infer_output_types(&inputs, &[])?;
        Ok((adapter, artifact))
    }

    /// Returns the selected custom call target.
    #[inline]
    pub fn target_name(&self) -> &str {
        &self.target_name
    }

    /// Builds the physical argument bindings and logical boundary without copying or serializing the image.
    fn signature<'o, Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        artifact: &'o RocmKernelArtifact,
    ) -> Result<(RocmEnvelope<'o>, CustomCallOperation), KernelCallError> {
        if self.target_name.is_empty() || self.target_name.contains('\0') {
            return Err(KernelCallError::Invalid {
                message: "rocm custom call target name must be non-empty and must not contain a NUL byte".into(),
            });
        }

        Self::validate_effects(kernel.effects())?;

        let logical = kernel.definition().operation();
        let grid = logical.grid();
        let parallel = grid
            .parallel_count()
            .filter(|_| grid.axes().iter().all(|axis| axis.execution() == GridExecution::Parallel))
            .ok_or_else(|| KernelCallError::Invalid {
                message: "rocm custom call adapter requires a static parallel grid".into(),
            })?;

        if parallel > i32::MAX as usize {
            return Err(KernelCallError::Invalid {
                message: "rocm grid exceeds the signed native launch range".into(),
            });
        }

        // Triton emits one masked physical program for an empty logical grid. The compiler owns the mask.
        if artifact.launch_dimensions().grid() != [parallel.max(1) as u32, 1, 1] {
            return Err(KernelCallError::Invalid {
                message: "rocm artifact grid differs from the verified parallel grid".into(),
            });
        }

        // Verification already requires specialized scalar prefetch. Only array parameters reach this ABI.
        if artifact.parameter_count() != logical.parameters().len() {
            return Err(KernelCallError::Invalid {
                message: "rocm artifact argument count differs from the logical signature".into(),
            });
        }

        let mut input_layouts = Vec::new();
        let mut outputs = Vec::new();
        let mut bindings = Vec::with_capacity(artifact.parameter_count());
        let mut parameter_types = Vec::with_capacity(artifact.parameter_count());

        for parameter in logical.parameters() {
            let r#type = parameter.r#type();
            let dimensions = r#type
                .static_dimensions()
                .filter(|_| r#type.memory() == Memory::Device && r#type.data_type() == DataType::F32)
                .ok_or_else(|| KernelCallError::Invalid {
                    message: "rocm pointer arguments require static `F32` device arrays".into(),
                })?;

            if dimensions.contains(&0) {
                return Err(KernelCallError::Invalid {
                    message: "rocm pointer arguments require non-empty arrays".into(),
                });
            }

            parameter_types.push((r#type.data_type().to_pjrt().to_string(), dimensions));
            match parameter.access() {
                KernelParameterAccess::ReadOnly => {
                    bindings.push(RocmKernelBufferBinding::Input(input_layouts.len()));
                    input_layouts.push(r#type.layout().cloned());
                }
                KernelParameterAccess::WriteOnly => {
                    bindings.push(RocmKernelBufferBinding::Output(outputs.len()));
                    outputs.push(r#type.into_owned());
                }
                KernelParameterAccess::ReadWrite => {
                    return Err(KernelCallError::Invalid {
                        message: "rocm custom call adapter does not support read-write aliases".into(),
                    });
                }
            }
        }

        logical.validate_dense_row_major_buffers("rocm kernel")?;

        let launch = artifact.launch_dimensions();
        let envelope = RocmEnvelope {
            version: Self::ENVELOPE_VERSION,
            image: Cow::Borrowed(artifact.image()),
            symbol: artifact.entry_name().to_owned(),
            architecture: artifact.target().to_owned(),
            grid: launch.grid(),
            block: launch.block(),
            shared_memory_bytes: launch.dynamic_shared_memory_bytes(),
            argument_bindings: bindings,
            parameter_types,
            input_count: input_layouts.len(),
            output_count: outputs.len(),
        };

        let operation = CustomCallOperation::new(&self.target_name, outputs).with_input_layouts(input_layouts);
        Ok((envelope, operation))
    }

    /// Rejects external effects and unresolved transformation obligations before building the pointer signature.
    fn validate_effects(effects: EffectsSummary) -> Result<(), KernelCallError> {
        match KernelEffects::from(effects) {
            KernelEffects::Local => Ok(()),
            KernelEffects::OrderedAssertion => {
                Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion })
            }
            KernelEffects::DeferredWork => {
                Err(KernelCallError::Invalid { message: "kernel has unresolved transformation obligations".into() })
            }
            KernelEffects::Unsupported(effect) => Err(KernelCallError::UnsupportedEffect { effect }),
        }
    }
}

impl<Extension: KernelExtension> KernelCustomCallAdapter<RocmKernelArtifact, Extension>
    for RocmKernelCustomCallAdapter
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(serde_json::to_vec(&(Self::CONFIGURATION_KEY_VERSION, &self.target_name))?)
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        artifact: &RocmKernelArtifact,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let (envelope, operation) = self.signature(kernel, artifact)?;
        let payload = encode_bounded_metadata(&envelope, RocmEnvelope::MAXIMUM_PAYLOAD_BYTES)?
            .ok_or_else(|| KernelCallError::Invalid { message: "rocm payload exceeds its size limit".into() })?;
        let operation = operation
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

/// Returns the [`RuntimeProvider`] required by calls to [`ROCM_KERNEL_CUSTOM_CALL_TARGET`]. Creating the provider loads
/// neither HIP nor a PJRT plugin.
///
/// Ordinary `#[kernel]` calls compiled with Triton receive a private launcher automatically. For trusted
/// native calls or executables restored from bytes, add the provider to the session's runtime extensions
/// with [`RuntimeExtensions::with_provider`](ryft_xla::RuntimeExtensions::with_provider), starting from
/// [`RuntimeExtensions::new`](ryft_xla::RuntimeExtensions::new) to keep the built-in providers, and pass those to
/// [`SessionBuilder::runtime_extensions`](ryft_xla::SessionBuilder::runtime_extensions). A session initializes the
/// runtime only when a program requires it, at which point the provider rejects a client whose platform is not ROCm,
/// loads HIP and registers the shared handler using the plugin's FFI and GPU custom call extensions. Registration fails
/// if another handler already owns this target. The session retains loaded modules until teardown. A cache miss beyond
/// the [launcher's limits](RocmKernelLauncher) fails before submission.
///
/// # Safety
///
/// The caller must control every program submitted by every session and session clone using this provider, including
/// restored executables and handwritten custom calls. Sharing this provider or an initialized extension returned by
/// [`RuntimeProvider::initialize`] grants its recipient the same capability and safety obligations. Each native image
/// must meet the [`RocmKernelLauncher::launch`] requirements, including the restrictions on automatic module work and
/// managed globals. Keep externally owned buffers and other native resources that the kernel references live through
/// device completion. Establish completion before reusing them even if the invocation returns an error.
///
/// PJRT and the launcher must share one HIP runtime. The plugin must keep the stream and buffers valid until queued
/// work completes, even if the handler reports an error after submission. Follow the first launch requirements of
/// [`RocmKernelLauncher::launch`] if other code registers static managed globals.
///
/// Coordinate all HIP users to exclude graph capture during launch and cleanup, including final session teardown. This
/// includes command buffer recording by other XLA programs. No graph may retain cached modules. Cleanup can synchronize
/// each device, so all its streams must be able to finish independently of the caller. Keep the runtime and devices
/// live without reset until cleanup completes.
pub unsafe fn runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(RocmRuntimeProvider)
}

/// Version the pointee independently of the serialized target. Earlier handlers expect a pointer to the session runtime
/// itself, so they must not find this launcher's address under their type ID.
const ROCM_LAUNCHER_TYPE_NAME: &str = "ryft.kernel.rocm.launcher.v1";

/// Explicit native type ID registered under [`ROCM_LAUNCHER_TYPE_NAME`] and used to look up the launcher.
const ROCM_LAUNCHER_TYPE_ID: FfiTypeId = FfiTypeId::from_name(ROCM_LAUNCHER_TYPE_NAME);

/// Custom call buffer supplying one physical HIP pointer argument.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum RocmKernelBufferBinding {
    /// Read-only custom call input at the specified index.
    Input(usize),

    /// Write-only custom call result at the specified index.
    Output(usize),
}

/// Persistent HIP artifact metadata, reconstructed through the canonical artifact validator.
#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RocmEnvelope<'o> {
    /// Supported payload version.
    version: u32,

    /// HSACO bytes borrowed from the artifact during construction and owned after decoding.
    image: Cow<'o, [u8]>,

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

    /// Exact input count.
    input_count: usize,

    /// Exact output count.
    output_count: usize,
}

impl RocmEnvelope<'_> {
    /// Bounds JSON expansion before decoding a persisted executable payload.
    const MAXIMUM_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

    /// Reads the two string attributes shared by built-in and external handlers.
    fn from_operation(operation: &CustomCallOperation) -> Result<Self, KernelCallError> {
        let attribute = |name: &str| {
            let mut values = operation.attributes().iter().filter(|(key, _)| key == name);
            match (values.next(), values.next()) {
                (Some((_, CustomCallAttribute::String(value))), None) => Ok(value.as_str()),
                _ => {
                    Err(KernelCallError::Invalid { message: format!("expected exactly one string attribute `{name}`") })
                }
            }
        };

        Self::decode(attribute("ryft.rocm.payload")?, attribute("ryft.rocm.sha256")?)
    }

    /// Extracts the payload and digest from XLA's native attribute list before reading any buffers.
    fn from_frame(frame: &FfiCallFrame<'_>) -> Result<Self, FfiError> {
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
        let digest = digest.ok_or_else(|| FfiError::invalid_argument("missing rocm payload digest"))?;
        Self::decode(payload, digest).map_err(|error| FfiError::invalid_argument(error.to_string()))
    }

    /// Checks the encoded size and digest before decoding the embedded native image.
    fn decode(payload: &str, digest: &str) -> Result<Self, KernelCallError> {
        if payload.len() > Self::MAXIMUM_PAYLOAD_BYTES {
            return Err(KernelCallError::Invalid { message: "rocm payload exceeds its size limit".into() });
        }

        if hex::encode(Sha256::digest(payload.as_bytes())) != digest {
            return Err(KernelCallError::Invalid { message: "rocm payload digest mismatch".into() });
        }
        Ok(serde_json::from_str(payload)?)
    }

    /// Validates canonical argument ordering and reconstructs native metadata before loading.
    fn artifact(&self) -> Result<RocmKernelArtifact, KernelCallError> {
        if self.version != RocmKernelCustomCallAdapter::ENVELOPE_VERSION
            || !(1..=MAXIMUM_PARAMETER_COUNT).contains(&self.parameter_types.len())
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
            match *binding {
                RocmKernelBufferBinding::Input(index) if index == inputs => inputs += 1,
                RocmKernelBufferBinding::Output(index) if index == outputs => outputs += 1,
                _ => {
                    return Err(KernelCallError::Invalid {
                        message: "rocm buffer bindings do not follow canonical declaration order".into(),
                    });
                }
            }
        }

        if inputs != self.input_count || outputs != self.output_count {
            return Err(KernelCallError::Invalid {
                message: "rocm buffer counts differ from the declared signature".into(),
            });
        }

        if self.parameter_types.iter().any(|(element_type, _)| element_type != "f32") {
            return Err(KernelCallError::Invalid {
                message: "rocm pointer arguments require static `F32` device arrays".into(),
            });
        }

        if self.parameter_types.iter().any(|(_, dimensions)| dimensions.contains(&0)) {
            return Err(KernelCallError::Invalid { message: "rocm pointer arguments require non-empty arrays".into() });
        }

        Ok(RocmKernelArtifact::new(
            Arc::from(self.image.as_ref()),
            self.symbol.clone(),
            self.architecture.clone(),
            self.parameter_types.len(),
            RocmKernelLaunchDimensions::new(self.grid, self.block, self.shared_memory_bytes)?,
        )?)
    }

    /// Checks arity before resolving the buffers in kernel parameter order. Each lookup checks its type and dimensions
    /// before exposing the buffer to the launcher.
    fn buffers<'o>(
        &self,
        frame: &'o FfiCallFrame<'o>,
    ) -> Result<impl Iterator<Item = Result<FfiBuffer<'o>, FfiError>>, FfiError> {
        if frame.input_count() != self.input_count || frame.output_count() != self.output_count {
            return Err(FfiError::invalid_argument("rocm frame buffer counts differ from the declared signature"));
        }

        Ok(self.argument_bindings.iter().zip(&self.parameter_types).map(move |(binding, (_, dimensions))| {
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

            buffer.validate_type_and_shape(FfiBufferType::F32, dimensions, "rocm")?;
            Ok(buffer)
        }))
    }
}

/// Session extension that shares its launcher with each invocation until device completion.
struct RocmKernelRuntime {
    /// PJRT client against which this runtime validates invocation meshes.
    client: &'static Client<'static>,

    /// Concrete bounded HIP module owner.
    launcher: Arc<RocmKernelLauncher>,
}

impl RocmKernelRuntime {
    /// Creates the HIP owner and idempotently registers the concrete ROCm handler.
    fn new(client: &'static Client<'static>) -> Result<Self, XlaError> {
        let launcher = Arc::new(RocmKernelLauncher::new()?);
        Self::register(client, ROCM_KERNEL_CUSTOM_CALL_TARGET)?;
        Ok(Self { client, launcher })
    }

    /// Registers the launcher's type and handler in the plugin's shared registry.
    fn register(client: &Client<'_>, target: &str) -> Result<(), PjrtError> {
        client.register_ffi_type(ROCM_LAUNCHER_TYPE_NAME, ROCM_LAUNCHER_TYPE_ID, FfiTypeInformation::new(None))?;

        // The generic FFI registration in the supported plugin discards handler conflicts. The typed GPU extension
        // propagates them, while allowing repeated registration of this exact handler across sessions.
        client.register_gpu_custom_call(target, FfiHandler::from(rocm_kernel_handler as XLA_FFI_Handler))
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

        // A forwarding extension may drop this runtime as soon as preparation returns.
        let data = Arc::as_ptr(&self.launcher).cast_mut().cast();
        resources.retain(Arc::clone(&self.launcher));

        // SAFETY: The invocation keeps the launcher at this address through completion. The handler borrows it as a
        // `RocmKernelLauncher` under the same type ID.
        unsafe { resources.add_ffi_user_data(FfiUserData::new(ROCM_LAUNCHER_TYPE_ID, data)) }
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
    // Reject calls without a session launcher before hashing and decoding the image.
    let (context, data) = frame.session_runtime_data(ROCM_LAUNCHER_TYPE_ID, "ROCm")?;
    let envelope = RocmEnvelope::from_frame(frame)?;
    let artifact = envelope.artifact().map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    let buffers = envelope.buffers(frame)?;

    let mut arguments = Vec::with_capacity(artifact.parameter_count());
    for buffer in buffers {
        let buffer = buffer?;

        // SAFETY: XLA keeps each device buffer alive through the work enqueued on the invocation's stream.
        arguments.push(unsafe { RocmDevicePointer::from_c_api(buffer.data()) }?);
    }

    // SAFETY: XLA provides a live primary context stream and orders buffer reuse after the enqueued work.
    let stream = unsafe { RocmStream::from_c_api(context.stream()?) }?;

    // SAFETY: `RocmKernelRuntime::prepare` retains the launcher through completion under this type ID.
    let launcher = unsafe { &*data.cast::<RocmKernelLauncher>() };

    // SAFETY: The provider's caller guarantees a trusted image, compatible ABI, and exclusion of graph capture. The
    // invocation retains the launcher and XLA owns the stream and buffers through device completion.
    unsafe { launcher.launch(&artifact, &RocmKernelLaunch::new(stream, arguments)) }.map_err(FfiError::from)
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{OnceLock, Weak};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, CustomCall, CustomCallBatching, EffectClasses, Layout, ReferenceRead, ReferenceWrite,
        StagedFunction, StridedLayout, TiledLayout,
    };
    use ryft_kernels::{Grid, GridAxis, KERNEL_KEY_VERSION, KernelCallOperation, KernelDefinition, ParameterWindow};
    use ryft_macros::kernel;
    use ryft_pjrt::extensions::ffi::FfiHandlerTraits;
    use ryft_pjrt::{ClientOptions, CpuClientOptions};
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, KernelCustomCall, Platform, RuntimeExtensions, Session, Type, Value,
    };

    use crate::launchers::tests::test_launcher;
    use crate::tests::{dot_artifact, vector_artifact};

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

    /// Matches the native vector fixture with the destination supplied as an aliased input.
    #[kernel(crate = "ryft_kernels")]
    fn vector_in_place(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[inout(data_type = F32, rank = 1)] destination: &mut Array,
    ) {
        destination.store(left.load() + right.load());
    }

    /// Returns the logical kernel compiled into the vector addition fixture.
    fn vector_definition() -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        vector::definition(&r#type, &r#type).unwrap()
    }

    /// Builds a complete call so each reconstruction test can change just the property under test.
    fn vector_call(target: &str) -> CustomCallOperation {
        let definition = vector_definition();
        RocmKernelCustomCallAdapter::new(target)
            .custom_call(&definition.verify().unwrap(), &vector_artifact())
            .unwrap()
    }

    /// Verifies the logical signature before testing adapter admission. Never execute the resulting call because the
    /// vector fixture writes its third argument and these parameters are all read-only.
    fn read_only_call(
        axes: Vec<GridAxis>,
        r#type: ArrayType,
        parameter_count: usize,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let call = KernelCallOperation::from_windows(
            Grid::new(axes).unwrap(),
            vec![(r#type, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray); parameter_count],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();

        RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET).custom_call(&verified, &vector_artifact())
    }

    /// Keeps the payload and annotations intact while changing the call target or output declaration.
    fn with_attributes(operation: &CustomCallOperation, target: &str, output: ArrayType) -> CustomCallOperation {
        let mut call = CustomCallOperation::new(target, vec![output]);
        for (name, value) in operation.attributes() {
            call = call.with_attribute(name, value.clone());
        }
        call
    }

    /// Invokes a CPU handler with two independent scalar inputs and a separate output. No test borrows a CPU buffer as
    /// a device pointer or requests a HIP stream.
    fn execute_on_cpu(
        call: CustomCallOperation,
        handler: XLA_FFI_Handler,
        extensions: RuntimeExtensions,
    ) -> Result<(), XlaError> {
        let client = Platform::Cpu.client(None)?;
        client.register_ffi_type(ROCM_LAUNCHER_TYPE_NAME, ROCM_LAUNCHER_TYPE_ID, FfiTypeInformation::new(None))?;
        client.register_ffi_handler(call.target_name(), "CPU", FfiHandler::from(handler), FfiHandlerTraits::NONE)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        let r#type = call.output_types()[0].clone();
        let executable = StagedFunction::<Session, (Type, Type), Type>::stage(
            move |_, _, (left, right)| Ok(CustomCall::custom_call(&call, [&left, &right])?.remove(0)),
            vec![],
            (Type::Array(r#type.clone()), Type::Array(r#type.clone())),
            CompilationOptions::new(session.mesh([])?),
        )
        .unwrap()
        .lower(&session)?
        .compile(&session)?;

        let left = XlaArray::from_host_buffer(&session, r#type.clone(), None, None, 1f32.to_ne_bytes())?;
        let right = XlaArray::from_host_buffer(&session, r#type, None, None, 2f32.to_ne_bytes())?;
        let output = executable.executable().execute(&session, (Value::Array(left), Value::Array(right)))?;
        let Value::Array(output) = output else { panic!("expected a scalar array") };
        output.block_until_ready()
    }

    /// Runs the checks only during execution and records completion after initializing the scalar output.
    ///
    /// # Safety
    ///
    /// XLA must supply a live frame for a handler registered by [`execute_on_cpu`].
    unsafe fn dispatch_cpu_call(
        raw: *mut XLA_FFI_CallFrame,
        executions: &AtomicUsize,
        check: impl FnOnce(&FfiCallFrame<'_>) -> Result<(), FfiError>,
    ) -> *mut XLA_FFI_Error {
        let callback = |frame: &FfiCallFrame<'_>| {
            if frame.stage() != FfiExecutionStage::Execution {
                return Ok(());
            }

            check(frame)?;
            let FfiOutput::Buffer { buffer } = frame.output(0)?;

            // SAFETY: Both CPU test signatures have one writable 32-bit scalar result in host memory.
            unsafe { buffer.data().cast::<u32>().write_unaligned(0) };
            executions.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };

        // SAFETY: XLA keeps the supplied frame and its buffers live until dispatch returns.
        unsafe { FfiHandler::dispatch(raw, FfiTypeId::UNKNOWN, callback) }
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
            FfiError::from(Error::Submission { source: Box::new(Error::internal("could not restore device")) }),
            FfiError::Internal { message, .. }
                if message == "rocm kernel work may have been submitted: could not restore device",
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
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(adapter.target_name, ROCM_KERNEL_CUSTOM_CALL_TARGET);
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call() {
        /// Matches the matrix multiplication fixture, whose dynamic LDS requirement is absent from the descriptor.
        #[kernel(crate = "ryft_kernels")]
        fn dot(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [32, 32])] output: &mut Array,
        ) {
            output.store(left.load().dot(right.load()));
        }

        let matrix = ArrayType::new_static(DataType::F32, [32, 32]);
        let definition = dot::definition(&matrix, &matrix).unwrap();
        let verified = definition.verify().unwrap();
        let artifact = dot_artifact();
        let expected = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let operation = expected.custom_call(&verified, &artifact).unwrap();

        let (adapter, restored) = RocmKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
        assert_eq!(adapter, expected);
        assert_eq!(restored.launch_dimensions(), artifact.launch_dimensions());
        assert_eq!(adapter.custom_call(&verified, &restored), Ok(operation));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call_identity() {
        let definition = vector_definition();
        let verified = definition.verify().unwrap();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let call = KernelCustomCall::from_output(&verified, b"configuration", &vector_artifact(), &adapter).unwrap();
        assert_eq!(RocmKernelCustomCallAdapter::from_custom_call(&verified, call.operation()).unwrap().0, adapter);

        let incomplete = vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET)
            .with_attribute("ryft.kernel.schema", i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &incomplete),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let other = vector_in_place::definition(&r#type, &r#type, &r#type).unwrap();
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&other.verify().unwrap(), call.operation()),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call_signature() {
        let definition = vector_definition();
        let verified = definition.verify().unwrap();
        let operation = vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET);

        // Both inputs and outputs may spell out the implicit row-major layout.
        let row_major = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let output = operation.output_types()[0].clone();
        let target = operation.target_name();
        let equivalent = with_attributes(&operation, target, output.clone().with_layout(Some(row_major.clone())));

        for call in [equivalent.clone(), equivalent.with_input_layouts([Some(row_major), None])] {
            let (adapter, _) = RocmKernelCustomCallAdapter::from_custom_call(&verified, &call).unwrap();
            assert_eq!(adapter.target_name(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
        }

        let strided = Layout::Strided(StridedLayout::new(vec![8]));
        for call in [
            operation.clone().with_input_layouts([None]),
            operation.clone().with_input_layouts([Some(strided.clone()), None]),
            with_attributes(&operation, target, output.with_layout(Some(strided))),
            with_attributes(&operation, target, ArrayType::new_static(DataType::F32, [128])),
            operation.clone().with_input_output_alias(0, 0).unwrap(),
            operation.clone().with_effect_class(EffectClass::OrderedAssertion),
            operation.clone().with_batching(CustomCallBatching::BroadcastAll),
        ] {
            assert!(matches!(
                RocmKernelCustomCallAdapter::from_custom_call(&verified, &call),
                Err(KernelCallError::Invalid { message })
                    if message == "rocm custom call signature differs from its verified kernel",
            ));
        }
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call_runtime_requirements() {
        let definition = vector_definition();
        let verified = definition.verify().unwrap();
        let external = vector_call("test.external");
        let valid = external.clone().with_runtime_requirements([RuntimeRequirement::builtin("test.external")]).unwrap();
        let (adapter, _) = RocmKernelCustomCallAdapter::from_custom_call(&verified, &valid).unwrap();
        assert_eq!(adapter.target_name(), "test.external");

        let malformed = external.clone().with_attribute("ryft.runtime.requirements", 1i64);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &malformed),
            Err(KernelCallError::Invalid { message })
                if message == "invalid runtime requirement: runtime requirements must be encoded as a string",
        ));

        // Retargeting an external call must not bypass the built-in runtime requirement.
        let builtin = with_attributes(&external, ROCM_KERNEL_CUSTOM_CALL_TARGET, external.output_types()[0].clone());
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &builtin),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call signature differs from its verified kernel",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_from_custom_call_corrupt_payload() {
        let definition = vector_definition();
        let verified = definition.verify().unwrap();
        let operation = vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let mut envelope = RocmEnvelope::from_operation(&operation).unwrap();
        let call = CustomCallOperation::new(operation.target_name(), operation.output_types().to_vec())
            .with_runtime_requirements(operation.runtime_requirements().unwrap())
            .unwrap();

        for malformed in [call.clone(), operation.clone().with_attribute("ryft.rocm.payload", "{}")] {
            assert!(matches!(
                RocmKernelCustomCallAdapter::from_custom_call(&verified, &malformed),
                Err(KernelCallError::Invalid { message })
                    if message == "expected exactly one string attribute `ryft.rocm.payload`",
            ));
        }

        let corrupted = call
            .clone()
            .with_attribute("ryft.rocm.payload", serde_json::to_string(&envelope).unwrap())
            .with_attribute("ryft.rocm.sha256", "corrupted");
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &corrupted),
            Err(KernelCallError::Invalid { message }) if message == "rocm payload digest mismatch",
        ));

        // The reordered bindings are internally consistent and have a valid digest. They still disagree with the
        // verified kernel about which parameter receives the output.
        envelope.argument_bindings.swap(1, 2);
        let payload = serde_json::to_string(&envelope).unwrap();
        let reordered = call
            .with_attribute("ryft.rocm.sha256", hex::encode(Sha256::digest(payload.as_bytes())))
            .with_attribute("ryft.rocm.payload", payload);
        assert!(matches!(
            RocmKernelCustomCallAdapter::from_custom_call(&verified, &reordered),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call signature differs from its verified kernel",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_target_name() {
        let adapter = RocmKernelCustomCallAdapter::new(String::from("test.external"));
        assert_eq!(adapter.target_name(), "test.external");
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_validate_effects() {
        // Verification rejects unresolved work before a portable kernel can reach the adapter.
        assert!(matches!(
            RocmKernelCustomCallAdapter::validate_effects(EffectsSummary::DEFERRED_WORK),
            Err(KernelCallError::Invalid { message }) if message == "kernel has unresolved transformation obligations",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_configuration_key() {
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let key = KernelCustomCallAdapter::<RocmKernelArtifact>::configuration_key(&adapter).unwrap();
        let expected = format!(r#"[{},"ryft.kernel.rocm"]"#, RocmKernelCustomCallAdapter::CONFIGURATION_KEY_VERSION);
        assert_eq!(key, expected.as_bytes());
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call() {
        let operation = vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET);

        assert_eq!(operation.target_name(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(
            operation.runtime_requirements().unwrap(),
            vec![RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET)],
        );
        assert_eq!(operation.output_types(), &[ArrayType::new_static(DataType::F32, [256])]);
        assert!(operation.input_output_aliases().is_empty());
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_invalid_target() {
        let definition = vector_definition();
        let verified = definition.verify().unwrap();
        for target in ["", "ryft\0test"] {
            assert!(matches!(
                RocmKernelCustomCallAdapter::new(target).custom_call(&verified, &vector_artifact()),
                Err(KernelCallError::Invalid { message })
                    if message == "rocm custom call target name must be non-empty and must not contain a NUL byte",
            ));
        }
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_empty_grid() {
        // A trailing zero makes the grid empty even when the preceding extents exceed the native launch range.
        let axes = vec![GridAxis::parallel(32_768usize), GridAxis::parallel(65_536usize), GridAxis::parallel(0usize)];
        let operation = read_only_call(axes, ArrayType::new_static(DataType::F32, [256]), 3).unwrap();
        let envelope = RocmEnvelope::from_operation(&operation).unwrap();
        assert_eq!(envelope.grid, [1, 1, 1]);
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_invalid_grids() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);

        // A single sequential iteration would otherwise match the physical grid.
        assert!(matches!(
            read_only_call(vec![GridAxis::sequential(1usize)], r#type.clone(), 3),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call adapter requires a static parallel grid",
        ));

        let axes = vec![GridAxis::parallel(32_768usize), GridAxis::parallel(65_536usize)];
        assert!(matches!(
            read_only_call(axes, r#type, 3),
            Err(KernelCallError::Invalid { message }) if message == "rocm grid exceeds the signed native launch range",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_invalid_parameters() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        assert!(matches!(
            read_only_call(vec![], r#type.clone(), 2),
            Err(KernelCallError::Invalid { message })
                if message == "rocm artifact argument count differs from the logical signature",
        ));

        for parameter in
            [ArrayType::new_static(DataType::F16, [256]), r#type.clone().with_memory(Memory::Host { pinned: false })]
        {
            assert!(matches!(
                read_only_call(vec![], parameter, 3),
                Err(KernelCallError::Invalid { message })
                    if message == "rocm pointer arguments require static `F32` device arrays",
            ));
        }

        let empty = ArrayType::new_static(DataType::F32, [0]);
        assert!(matches!(
            read_only_call(vec![], empty, 3),
            Err(KernelCallError::Invalid { message }) if message == "rocm pointer arguments require non-empty arrays",
        ));

        let strided = r#type.with_layout(Some(Layout::Strided(StridedLayout::new(vec![8]))));
        assert!(matches!(
            read_only_call(vec![], strided, 3),
            Err(KernelCallError::Invalid { message })
                if message == "rocm kernel requires untiled dense row-major array layouts",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_changed_grid() {
        let definition = vector_definition();
        let artifact = vector_artifact()
            .with_launch_dimensions(RocmKernelLaunchDimensions::new([2, 1, 1], [256, 1, 1], 0).unwrap())
            .unwrap();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);

        assert!(matches!(
            adapter.custom_call(&definition.verify().unwrap(), &artifact),
            Err(KernelCallError::Invalid { message })
                if message == "rocm artifact grid differs from the verified parallel grid",
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_body_effects() {
        let operation = vector_definition().operation().clone();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let artifact = vector_artifact();

        for effect in [
            EffectClass::OrderedAssertion,
            EffectClass::OrderedIo,
            EffectClass::DeviceOrderedIo,
            EffectClass::UnorderedIo,
            EffectClass::OrderedState,
        ] {
            let definition: KernelDefinition = KernelDefinition::trace(operation.clone(), |(references, _)| {
                let call = CustomCallOperation::new("test.external", vec![]).with_effect_class(effect);
                let input = references[0].read()?;
                CustomCall::custom_call(&call, [&input])?;
                references[2].write(&input)?;
                Ok(())
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            assert_eq!(verified.call_effect_classes(), EffectClasses::NONE);
            assert_eq!(adapter.custom_call(&verified, &artifact), Err(KernelCallError::UnsupportedEffect { effect }));
        }
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_boundary_assertions() {
        /// Both programs read the entire left input. Proving that its window starts at zero requires enumeration, so
        /// the window mapping adds an assertion even though the body only reads and writes local references.
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn checked_vector(
            #[input(data_type = F32, rank = 1, block = [256], start = [i * (1 - i)])] left: &Array,
            #[input(data_type = F32, rank = 1, block = [256], index = [i])] right: &Array,
            #[output(data_type = F32, shape = [512], block = [256], index = [i])] output: &mut Array,
        ) {
            output.store(left.load() + right.load());
        }

        let left = ArrayType::new_static(DataType::F32, [256]);
        let right = ArrayType::new_static(DataType::F32, [512]);
        let definition = checked_vector::definition(&left, &right).unwrap();
        let verified = definition.verify().unwrap();
        let dimensions = RocmKernelLaunchDimensions::new([2, 1, 1], [256, 1, 1], 0).unwrap();
        let artifact = vector_artifact().with_launch_dimensions(dimensions).unwrap();

        assert_eq!(KernelEffects::from(definition.body().effects()), KernelEffects::Local);
        assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert!(matches!(
            RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET).custom_call(&verified, &artifact),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_rocm_kernel_custom_call_adapter_custom_call_rejects_aliases() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector_in_place::definition(&r#type, &r#type, &r#type).unwrap();
        let adapter = RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        assert!(matches!(
            adapter.custom_call(&definition.verify().unwrap(), &vector_artifact()),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call adapter does not support read-write aliases",
        ));
    }

    #[test]
    fn test_runtime_provider() {
        // SAFETY: This test only inspects the provider and the extensions that contain it.
        let provider = unsafe { runtime_provider() };
        assert_eq!(provider.identifier(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        assert!(extensions.identifiers().any(|identifier| identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_rocm_envelope_artifact() {
        let envelope = RocmEnvelope::from_operation(&vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET)).unwrap();
        let artifact = envelope.artifact().unwrap();
        let expected = vector_artifact();

        assert_eq!(artifact.content_hash(), expected.content_hash());
        assert_eq!(artifact.launch_dimensions(), expected.launch_dimensions());
        assert_eq!(envelope.parameter_types, vec![("f32".to_owned(), vec![256]); 3]);
        assert_eq!(
            envelope.argument_bindings,
            [RocmKernelBufferBinding::Input(0), RocmKernelBufferBinding::Input(1), RocmKernelBufferBinding::Output(0)],
        );
    }

    #[test]
    fn test_rocm_envelope_artifact_rejects_invalid_bindings() {
        let mut envelope = RocmEnvelope::from_operation(&vector_call(ROCM_KERNEL_CUSTOM_CALL_TARGET)).unwrap();

        // The first input cannot start at index one.
        envelope.argument_bindings[0] = RocmKernelBufferBinding::Input(1);
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message })
                if message == "rocm buffer bindings do not follow canonical declaration order",
        ));

        // The total still matches, but the bindings declare two inputs and only one output.
        envelope.argument_bindings[0] = RocmKernelBufferBinding::Input(0);
        envelope.input_count = 1;
        envelope.output_count = 2;
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message })
                if message == "rocm buffer counts differ from the declared signature",
        ));

        // Restore the counts before varying the element type and shape of the first parameter.
        envelope.input_count = 2;
        envelope.output_count = 1;
        for invalid_type in ["F32", "i32"] {
            envelope.parameter_types[0].0 = invalid_type.into();
            assert!(matches!(
                envelope.artifact(),
                Err(KernelCallError::Invalid { message })
                    if message == "rocm pointer arguments require static `F32` device arrays",
            ));
        }

        envelope.parameter_types[0] = ("f32".into(), vec![0]);
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message }) if message == "rocm pointer arguments require non-empty arrays",
        ));

        // Even a valid signature must use a supported schema.
        envelope.parameter_types[0] = ("f32".into(), vec![256]);
        envelope.version = RocmKernelCustomCallAdapter::ENVELOPE_VERSION + 1;
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message })
                if message == "invalid rocm custom call schema or parameter count",
        ));

        // Reject a mismatched table length before inspecting individual bindings.
        envelope.version = RocmKernelCustomCallAdapter::ENVELOPE_VERSION;
        envelope.argument_bindings.truncate(2);
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message })
                if message == "invalid rocm custom call schema or parameter count",
        ));

        // Consistent counts must still fit the native pointer ABI.
        envelope.argument_bindings.clear();
        envelope.parameter_types.clear();
        envelope.input_count = 0;
        envelope.output_count = 0;
        assert!(matches!(
            envelope.artifact(),
            Err(KernelCallError::Invalid { message })
                if message == "invalid rocm custom call schema or parameter count",
        ));
    }

    #[test]
    fn test_rocm_envelope_buffers() -> Result<(), XlaError> {
        static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

        /// Validates real CPU frames against the vector signature, stopping before any HIP calls.
        unsafe extern "C" fn check_buffers(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            let check = |frame: &FfiCallFrame<'_>| {
                let mut envelope = RocmEnvelope::from_frame(frame)?;
                let FfiInput::Buffer { buffer: left } = frame.input(0)?;

                // For the `F32` scalar only the dimensions differ. For `I32` match the scalar shape first.
                if left.element_type() == FfiBufferType::I32 {
                    envelope.parameter_types[0].1.clear();
                }
                assert!(matches!(
                    envelope.buffers(frame)?.next().unwrap(),
                    Err(FfiError::InvalidArgument { message, .. })
                        if message == "rocm buffer differs from its declared element type or shape",
                ));

                if left.element_type() == FfiBufferType::I32 {
                    return Ok(());
                }

                // Interleave the output between the inputs. Iterating frame inputs followed by outputs would now return
                // the right number of pointers in the wrong order.
                for (_, dimensions) in &mut envelope.parameter_types {
                    dimensions.clear();
                }
                envelope.argument_bindings.swap(1, 2);

                let FfiInput::Buffer { buffer: right } = frame.input(1)?;
                let FfiOutput::Buffer { buffer: output } = frame.output(0)?;

                // SAFETY: Only compare addresses while XLA keeps all three scalar buffers live.
                let [left, right, output] = unsafe { [left.data(), right.data(), output.data()] };
                assert_ne!(left, right);
                assert_ne!(output, left);
                assert_ne!(output, right);

                let buffers = envelope
                    .buffers(frame)?
                    .map(|buffer| {
                        // SAFETY: Each address belongs to the same live frame and is only compared.
                        Ok(unsafe { buffer?.data() })
                    })
                    .collect::<Result<Vec<_>, FfiError>>()?;
                assert_eq!(buffers, [left, output, right]);

                // Change one side of the signature at a time.
                for (inputs, outputs) in [(1, 1), (2, 2)] {
                    envelope.input_count = inputs;
                    envelope.output_count = outputs;
                    assert!(matches!(
                        envelope.buffers(frame),
                        Err(FfiError::InvalidArgument { message, .. })
                            if message == "rocm frame buffer counts differ from the declared signature",
                    ));
                }

                // Even a complete payload must not reach native submission without a session launcher.
                assert!(matches!(
                    launch_rocm_kernel(frame),
                    Err(FfiError::InvalidArgument { message, .. }) if message == "missing session ROCm runtime",
                ));
                Ok(())
            };

            // SAFETY: Only `execute_on_cpu` registers this handler and XLA supplies its live frame.
            unsafe { dispatch_cpu_call(raw, &EXECUTIONS, check) }
        }

        let operation = vector_call("ryft.test.rocm.buffers");
        for data_type in [DataType::F32, DataType::I32] {
            let call = with_attributes(&operation, operation.target_name(), ArrayType::scalar(data_type));
            execute_on_cpu(call, check_buffers, RuntimeExtensions::new())?;
            assert_eq!(EXECUTIONS.swap(0, Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[cfg(feature = "rocm-10")]
    #[test]
    fn test_rocm_kernel_runtime_register() -> Result<(), XlaError> {
        /// Declares the same metadata as the real handler under a different function address.
        unsafe extern "C" fn other_handler(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: PJRT supplies a live metadata frame during registration.
            unsafe { FfiHandler::dispatch(raw, FfiTypeId::UNKNOWN, |_| Ok(())) }
        }

        let client = Platform::Rocm.client(None)?;
        let target = "ryft.test.rocm.registration";
        assert_eq!(RocmKernelRuntime::register(client, target), Ok(()));
        assert_eq!(RocmKernelRuntime::register(client, target), Ok(()));

        let conflict = "ryft.test.rocm.conflict";
        client.register_gpu_custom_call(conflict, FfiHandler::from(other_handler as XLA_FFI_Handler))?;
        assert!(matches!(RocmKernelRuntime::register(client, conflict), Err(PjrtError::InvalidArgument { .. })));
        Ok(())
    }

    #[test]
    fn test_rocm_kernel_runtime_prepare() -> Result<(), XlaError> {
        static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

        /// Observes the invocation's launcher without extending its lifetime.
        static LAUNCHER: OnceLock<Weak<RocmKernelLauncher>> = OnceLock::new();

        /// Forwards preparation without retaining the temporary runtime in the session.
        struct Delegate;

        impl RuntimeProvider for Delegate {
            fn identifier(&self) -> &str {
                "ryft.test.rocm.delegate"
            }

            fn initialize(
                &self,
                _: &'static Client<'static>,
                _: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, XlaError> {
                Ok(Arc::new(Delegate))
            }
        }

        impl RuntimeExtension for Delegate {
            fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
                let launcher = Arc::new(test_launcher());
                LAUNCHER.set(Arc::downgrade(&launcher)).unwrap();

                // A different client must leave the invocation free to accept its own launcher.
                let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(1), ..Default::default() });
                let client = Platform::Cpu.client(Some(options))?;
                assert!(!std::ptr::eq(client, resources.client()));
                assert!(matches!(
                    RocmKernelRuntime { client, launcher: Arc::clone(&launcher) }.prepare(resources),
                    Err(XlaError::Runtime(RuntimeError::InvalidConfiguration { identifier, reason }))
                        if identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET
                            && reason == "runtime was initialized for another PJRT client",
                ));

                RocmKernelRuntime { client: resources.client(), launcher }.prepare(resources)?;
                assert_eq!(LAUNCHER.get().unwrap().strong_count(), 1);
                Ok(())
            }
        }

        /// Verifies that the registered pointer still identifies the launcher after dropping the temporary runtime.
        unsafe extern "C" fn check_launcher(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            let check = |frame: &FfiCallFrame<'_>| {
                // A handler expecting the old runtime struct must never receive the launcher pointer.
                let previous = FfiTypeId::from_name("ryft.kernel.rocm.runtime");
                assert!(matches!(
                    frame.session_runtime_data(previous, "ROCm"),
                    Err(FfiError::InvalidArgument { message, .. }) if message == "missing session ROCm runtime",
                ));

                let (_, data) = frame.session_runtime_data(ROCM_LAUNCHER_TYPE_ID, "ROCm")?;
                let launcher = LAUNCHER.get().unwrap().upgrade().unwrap();
                assert_eq!(data, Arc::as_ptr(&launcher).cast_mut().cast());
                Ok(())
            };

            // SAFETY: Only `execute_on_cpu` registers this handler and XLA supplies its live frame.
            unsafe { dispatch_cpu_call(raw, &EXECUTIONS, check) }
        }

        let extensions = RuntimeExtensions::new().with_provider(Arc::new(Delegate))?;
        let call = CustomCallOperation::new("ryft.test.rocm.prepare", vec![ArrayType::scalar(DataType::F32)])
            .with_runtime_requirements([RuntimeRequirement::new(Delegate.identifier(), 1)?])?;

        execute_on_cpu(call, check_launcher, extensions)?;
        assert_eq!(EXECUTIONS.load(Ordering::Relaxed), 1);
        assert_eq!(LAUNCHER.get().unwrap().strong_count(), 0);
        Ok(())
    }

    #[test]
    fn test_rocm_runtime_provider_initialize() {
        let client = Platform::Cpu.client(None).unwrap();

        // SAFETY: This test only inspects the provider or requests initialization on the CPU.
        let provider = unsafe { runtime_provider() };
        let requirement = RuntimeRequirement::builtin(ROCM_KERNEL_CUSTOM_CALL_TARGET);
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedPlatform { identifier, platform }))
                if identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET && platform == "cpu",
        ));

        let unsupported = RuntimeRequirement::new(requirement.identifier(), requirement.abi_version() + 1).unwrap();
        assert!(matches!(
            provider.initialize(client, &unsupported),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version }))
                if identifier == ROCM_KERNEL_CUSTOM_CALL_TARGET && version == unsupported.abi_version(),
        ));
    }
}
