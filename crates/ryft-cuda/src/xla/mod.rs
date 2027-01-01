//! XLA integration of CUDA artifacts, including custom call construction, payload reconstruction, and execution.
//!
//! [`CudaKernelCustomCallAdapter`] turns a ready [`CudaKernelArtifact`] into an XLA custom call. The versioned
//! payload carries the raw cubin, fatbin, or PTX image separately from its JSON launch metadata and the Application
//! Binary Interface (ABI) of its arguments. Their SHA-256 digest covers both fields. Metadata is limited to 1 MiB and
//! images to 64 MiB. [`CudaKernelCustomCallAdapter::from_custom_call`] reconstructs and validates that payload before
//! native loading. Construction and validation are available on hosts without CUDA. The optional `cutile` feature adds
//! `CuTileCustomCallAdapter`, which uses the same CUDA payload and launch path. It also adds `CuTileBinding` for
//! callers that already have a standalone cuTile image and want to execute it directly on resident XLA arrays.
//!
//! Calls with the [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] target require the CUDA kernel runtime, which loads the system
//! CUDA driver, registers the shared native handler with the PJRT plugin, and launches artifacts on the invocation's
//! stream. The handler validates and caches each call site's artifact at instantiation when the PJRT plugin supports
//! staged GPU custom calls, falling back to stateless per-invocation verification otherwise. The cuTile and Triton
//! compiler bindings supply this runtime automatically for locally compiled kernels. For trusted raw calls and
//! executables restored from bytes, add [`runtime_provider`] or [`runtime_provider_with_cache_limits`] explicitly.
//!
//! ```no_run
//! # use ryft_pjrt::Client;
//! # use ryft_xla::{Error, RuntimeExtensions, Session};
//! # unsafe fn trusted_session(client: &'static Client<'static>) -> Result<Session, Error> {
//! // SAFETY: The caller controls every submitted native image and its buffer ABI and excludes graph capture in the
//! // shared device contexts through session teardown.
//! let provider = unsafe { ryft_cuda::xla::runtime_provider() };
//! let extensions = RuntimeExtensions::new().with_provider(provider)?;
//! Session::builder().client(client).runtime_extensions(extensions).build()
//! # }
//! ```
//!
//! The lower-level [`ClientExtension`], [`DeviceExtension`], [`FfiBufferExtension`], and
//! [`FfiExecutionContextExtension`] traits in [`pjrt`] adapt PJRT clients, devices, and XLA FFI resources to this
//! crate's [`CudaKernelLauncher`] for handlers that launch artifacts themselves.

use std::ffi::c_void;
use std::sync::Arc;
use std::{mem, ptr};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{
    ArrayType, CustomCallAttribute, CustomCallInputOutputAlias, CustomCallOperation, DataType, DeviceMesh, EffectClass,
    Memory, Operation, Permutation, Sharding, ShardingDimension, TypeError, Typed,
};
use ryft_kernels::{KernelEffects, KernelExtension, VerifiedKernel};
use ryft_pjrt::extensions::ffi::{
    FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiExecutionStage, FfiHandler, FfiHandlerTraits,
    FfiInput, FfiOutput, FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_pjrt::extensions::gpu_custom_call::GpuCustomCallTypedHandler;
use ryft_pjrt::{Client, Error as PjrtError};
use ryft_xla::{
    ClientKernelExtension, CustomCallOperationExtension, CustomCallOperationKernelExtension, Error as XlaError,
    ExecutionResources, FfiCallFrameExtension, KernelCallError, KernelCallOperationExtension, KernelCustomCallAdapter,
    RuntimeError, RuntimeExtension, RuntimeProvider, RuntimeRequirement, ToPjrt, custom_call_layout,
    encode_bounded_metadata,
};

use crate::artifacts::CudaInputSnapshots;
use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArgument, CudaKernelArtifact, CudaKernelCacheLimits,
    CudaKernelLaunchDimensions, CudaKernelLauncher, CudaKernelParameterBinding, Error,
};

pub mod pjrt;

mod cublaslt;
mod mxfp8;
mod nvfp4;

#[cfg(feature = "transformer-engine")]
mod transformer_engine;

pub use mxfp8::Mxfp8Quantizer;
pub use nvfp4::{Nvfp4Quantizer, Nvfp4Recipe};
pub use pjrt::{ClientExtension, DeviceExtension, FfiBufferExtension, FfiExecutionContextExtension};

#[cfg(feature = "transformer-engine")]
pub use transformer_engine::{
    TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER, TransformerEngineQuantizer, transformer_engine_runtime_provider,
};

#[cfg(feature = "cutile")]
pub use crate::kernels::cutile::{CuTileBinding, CuTileCustomCallAdapter, CuTileSubmission};

/// Custom call target for the built-in CUDA artifact handler.
pub const CUDA_KERNEL_CUSTOM_CALL_TARGET: &str = "ryft.kernel.cuda";

// Preserve concrete CUDA errors as platform errors.
impl From<Error> for KernelCallError {
    fn from(error: Error) -> Self {
        Self::Platform(Arc::new(error))
    }
}

impl From<Error> for FfiError {
    fn from(error: Error) -> Self {
        match error {
            Error::InvalidArgument { message, .. } => Self::invalid_argument(message),
            Error::Unavailable { message, .. } => Self::unavailable(message),
            Error::Integration { message, .. } => Self::failed_precondition(message),
            error @ (Error::Internal { .. }
            | Error::Driver { .. }
            | Error::Submission { .. }
            | Error::Multiple { .. }) => Self::internal(error.to_string()),
        }
    }
}

impl From<Error> for XlaError {
    fn from(error: Error) -> Self {
        Self::custom(error)
    }
}

/// Adapts a ready [`CudaKernelArtifact`] to an XLA custom call with array pointers, tensor maps and static scalar
/// arguments.
///
/// Every logical array must appear at least once in the physical [`CudaKernelParameterBinding`]s. Read-only arrays are
/// custom call inputs and write-only arrays are outputs. Each read-write array contributes an input and an output that
/// alias the same buffer. Static [`CudaScalarValue`](crate::CudaScalarValue) bindings expand the compiler-owned ABI
/// without adding logical array parameters or a second launch path.
///
/// A kernel can take several tensor maps of one array, or a tensor map and the address of the same array. All of these
/// arguments refer to the single buffer that XLA assigns to the array. The handler encodes each tensor map from the
/// address of that buffer on every execution, because XLA can move buffers between executions. The layout of a tensor
/// map must have the element type and rank of its array and stay inside the array.
///
/// Each custom call launches one artifact from the host on every execution. XLA cannot record the launch in a command
/// buffer, and one custom call cannot contain several kernels. Kernels that depend on each other need one custom call
/// each, which XLA orders by their arrays. Use [`CudaKernelGraph`](crate::CudaKernelGraph) outside of XLA to replay
/// several launches with a single submission.
///
/// Enable [`Self::with_assertions`] exactly when the verified kernel requires [`KernelEffects::OrderedAssertion`],
/// including checks in window mappings. Kernels with [`KernelEffects::Local`] need no token. The adapter rejects
/// unresolved transformation obligations and unsupported effects before constructing the call.
///
/// Custom call construction and payload validation are available on CPU hosts. Select
/// [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] and add [`runtime_provider`] or [`runtime_provider_with_cache_limits`] to the
/// session's runtime extensions to use the built-in native handler. The session initializes its launcher during
/// compilation or reload, supplies execution context user data at submission, and retains fences over whole executions
/// through session cleanup.
///
/// Other target names select a separately registered handler. Its `ryft.cuda.metadata` attribute contains UTF-8 JSON,
/// including the effective input and output permutations, and `ryft.cuda.image` contains the raw cubin, fatbin, or PTX
/// bytes. `ryft.cuda.sha256` is the lowercase hexadecimal SHA-256 digest of the metadata byte length as a little-endian
/// `u64`, the metadata bytes, and the image bytes, in that order. Owners of custom targets must update their handlers
/// and rebuild their executables when this wire contract changes. Construction alone does not authorize native code.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelCustomCallAdapter {
    /// Registered XLA FFI target that decodes this envelope.
    target_name: String,

    /// Physical argument sources, in canonical CUDA ABI order.
    parameters: Vec<CudaKernelParameterBinding>,

    /// Whether the compiled ABI requires complete dense row-major buffer layouts.
    row_major_layouts: bool,

    /// Whether the native kernel implements ordered device assertions with trailing FFI token slots.
    assertions: bool,
}

impl CudaKernelCustomCallAdapter {
    /// Version of the adapter configuration key. It stays at 1 until the first release of this crate.
    const CONFIGURATION_KEY_VERSION: u32 = 1;

    /// Version of the serialized CUDA custom call payload. Compiler adapters include it in their configuration keys.
    pub const ENVELOPE_VERSION: u32 = 1;

    /// Stable identifier of the CUDA payload schema for compiler adapters that delegate to this adapter. The current
    /// contract includes the mandatory `snapshot_inputs` flag and optional `pointer_alignment` and `cluster`. The label
    /// predates these fields and is part of persisted bindings. XLA versioned its executable cache when it added the
    /// flag. Change this identifier for incompatible payload changes.
    pub const PAYLOAD_SCHEMA: &'static str = "binary image and effective input and output layouts";

    /// Creates a mapping of pointer arguments for the registered `target_name`. Each entry in `parameter_order` is a
    /// zero-based index into [`KernelCallOperation::parameters`](ryft_kernels::KernelCallOperation::parameters). List
    /// each logical array at least once in the order the CUDA kernel expects its pointers.
    pub fn new(target_name: impl Into<String>, parameter_order: impl Into<Vec<usize>>) -> Self {
        Self::from_parameters(
            target_name,
            parameter_order.into().into_iter().map(CudaKernelParameterBinding::Array).collect::<Vec<_>>(),
        )
    }

    /// Creates a mapping of array, tensor map and scalar arguments for an explicitly selected registered target.
    /// The adapter validates the full logical signature and physical ABI when it builds the custom call.
    pub fn from_parameters(
        target_name: impl Into<String>,
        parameters: impl Into<Vec<CudaKernelParameterBinding>>,
    ) -> Self {
        Self {
            target_name: target_name.into(),
            parameters: parameters.into(),
            row_major_layouts: false,
            assertions: false,
        }
    }

    /// Reconstructs the [`CudaKernelArtifact`] and physical argument mapping from a [`CustomCallOperation`] without
    /// loading native code.
    ///
    /// Pass the canonical operation returned by [`KernelCustomCallAdapter::custom_call`] or
    /// [`KernelCustomCall::operation`](ryft_xla::KernelCustomCall::operation). Reconstruction uses the input types
    /// declared by the [`VerifiedKernel`]. [`KernelCustomCall::bind`](ryft_xla::KernelCustomCall::bind) can adapt an
    /// aliased output to the placement of its input. If that changes the declared placement, reconstruction rejects the
    /// adapted operation.
    ///
    /// The call must match the verified array signature, effective input and output layouts, aliases, effects, and
    /// batching policy. The built-in [CUDA target](CUDA_KERNEL_CUSTOM_CALL_TARGET) also requires matching runtime
    /// requirements. Other targets can declare their own.
    ///
    /// For a subdivided map with multiple possible sources or destinations, use the annotated
    /// [operation](ryft_xla::KernelCustomCall::operation). Its semantic digest identifies the body that determines
    /// which inputs need snapshots. A raw call can restore snapshots only for a single pair of arrays with an
    /// unambiguous destination.
    ///
    /// When the call carries compiler identity annotations, its semantic digest must identify this exact definition and
    /// its configuration digest must be well-formed. Use
    /// [`CustomCallOperationKernelExtension::validate_kernel_identity`] with the original binding components to compare
    /// the configuration digest. These checks do not authenticate the executable.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] for a corrupt envelope, an inconsistent signature, or invalid compiler annotations.
    pub fn from_custom_call<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        operation: &CustomCallOperation,
    ) -> Result<(Self, CudaKernelArtifact), KernelCallError> {
        let (envelope, artifact) = CudaEnvelope::from_operation(operation)?;
        operation.validate_kernel_identity(kernel, None)?;
        let adapter = Self::from_parameters(operation.target_name(), envelope.parameters.clone())
            .with_row_major_layouts(envelope.row_major_layouts)
            .with_assertions(envelope.assertions);

        // XLA owns functional buffer aliasing. For direct execution, a raw signature identifies the snapshot slots only
        // if exactly two arrays participate and they cannot exchange roles. With more parameters another body can leave
        // an input unused, changing both copies and sectioning.
        let artifact = if envelope.snapshot_inputs {
            let bindings = &envelope.argument_bindings;

            if !operation.has_kernel_attribute()
                && (bindings.len() != 2
                    || bindings.iter().all(|binding| matches!(binding, CudaKernelBufferBinding::ReadWrite { .. })))
            {
                return Err(KernelCallError::Invalid {
                    message: "ambiguous CUDA snapshot bindings require an annotated kernel call".to_owned(),
                });
            }

            artifact.with_input_snapshots(kernel, adapter.parameters())?
        } else {
            artifact
        };

        let (expected_envelope, expected) = adapter.signature(kernel, &artifact, None)?;
        let inputs = kernel.definition().operation().parameter_input_types().cloned().collect::<Vec<_>>();
        if !operation.input_layouts().is_empty() && operation.input_layouts().len() != inputs.len() {
            return Err(KernelCallError::Invalid {
                message: "CUDA input layout count differs from its verified kernel".into(),
            });
        }

        for (index, array) in inputs.iter().enumerate() {
            let declared = array.clone().with_layout(operation.input_layouts().get(index).cloned().flatten());
            let layout = custom_call_layout(&declared)
                .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
            if envelope.input_layouts.get(index) != Some(&layout) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA input layout differs from its verified kernel".into(),
                });
            }
        }

        if operation.output_types().len() != expected.output_types().len() {
            return Err(KernelCallError::Invalid {
                message: "CUDA output layout count differs from its verified kernel".into(),
            });
        }

        for (index, output) in operation.output_types().iter().enumerate() {
            let layout =
                custom_call_layout(output).map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
            if envelope.output_layouts.get(index) != Some(&layout) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA output layout differs from its verified kernel".into(),
                });
            }
        }

        let runtime_requirements = operation
            .runtime_requirements()
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        let expected_runtime_requirements = expected
            .runtime_requirements()
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        let runtime_requirements_match = operation.target_name() != CUDA_KERNEL_CUSTOM_CALL_TARGET
            || runtime_requirements == expected_runtime_requirements;

        let outputs_match = operation
            .output_types()
            .iter()
            .zip(expected.output_types())
            .all(|(actual, expected)| actual.clone().with_layout(None) == expected.clone().with_layout(None));
        if envelope != expected_envelope
            || operation.effect_class() != expected.effect_class()
            || !outputs_match
            || operation.input_output_aliases() != expected.input_output_aliases()
            || operation.batching() != expected.batching()
            || !runtime_requirements_match
            || expected.attributes().iter().any(|attribute| !operation.attributes().contains(attribute))
        {
            return Err(KernelCallError::Invalid {
                message: "CUDA custom call signature differs from its verified kernel".to_owned(),
            });
        }

        operation.infer_output_types(&inputs, &[])?;
        Ok((adapter, artifact))
    }

    /// Requires dense row-major layouts for all logical buffers, including arrays without an explicit layout. This is
    /// part of the compiler ABI and is preserved through executable serialization.
    pub fn with_row_major_layouts(mut self, required: bool) -> Self {
        self.row_major_layouts = required;
        self
    }

    /// Declares whether the native artifact implements ordered assertions. Set `enabled` exactly when the verified body
    /// or its mappings have an [`EffectClass::OrderedAssertion`] effect.
    ///
    /// XLA supplies trailing input and result tokens. The CUDA handler enqueues the kernel on the invocation stream
    /// without passing those tokens as kernel arguments. Module loading can block the host. Triggering a device
    /// assertion or trap (e.g., PTX `trap` or `__assert_fail`) raises a sticky asynchronous CUDA error observed on the
    /// session execution fence that poisons the shared PJRT primary context until process teardown.
    pub fn with_assertions(mut self, enabled: bool) -> Self {
        self.assertions = enabled;
        self
    }

    /// Returns the registered XLA FFI target name selected by this adapter.
    #[inline]
    pub fn target_name(&self) -> &str {
        &self.target_name
    }

    /// Returns the physical argument sources in CUDA ABI order.
    #[inline]
    pub fn parameters(&self) -> &[CudaKernelParameterBinding] {
        &self.parameters
    }

    /// Returns whether complete dense row-major buffer layouts are required.
    #[inline]
    pub const fn row_major_layouts(&self) -> bool {
        self.row_major_layouts
    }

    /// Returns whether ordered device assertions with trailing FFI token slots are enabled.
    #[inline]
    pub const fn assertions(&self) -> bool {
        self.assertions
    }

    /// Resolves each logical array, in declaration order, to its custom call input and output buffer slots.
    /// Read-write parameters record both slots so the handler can verify in-place aliasing at execution time.
    fn argument_bindings<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<Vec<CudaKernelBufferBinding>, KernelCallError> {
        let logical = kernel.definition().operation();
        validate_parameter_mapping(&self.parameters, logical.parameters().len())?;
        Ok(logical
            .parameter_slots()
            .map(|(input, output)| match output {
                Some(output) => match input {
                    Some(input) => CudaKernelBufferBinding::ReadWrite { input, output },
                    None => CudaKernelBufferBinding::Output(output),
                },
                None => CudaKernelBufferBinding::Input(input.unwrap()),
            })
            .collect())
    }

    /// Builds the declared call boundary and its wire metadata without copying or hashing the image.
    fn signature<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CudaKernelArtifact,
        output_sharding: Option<&Sharding>,
    ) -> Result<(CudaEnvelope, CustomCallOperation), KernelCallError> {
        if self.target_name.is_empty() || self.target_name.contains('\0') {
            return Err(KernelCallError::Invalid {
                message: "CUDA custom call target name must be non-empty and must not contain a NUL byte".to_owned(),
            });
        }
        let assertions = match KernelEffects::from(kernel.effects()) {
            KernelEffects::Local => false,
            KernelEffects::OrderedAssertion => true,
            KernelEffects::DeferredWork => {
                return Err(KernelCallError::Invalid {
                    message: "kernel has unresolved transformation obligations".into(),
                });
            }
            KernelEffects::Unsupported(EffectClass::OrderedState) => {
                return Err(KernelCallError::Invalid {
                    message: "CUDA custom call adapter does not support explicit ordered state".to_owned(),
                });
            }
            KernelEffects::Unsupported(effect) => {
                return Err(KernelCallError::Invalid {
                    message: format!("CUDA custom call adapter does not support `{effect}` effects"),
                });
            }
        };

        if self.assertions != assertions {
            return Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion });
        }

        let logical = kernel.definition().operation();
        let argument_bindings = self.argument_bindings(kernel)?;
        let types = self.parameters.iter().map(CudaKernelParameterBinding::r#type);
        if types.ne(output.abi().parameters().iter().copied()) {
            return Err(KernelCallError::Invalid {
                message: "CUDA artifact ABI does not match the declared parameter mapping".to_owned(),
            });
        }

        let outputs = logical.parameter_output_types().cloned().collect::<Vec<_>>();
        if self.row_major_layouts {
            logical.validate_dense_row_major_buffers("CUDA kernel")?;
        }

        let input_layouts = logical
            .parameter_input_types()
            .map(custom_call_layout)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        let output_layouts = outputs
            .iter()
            .map(custom_call_layout)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;

        let parameter_types = logical
            .parameters()
            .iter()
            .map(|parameter| {
                let array = parameter.r#type();
                if array.memory() != Memory::Device || matches!(array.data_type(), DataType::Zero | DataType::Token) {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA pointer arguments require stored device arrays".into(),
                    });
                }

                let data_type = array.data_type().to_pjrt();
                let buffer_type = FfiBufferType::from_proto(data_type.proto());
                if buffer_type == FfiBufferType::Invalid {
                    return Err(KernelCallError::Invalid {
                        message: format!("CUDA FFI cannot represent element type `{}`", array.data_type()),
                    });
                }

                validate_stored_buffer_type(buffer_type)?;
                let shape = array.static_shape().ok_or_else(|| KernelCallError::Invalid {
                    message: "CUDA pointer arguments require static logical array shapes".into(),
                })?;
                if shape.dimensions().contains(&0) {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA pointer arguments require non-empty arrays".into(),
                    });
                }
                Ok((buffer_type.to_string(), shape.dimensions().to_vec()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        validate_tensor_maps(&self.parameters, &parameter_types)?;

        let launch = output.launch_dimensions();
        let input_count = input_layouts.len() + usize::from(self.assertions);
        let output_count = outputs.len() + usize::from(self.assertions);
        let envelope = CudaEnvelope {
            version: Self::ENVELOPE_VERSION,
            format: output.format().to_string(),
            symbol: output.symbol().to_owned(),
            architecture: output.target_architecture().to_owned(),
            abi_schema: output.abi().schema().to_owned(),
            abi_version: output.abi().version(),
            snapshot_inputs: output.input_snapshots().is_some(),
            grid: launch.grid(),
            block: launch.block(),
            shared_memory_bytes: launch.dynamic_shared_memory_bytes(),
            pointer_alignment: (output.pointer_alignment() > 1).then_some(output.pointer_alignment()),
            cluster: output.cluster(),
            parameters: self.parameters.clone(),
            row_major_layouts: self.row_major_layouts,
            assertions: self.assertions,
            argument_bindings,
            parameter_types,
            input_layouts,
            output_layouts,
            input_count,
            output_count,
        };

        let outputs = replicated_outputs(outputs, output_sharding)?;
        let mut operation = CustomCallOperation::new(self.target_name.clone(), outputs)
            .with_input_layouts(logical.parameter_input_types().map(|array| array.layout().cloned()))
            .with_input_output_aliases(
                logical.aliases().into_iter().map(|(output, input)| CustomCallInputOutputAlias::new(input, output)),
            )?;
        if self.assertions {
            operation = operation.with_effect_class(EffectClass::OrderedAssertion);
        }

        if self.target_name == CUDA_KERNEL_CUSTOM_CALL_TARGET {
            operation = operation
                .with_runtime_requirements([RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)])
                .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        }

        Ok((envelope, operation))
    }

    /// Attaches the image to a call whose outputs share the given mesh and manual variation. The kernel definition
    /// describes local buffers, so the placement affects only the call and leaves the wire metadata unchanged.
    fn custom_call_with_sharding<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CudaKernelArtifact,
        output_sharding: Option<&Sharding>,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let (envelope, operation) = self.signature(kernel, output, output_sharding)?;

        // The generic adapter can receive a compiled image separately from its definition. Reject a mismatched plan
        // before XLA attaches the supplied definition's semantic digest.
        if let Some(snapshots) = output.input_snapshots()
            && CudaInputSnapshots::new(kernel, &self.parameters)?.as_ref() != Some(snapshots)
        {
            return Err(KernelCallError::Invalid {
                message: "the CUDA snapshot bindings differ from the verified kernel".to_owned(),
            });
        }

        envelope.attach(operation, output.bytes())
    }
}

impl<Extension: KernelExtension> KernelCustomCallAdapter<CudaKernelArtifact, Extension>
    for CudaKernelCustomCallAdapter
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(serde_json::to_vec(&(
            Self::CONFIGURATION_KEY_VERSION,
            Self::PAYLOAD_SCHEMA,
            &self.target_name,
            &self.parameters,
            self.row_major_layouts,
            self.assertions,
        ))?)
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CudaKernelArtifact,
    ) -> Result<CustomCallOperation, KernelCallError> {
        self.custom_call_with_sharding(kernel, output, None)
    }
}

/// Returns the CUDA kernel [`RuntimeProvider`] with default module cache limits. Custom calls targeting
/// [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] require this runtime (i.e., `ryft.kernel.cuda`). Creating the provider loads
/// neither a driver nor a PJRT plugin.
///
/// Ordinary `#[kernel]` calls compiled with cuTile or Triton receive a private launcher automatically. For trusted
/// native calls or executables restored from bytes, add the provider to the session's runtime extensions with
/// [`RuntimeExtensions::with_provider`](ryft_xla::RuntimeExtensions::with_provider), starting from
/// [`RuntimeExtensions::new`](ryft_xla::RuntimeExtensions::new) to keep the built-in providers, and pass those to
/// [`SessionBuilder::runtime_extensions`](ryft_xla::SessionBuilder::runtime_extensions). A session initializes the
/// runtime only when a program requires it, at which point the provider rejects a client whose platform is not CUDA,
/// loads the system CUDA driver with [`CudaKernelCacheLimits::default`], and registers the shared native handler with
/// the PJRT plugin. Destructor cleanup failures can be drained with [`Error::take_cleanup_errors`].
///
/// # Safety
///
/// The caller must control every program submitted by every session and session clone using this provider, including
/// restored executables and handwritten custom calls. Sharing this provider or an initialized extension returned by
/// [`RuntimeProvider::initialize`] grants its recipient the same capability and safety obligations. Each native image
/// must implement its declared ABI and satisfy the allocation bounds, alignment, access, aliasing, and ordering
/// requirements of [`CudaKernelLauncher::launch`]. Keep externally owned buffers and other native resources that the
/// kernel references live through device completion. Coordinate all users of shared device contexts to exclude graph
/// capture during launch and module cleanup, including final session teardown. Each context must outlive its cached
/// modules and no graph may retain them. Other launchers may submit work using independent modules during cleanup,
/// though context synchronization can wait for that work.
///
/// This function exposes an [`Arc<dyn RuntimeProvider>`] capability that authorizes XLA sessions to load and execute
/// native CUDA artifacts through [`CudaKernelLauncher`] for extensibility with custom and compiler generated GPU
/// kernels. It is unsafe because neither XLA nor the CUDA driver can verify that arbitrary cubin, fatbin, or PTX code
/// matches its declared parameter ABI, respects buffer bounds and aliasing rules, or preserves asynchronous resource
/// lifetimes.
#[inline]
pub unsafe fn runtime_provider() -> Arc<dyn RuntimeProvider> {
    // SAFETY: Forward to `runtime_provider_with_cache_limits`, which carries the identical caller safety obligations.
    unsafe { runtime_provider_with_cache_limits(CudaKernelCacheLimits::default()) }
}

/// Returns the [`RuntimeProvider`] of the CUDA kernel runtime (i.e., `ryft.kernel.cuda`) configured with explicit
/// per-context and device module cache `limits`. Creating it loads neither a driver nor a PJRT plugin.
///
/// Refer to [`runtime_provider`] for session registration and initialization behavior.
///
/// # Parameters
///
///   - `limits`: Per-context and device module cache bounds passed to
///     [`ClientExtension::cuda_kernel_launcher_with_cache_limits`] when a session initializes this runtime.
///
/// # Safety
///
/// The caller must control every program submitted by every session and session clone using this provider, including
/// restored executables and handwritten custom calls. Sharing this provider or an initialized extension returned by
/// [`RuntimeProvider::initialize`] grants its recipient the same capability and safety obligations. Each native image
/// must implement its declared ABI and satisfy the allocation bounds, alignment, access, aliasing, and ordering
/// requirements of [`CudaKernelLauncher::launch`]. Keep externally owned buffers and other native resources that the
/// kernel references live through device completion. Coordinate all users of shared device contexts to exclude graph
/// capture during launch and module cleanup, including final session teardown. Each context must outlive its cached
/// modules and no graph may retain them. Other launchers may submit work using independent modules during cleanup,
/// though context synchronization can wait for that work.
///
/// This function exposes an [`Arc<dyn RuntimeProvider>`] capability that authorizes XLA sessions to load and execute
/// native CUDA artifacts with module cache bounds selected by the caller through [`CudaKernelLauncher`]. It is unsafe
/// because neither XLA nor the CUDA driver can verify that arbitrary cubin, fatbin, or PTX code matches its declared
/// parameter ABI, respects buffer bounds and aliasing rules, or preserves asynchronous resource lifetimes.
pub unsafe fn runtime_provider_with_cache_limits(limits: CudaKernelCacheLimits) -> Arc<dyn RuntimeProvider> {
    Arc::new(CudaRuntimeProvider { limits })
}

/// Name of the native type through which the built-in CUDA artifact handler borrows its [`CudaKernelLauncher`].
const CUDA_RUNTIME_TYPE_NAME: &str = "ryft.kernel.cuda.runtime";

/// Explicit native type ID registered under [`CUDA_RUNTIME_TYPE_NAME`] and used to look up the session runtime.
const CUDA_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUDA_RUNTIME_TYPE_NAME);

/// Registered XLA FFI type for the boxed state owned by an executable call site.
const CUDA_CALL_SITE_TYPE_NAME: &str = "ryft.kernel.cuda.call_site";

/// Explicit native type ID used to borrow the state that the instantiation callback transfers to XLA.
const CUDA_CALL_SITE_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUDA_CALL_SITE_TYPE_NAME);

/// The native state also retains a validation failure so a call in an untaken branch has no effect.
type CudaCallSiteState = Result<CudaCallSite, FfiError>;

/// Custom call buffer slot or aliased slot pair supplying one logical CUDA array parameter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum CudaKernelBufferBinding {
    /// Read-only custom call input at the specified index.
    Input(usize),

    /// Write-only custom call output at the specified index.
    Output(usize),

    /// Read-write custom call parameter aliased in place between `input` and `output`.
    ReadWrite {
        /// Custom call input index supplying the initial array contents.
        input: usize,

        /// Custom call output index receiving the updated array contents in place.
        output: usize,
    },
}

/// Versioned XLA persistence envelope whose canonical CUDA objects are reconstructed through their own validators.
/// Fields serialize the existing artifact and launch metadata without introducing a second runtime representation.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CudaEnvelope {
    /// Envelope decoder version.
    version: u32,

    /// Canonical image format.
    format: String,

    /// Canonical entry symbol.
    symbol: String,

    /// Canonical target architecture.
    architecture: String,

    /// Canonical ABI schema, independent of the producing compiler.
    abi_schema: String,

    /// Canonical ABI version.
    abi_version: u32,

    /// Restore overlap handling when the caller extracts an artifact for direct execution.
    snapshot_inputs: bool,

    /// Grid launch dimensions.
    grid: [u32; 3],

    /// Block launch dimensions.
    block: [u32; 3],

    /// Dynamic shared memory byte count.
    shared_memory_bytes: u32,

    /// Required device pointer alignment in bytes. Preserve the original wire format for unconstrained addresses.
    #[serde(skip_serializing_if = "Option::is_none")]
    pointer_alignment: Option<u64>,

    /// Declared blocks per cluster. Preserve the original wire format for artifacts without a declaration.
    #[serde(skip_serializing_if = "Option::is_none")]
    cluster: Option<[u32; 3]>,

    /// Physical argument sources, with array indices in logical declaration order.
    parameters: Vec<CudaKernelParameterBinding>,

    /// Whether native indexing requires complete dense row-major layouts.
    row_major_layouts: bool,

    /// Whether the native kernel implements ordered device assertions with trailing FFI token slots.
    assertions: bool,

    /// Logical arrays resolved to canonical custom call buffer slots.
    argument_bindings: Vec<CudaKernelBufferBinding>,

    /// Exact logical element types and static shapes used to validate native FFI buffers.
    parameter_types: Vec<(String, Vec<usize>)>,

    /// Effective minor-to-major layout of every input array in custom call order.
    input_layouts: Vec<Vec<usize>>,

    /// Effective minor-to-major layout of every output array in custom call order.
    output_layouts: Vec<Vec<usize>>,

    /// Exact FFI operand count, including entering read-write arrays and an optional trailing assertion token.
    input_count: usize,

    /// Exact FFI result count, including updated read-write arrays and an optional trailing assertion token.
    output_count: usize,
}

impl CudaEnvelope {
    /// Maximum byte length of the serialized signature metadata, independent of the image.
    const MAXIMUM_METADATA_BYTES: usize = 1024 * 1024;

    /// Maximum byte length of the raw cubin, fatbin, or PTX image attribute.
    const MAXIMUM_IMAGE_BYTES: usize = 64 * 1024 * 1024;

    /// Reads the same envelope as the native handler, checking exact attribute kinds before lowering.
    fn from_operation(operation: &CustomCallOperation) -> Result<(Self, CudaKernelArtifact), KernelCallError> {
        let mut attributes = CudaWireAttributes::default();
        for (name, attribute) in operation.attributes() {
            let bytes = match (name.as_str(), attribute) {
                ("ryft.cuda.image", CustomCallAttribute::Bytes(bytes)) => Some(bytes.as_slice()),
                (_, CustomCallAttribute::String(string)) if name != "ryft.cuda.image" => Some(string.as_bytes()),
                _ => None,
            };
            attributes.insert(name, bytes)?;
        }

        let site = attributes.decode()?;
        Ok((site.envelope, site.artifact))
    }

    /// Checks integrity before constructing a canonical artifact and parsing its buffer signature.
    fn decode(metadata: &[u8], image: &[u8], digest: &[u8]) -> Result<CudaCallSite, KernelCallError> {
        Self::validate_size(metadata, image)?;
        if Self::digest(metadata, image).as_bytes() != digest {
            return Err(KernelCallError::Invalid { message: "CUDA payload digest mismatch".to_owned() });
        }

        let envelope: Self = serde_json::from_slice(metadata)?;
        let artifact = envelope.artifact(image)?;
        let buffer_types = envelope
            .parameter_types
            .iter()
            .map(|(name, dimensions)| {
                let element_type = FfiBufferType::from_str(name)
                    .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;

                if element_type.to_string() != *name {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA buffer element type is not canonical".to_owned(),
                    });
                }

                if matches!(element_type, FfiBufferType::Invalid | FfiBufferType::Token) || dimensions.contains(&0) {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA parameters require stored FFI buffers with non-zero extents".to_owned(),
                    });
                }

                validate_stored_buffer_type(element_type)?;
                Ok(element_type)
            })
            .collect::<Result<_, _>>()?;

        Ok(CudaCallSite { envelope, artifact, buffer_types })
    }

    /// Writes a raw image attribute beside its bounded JSON metadata.
    fn attach(&self, operation: CustomCallOperation, image: &[u8]) -> Result<CustomCallOperation, KernelCallError> {
        if image.len() > Self::MAXIMUM_IMAGE_BYTES {
            return Err(KernelCallError::Invalid { message: "CUDA custom call image exceeds 64 MiB".to_owned() });
        }
        let metadata = encode_bounded_metadata(self, Self::MAXIMUM_METADATA_BYTES)?.ok_or_else(|| {
            KernelCallError::Invalid { message: "CUDA custom call metadata exceeds 1 MiB".to_owned() }
        })?;
        let digest = Self::digest(metadata.as_bytes(), image);
        Ok(operation
            .with_attribute("ryft.cuda.image", image.to_vec())
            .with_attribute("ryft.cuda.metadata", metadata)
            .with_attribute("ryft.cuda.sha256", digest))
    }

    /// Reconstructs the canonical driver artifact after validating the versioned metadata and buffer slots.
    fn artifact(&self, image: &[u8]) -> Result<CudaKernelArtifact, KernelCallError> {
        if self.version != CudaKernelCustomCallAdapter::ENVELOPE_VERSION {
            return Err(KernelCallError::Invalid {
                message: format!("unsupported CUDA custom call schema `{}`", self.version),
            });
        }
        if self.argument_bindings.len() != self.parameter_types.len() {
            return Err(KernelCallError::Invalid {
                message: "CUDA buffer binding count differs from its physical ABI".to_owned(),
            });
        }

        let assertion = usize::from(self.assertions);
        if self.input_count < assertion || self.output_count < assertion {
            return Err(KernelCallError::Invalid {
                message: "CUDA assertion ABI requires trailing input and result tokens".to_owned(),
            });
        }

        let inputs = self.input_count - assertion;
        let outputs = self.output_count - assertion;
        if self.input_layouts.len() != inputs
            || self.output_layouts.len() != outputs
            || inputs > self.parameter_types.len()
            || outputs > self.parameter_types.len()
        {
            return Err(KernelCallError::Invalid {
                message: "CUDA layouts or buffer counts differ from the logical signature".to_owned(),
            });
        }

        for layout in &self.input_layouts {
            Permutation::from(layout.as_slice()).normalize(layout.len())?;
            if self.row_major_layouts && !layout.iter().copied().eq((0..layout.len()).rev()) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` input layouts".to_owned(),
                });
            }
        }

        for layout in &self.output_layouts {
            Permutation::from(layout.as_slice()).normalize(layout.len())?;
            if self.row_major_layouts && !layout.iter().copied().eq((0..layout.len()).rev()) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` output layouts"
                        .to_owned(),
                });
            }
        }

        let mut input_slots = vec![false; inputs];
        let mut output_slots = vec![false; outputs];
        let mut next_input = 0usize;
        let mut next_output = 0usize;
        let mut inputs_out_of_order = false;
        let mut outputs_out_of_order = false;

        let mut mark_input = |input: usize, shape: &[usize]| -> Result<(), KernelCallError> {
            let slot = input_slots.get_mut(input).ok_or_else(|| KernelCallError::Invalid {
                message: "CUDA payload references a missing custom call buffer".to_owned(),
            })?;
            if self.input_layouts[input].len() != shape.len() {
                return Err(KernelCallError::Invalid {
                    message: "CUDA input layout rank differs from its shape".to_owned(),
                });
            }
            if mem::replace(slot, true) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA payload repeats a custom call buffer".to_owned(),
                });
            }
            if input != next_input {
                inputs_out_of_order = true;
            }
            next_input += 1;
            Ok(())
        };

        let mut mark_output = |output: usize, shape: &[usize]| -> Result<(), KernelCallError> {
            let slot = output_slots.get_mut(output).ok_or_else(|| KernelCallError::Invalid {
                message: "CUDA payload references a missing custom call buffer".to_owned(),
            })?;
            if self.output_layouts[output].len() != shape.len() {
                return Err(KernelCallError::Invalid {
                    message: "CUDA output layout rank differs from its shape".to_owned(),
                });
            }
            if mem::replace(slot, true) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA payload repeats a custom call buffer".to_owned(),
                });
            }
            if output != next_output {
                outputs_out_of_order = true;
            }
            next_output += 1;
            Ok(())
        };

        for (binding, (_, shape)) in self.argument_bindings.iter().zip(&self.parameter_types) {
            match *binding {
                CudaKernelBufferBinding::Input(input) => mark_input(input, shape)?,
                CudaKernelBufferBinding::Output(output) => mark_output(output, shape)?,
                CudaKernelBufferBinding::ReadWrite { input, output } => {
                    mark_input(input, shape)?;
                    mark_output(output, shape)?;
                    if self.input_layouts[input] != self.output_layouts[output] {
                        return Err(KernelCallError::Invalid {
                            message: "CUDA read-write buffer binding has mismatched input and output layouts"
                                .to_owned(),
                        });
                    }
                }
            }
        }

        if input_slots.contains(&false) || output_slots.contains(&false) {
            return Err(KernelCallError::Invalid {
                message: "CUDA buffer bindings do not cover the declared signature".to_owned(),
            });
        }
        if inputs_out_of_order || outputs_out_of_order {
            return Err(KernelCallError::Invalid {
                message: "CUDA buffer bindings must follow canonical parameter slot order".to_owned(),
            });
        }

        validate_parameter_mapping(&self.parameters, self.parameter_types.len())?;
        validate_tensor_maps(&self.parameters, &self.parameter_types)?;

        let format = match self.format.as_str() {
            "cubin" => CudaArtifactFormat::Cubin,
            "ptx" => CudaArtifactFormat::Ptx,
            "fatbin" => CudaArtifactFormat::Fatbin,
            other => {
                return Err(KernelCallError::Invalid { message: format!("unsupported CUDA image format `{other}`") });
            }
        };

        let abi = CudaKernelAbi::new(
            self.abi_schema.clone(),
            self.abi_version,
            self.parameters.iter().map(CudaKernelParameterBinding::r#type).collect::<Vec<_>>(),
        )?;
        let launch = CudaKernelLaunchDimensions::new(self.grid, self.block, self.shared_memory_bytes)?;
        let artifact = CudaKernelArtifact::new(
            format,
            image.to_vec(),
            self.symbol.clone(),
            self.architecture.clone(),
            launch,
            abi,
        )?;

        let artifact = match self.pointer_alignment {
            Some(alignment) => artifact.with_pointer_alignment(alignment)?,
            None => artifact,
        };

        match self.cluster {
            Some(cluster) => Ok(artifact.with_cluster(cluster)?),
            None => Ok(artifact),
        }
    }

    /// Checks buffer counts and trailing assertion tokens before [`CudaCallSite::arguments`] reads any array buffers.
    fn validate_frame(&self, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.input_count() != self.input_count || frame.output_count() != self.output_count {
            return Err(FfiError::invalid_argument("CUDA frame buffer counts differ from the declared signature"));
        }

        if self.assertions {
            let FfiInput::Buffer { buffer: input } = frame.input(self.input_count - 1)?;
            let FfiOutput::Buffer { buffer: output } = frame.output(self.output_count - 1)?;
            if input.element_type() != FfiBufferType::Token
                || output.element_type() != FfiBufferType::Token
                || input.rank() != 0
                || output.rank() != 0
            {
                return Err(FfiError::invalid_argument("CUDA assertion ABI requires trailing input and result tokens"));
            }
        }

        Ok(())
    }

    /// Rejects oversize fields before hashing or copying image data.
    fn validate_size(metadata: &[u8], image: &[u8]) -> Result<(), KernelCallError> {
        if metadata.len() > Self::MAXIMUM_METADATA_BYTES {
            return Err(KernelCallError::Invalid { message: "CUDA custom call metadata exceeds 1 MiB".to_owned() });
        }
        if image.len() > Self::MAXIMUM_IMAGE_BYTES {
            return Err(KernelCallError::Invalid { message: "CUDA custom call image exceeds 64 MiB".to_owned() });
        }
        Ok(())
    }

    /// Binds the complete wire form to a single digest, using the metadata length to separate the two byte strings.
    fn digest(metadata: &[u8], image: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update((metadata.len() as u64).to_le_bytes());
        hasher.update(metadata);
        hasher.update(image);
        hex::encode(hasher.finalize())
    }
}

/// Borrowed wire fields from a custom call operation or a native FFI frame.
#[derive(Default)]
struct CudaWireAttributes<'o> {
    /// UTF-8 JSON containing only the launch and signature metadata.
    metadata: Option<&'o [u8]>,

    /// Raw cubin, fatbin, or PTX bytes, independent of UTF-8 validity.
    image: Option<&'o [u8]>,

    /// ASCII SHA-256 digest of the metadata and the image.
    digest: Option<&'o [u8]>,
}

impl<'o> CudaWireAttributes<'o> {
    /// Selects the three reserved wire fields while rejecting unrecognized `ryft.cuda.*`, mistyped, or duplicate
    /// attributes.
    fn insert(&mut self, name: &str, bytes: Option<&'o [u8]>) -> Result<(), KernelCallError> {
        let slot = match name {
            "ryft.cuda.metadata" => &mut self.metadata,
            "ryft.cuda.image" => &mut self.image,
            "ryft.cuda.sha256" => &mut self.digest,
            _ if name.starts_with("ryft.cuda.") => {
                return Err(KernelCallError::Invalid { message: format!("unknown CUDA attribute `{name}`") });
            }
            _ => return Ok(()),
        };

        let bytes =
            bytes.ok_or_else(|| KernelCallError::Invalid { message: format!("invalid CUDA attribute `{name}`") })?;
        if slot.replace(bytes).is_some() {
            return Err(KernelCallError::Invalid { message: format!("duplicate CUDA attribute `{name}`") });
        }
        Ok(())
    }

    /// Requires all wire fields and verifies their contents together.
    fn decode(self) -> Result<CudaCallSite, KernelCallError> {
        let missing = match (self.metadata, self.image, self.digest) {
            (Some(metadata), Some(image), Some(digest)) => return CudaEnvelope::decode(metadata, image, digest),
            (None, _, _) => "ryft.cuda.metadata",
            (_, None, _) => "ryft.cuda.image",
            (_, _, None) => "ryft.cuda.sha256",
        };
        Err(KernelCallError::Invalid { message: format!("missing CUDA attribute `{missing}`") })
    }
}

/// Immutable validated state that XLA owns for a single executable call site.
struct CudaCallSite {
    /// Checked bounds, shapes, bindings, and launch arguments.
    envelope: CudaEnvelope,

    /// Validated executable image whose native resource identity was computed at instantiation.
    artifact: CudaKernelArtifact,

    /// Parsed FFI element types in logical parameter order.
    buffer_types: Vec<FfiBufferType>,
}

impl CudaCallSite {
    /// Reads all image bytes before trusting the digest so independent sites never reuse inconsistent attributes.
    fn from_frame(frame: &FfiCallFrame<'_>) -> Result<Self, FfiError> {
        let mut attributes = CudaWireAttributes::default();
        for index in 0..frame.attribute_count() {
            let name = frame.attribute_name(index)?;
            let bytes = match name {
                "ryft.cuda.metadata" | "ryft.cuda.image" | "ryft.cuda.sha256" => frame.attribute(index)?.bytes(),
                _ => None,
            };
            attributes.insert(name, bytes).map_err(|error| FfiError::invalid_argument(error.to_string()))?;
        }
        attributes.decode().map_err(|error| FfiError::invalid_argument(error.to_string()))
    }

    /// Idempotently registers the runtime user data type and custom call handler on `client`'s PJRT plugin, preferring
    /// staged GPU custom calls so each call site validates and caches its artifact at instantiation and falling back to
    /// stateless FFI execution callbacks when the plugin does not support staged GPU custom calls.
    fn register(client: &'static Client<'static>) -> Result<(), PjrtError> {
        client.register_ffi_type(CUDA_RUNTIME_TYPE_NAME, CUDA_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
        client.register_ffi_type(
            cublaslt::CUBLASLT_RUNTIME_TYPE_NAME,
            cublaslt::CUBLASLT_RUNTIME_TYPE_ID,
            FfiTypeInformation::new(None),
        )?;
        client.register_ffi_handler(
            cublaslt::SCALED_MATMUL_CUSTOM_CALL_TARGET,
            "CUDA",
            FfiHandler::from(cublaslt::scaled_matmul_handler as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?;

        if Self::register_staged(client, CUDA_KERNEL_CUSTOM_CALL_TARGET, cuda_kernel_handler::<true>)? {
            return Ok(());
        }

        client.register_ffi_handler(
            CUDA_KERNEL_CUSTOM_CALL_TARGET,
            "CUDA",
            FfiHandler::from(cuda_kernel_handler::<false> as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )
    }

    /// Registers an execution handler with CUDA call site instantiation. Returns `false` only when the plugin lacks
    /// staged registration, allowing the caller to choose a stateless handler.
    fn register_staged(client: &Client<'_>, target: &str, execute: XLA_FFI_Handler) -> Result<bool, PjrtError> {
        let registration = client.gpu_custom_call_extension().and_then(|_| {
            client.register_ffi_type(
                CUDA_CALL_SITE_TYPE_NAME,
                CUDA_CALL_SITE_TYPE_ID,
                FfiTypeInformation::new(Some(drop_cuda_call_site)),
            )?;
            let instantiate = FfiHandler::from(cuda_kernel_handler::<true> as XLA_FFI_Handler);
            let handler = GpuCustomCallTypedHandler::new(
                Some(instantiate),
                None,
                None,
                FfiHandler::from(execute),
                None,
                FfiHandlerTraits::NONE,
            );
            client.register_gpu_custom_call(target, handler)
        });

        match registration {
            Ok(()) => Ok(true),
            Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Borrows the validated executable state. Older serialized thunks can contain an empty state, in which case XLA
    /// skips instantiation on reload and the caller must decode their attributes before launch.
    fn instantiated<'o>(context: &FfiExecutionContext<'o>) -> Result<Option<&'o Self>, FfiError> {
        match context.state(FfiExecutionStage::Instantiation, CUDA_CALL_SITE_TYPE_ID) {
            Ok(state) => {
                // SAFETY: Only this backend installs a boxed `CudaCallSiteState` for this stage and type. XLA keeps it
                // alive for the invocation and all executions of the site share the immutable allocation.
                let state = unsafe { state.cast::<CudaCallSiteState>().as_ref() }
                    .ok_or_else(|| FfiError::internal("CUDA call site state is null"))?;
                match state {
                    Ok(site) => Ok(Some(site)),
                    Err(error) => Err(error.clone()),
                }
            }
            Err(FfiError::NotFound { .. } | FfiError::Unimplemented { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Validates the invocation and packs the physical arguments in CUDA ABI order. Tensor maps are encoded with
    /// `launcher` in the current context.
    ///
    /// # Safety
    ///
    /// The frame must satisfy [`FfiBufferExtension::cuda_kernel_argument`] for each buffer passed to the launcher.
    unsafe fn arguments<'o>(
        &self,
        frame: &FfiCallFrame<'o>,
        launcher: &CudaKernelLauncher,
    ) -> Result<Vec<CudaKernelArgument<'o>>, FfiError> {
        let envelope = &self.envelope;
        envelope.validate_frame(frame)?;

        // The physical arguments can name an array several times, and each occurrence could also be a tensor map that
        // hides its address. Check every logical array once, including both sides of each alias, and derive all of its
        // arguments from the checked address.
        let mut arrays = Vec::with_capacity(envelope.argument_bindings.len());

        for (logical, binding) in envelope.argument_bindings.iter().enumerate() {
            let element_type = self.buffer_types[logical];
            let dimensions = &envelope.parameter_types[logical].1;
            let buffer = match *binding {
                CudaKernelBufferBinding::Input(input) => {
                    let FfiInput::Buffer { buffer } = frame.input(input)?;
                    buffer.validate_type_and_shape(element_type, dimensions, "CUDA")?;
                    buffer
                }
                CudaKernelBufferBinding::Output(output) => {
                    let FfiOutput::Buffer { buffer } = frame.output(output)?;
                    buffer.validate_type_and_shape(element_type, dimensions, "CUDA")?;
                    buffer
                }
                CudaKernelBufferBinding::ReadWrite { input, output } => {
                    let FfiInput::Buffer { buffer: input_buffer } = frame.input(input)?;
                    let FfiOutput::Buffer { buffer: output_buffer } = frame.output(output)?;

                    input_buffer.validate_type_and_shape(element_type, dimensions, "CUDA")?;
                    output_buffer.validate_type_and_shape(element_type, dimensions, "CUDA")?;

                    // SAFETY: Compare device addresses without dereferencing them to verify XLA honored the in-place
                    // alias.
                    if unsafe { input_buffer.data() != output_buffer.data() } {
                        return Err(FfiError::invalid_argument(
                            "CUDA read-write kernel parameter buffer is not aliased in place",
                        ));
                    }

                    output_buffer
                }
            };

            // SAFETY: The caller guarantees the allocation lifetime or confines this address to a mock invocation.
            arrays.push(unsafe { buffer.cuda_kernel_argument() }?);
        }

        envelope
            .parameters
            .iter()
            .map(|parameter| match parameter {
                CudaKernelParameterBinding::Array(index) => Ok(arrays[*index]),
                CudaKernelParameterBinding::Scalar(value) => Ok(CudaKernelArgument::Scalar(*value)),
                CudaKernelParameterBinding::TensorMap { array, layout } => {
                    let CudaKernelArgument::DevicePointer(pointer) = arrays[*array] else { unreachable!() };
                    Ok(launcher.encode_tensor_map(pointer, layout)?.into())
                }
            })
            .collect()
    }
}

/// Lazily initializes CUDA launch support with configured cache limits for a selected PJRT client.
struct CudaRuntimeProvider {
    /// Per-context and device module cache limits applied to each initialized [`CudaKernelLauncher`].
    limits: CudaKernelCacheLimits,
}

impl RuntimeProvider for CudaRuntimeProvider {
    fn identifier(&self) -> &str {
        CUDA_KERNEL_CUSTOM_CALL_TARGET
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, XlaError> {
        requirement.validate_builtin(self.identifier())?;
        let platform = client.platform_name()?;
        if !platform.eq_ignore_ascii_case("cuda") {
            return Err(RuntimeError::UnsupportedPlatform {
                identifier: self.identifier().to_owned(),
                platform: platform.into_owned(),
            }
            .into());
        }

        Ok(Arc::new(CudaKernelRuntime::new(client, self.limits)?))
    }
}

/// Session extension that shares its launcher with each prepared invocation. The execution fence retains the launcher
/// even when another extension delegates preparation to a temporary [`CudaKernelRuntime`].
struct CudaKernelRuntime {
    /// PJRT client against which this runtime validates invocation meshes.
    client: &'static Client<'static>,

    /// Stable allocation borrowed by native handlers through [`CUDA_RUNTIME_TYPE_ID`].
    launcher: Arc<CudaKernelLauncher>,

    /// Stable allocation through which the cuBLASLt product handler loads its library on first use.
    products: Arc<cublaslt::CublasLtRuntime>,
}

impl CudaKernelRuntime {
    /// Loads the driver with `limits` and idempotently registers the shared handler for this CUDA plugin.
    fn new(client: &'static Client<'static>, limits: CudaKernelCacheLimits) -> Result<Self, XlaError> {
        let launcher = Arc::new(client.cuda_kernel_launcher_with_cache_limits(limits)?);
        let products = Arc::new(cublaslt::CublasLtRuntime::new(client.cuda_version()?));
        CudaCallSite::register(client)?;
        Ok(Self { client, launcher, products })
    }
}

impl RuntimeExtension for CudaKernelRuntime {
    fn validate(&self, mesh: &DeviceMesh) -> Result<(), XlaError> {
        self.client.validate_kernel_participants(mesh)?;
        Ok(())
    }

    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
        if !ptr::eq(self.client, resources.client()) {
            return Err(RuntimeError::InvalidConfiguration {
                identifier: CUDA_KERNEL_CUSTOM_CALL_TARGET.into(),
                reason: "runtime was initialized for another PJRT client".into(),
            }
            .into());
        }
        let data = Arc::as_ptr(&self.launcher).cast_mut().cast();
        resources.retain(Arc::clone(&self.launcher));

        let products = Arc::as_ptr(&self.products).cast_mut().cast();
        resources.retain(Arc::clone(&self.products));

        // SAFETY: The invocation owns strong references through completion. Handlers borrow the shared launcher under
        // `CUDA_RUNTIME_TYPE_ID`, whose cache synchronizes concurrent submissions, and the immutable product state
        // under its own type ID.
        unsafe {
            resources.add_ffi_user_data(FfiUserData::new(CUDA_RUNTIME_TYPE_ID, data))?;
            resources.add_ffi_user_data(FfiUserData::new(cublaslt::CUBLASLT_RUNTIME_TYPE_ID, products))
        }
    }
}

/// Places whole output arrays on the mesh of `sharding`, preserving its manual variation at each output rank.
/// Without a declared placement the custom call infers the outputs' manual variation from its inputs.
fn replicated_outputs(outputs: Vec<ArrayType>, sharding: Option<&Sharding>) -> Result<Vec<ArrayType>, TypeError> {
    let Some(sharding) = sharding else { return Ok(outputs) };
    outputs
        .into_iter()
        .map(|output| {
            let sharding = sharding.with_dimensions(vec![ShardingDimension::Replicated; output.rank()])?;
            Ok(output.with_sharding(sharding)?)
        })
        .collect()
}

/// Requires at least one physical pointer or tensor map per logical parameter and valid storage bits for static scalar
/// arguments. A parameter without any argument is an array that the kernel cannot access, which hides a mistake in the
/// mapping.
fn validate_parameter_mapping(
    parameters: &[CudaKernelParameterBinding],
    logical_count: usize,
) -> Result<(), KernelCallError> {
    let mut seen = vec![false; logical_count];
    for parameter in parameters {
        match parameter {
            CudaKernelParameterBinding::Array(index)
            | CudaKernelParameterBinding::TensorMap { array: index, layout: _ } => {
                *seen.get_mut(*index).ok_or_else(|| KernelCallError::Invalid {
                    message: format!("CUDA parameter mapping names array {index}, but the kernel has {logical_count}"),
                })? = true;
            }
            CudaKernelParameterBinding::Scalar(value) => value.validate()?,
        }
    }

    if seen.contains(&false) {
        return Err(KernelCallError::Invalid {
            message: "CUDA parameter mapping must name every logical array at least once".into(),
        });
    }
    Ok(())
}

/// Requires every tensor map to stay inside its array. Call this after [`validate_parameter_mapping`], which checks the
/// indices into `parameter_types`.
fn validate_tensor_maps(
    parameters: &[CudaKernelParameterBinding],
    parameter_types: &[(String, Vec<usize>)],
) -> Result<(), KernelCallError> {
    for parameter in parameters {
        if let CudaKernelParameterBinding::TensorMap { array, layout } = parameter {
            let (element_type, shape) = &parameter_types[*array];
            layout.validate_array(element_type, shape)?;
        }
    }
    Ok(())
}

/// Checks stored FFI buffer types during custom call construction and decoding. Ryft lowers signed and unsigned one-bit
/// integers to signless StableHLO `i1`, so XLA supplies predicate buffers and loses the integer distinction.
fn validate_stored_buffer_type(element_type: FfiBufferType) -> Result<(), KernelCallError> {
    if matches!(element_type, FfiBufferType::I1 | FfiBufferType::U1) {
        return Err(KernelCallError::Invalid {
            message: format!("CUDA custom call adapter does not support `{element_type}` array buffers"),
        });
    }
    Ok(())
}

/// Releases the allocation transferred to XLA when a call site was instantiated.
///
/// # Safety
///
/// XLA must supply the unique allocation previously installed under [`CUDA_CALL_SITE_TYPE_ID`].
unsafe extern "C" fn drop_cuda_call_site(state: *mut c_void) {
    // SAFETY: XLA calls this registered deleter exactly once for a successful state transfer.
    drop(unsafe { Box::from_raw(state.cast::<CudaCallSiteState>()) });
}

/// Installs the decoded image or its validation error without dispatching or acquiring the session runtime.
fn instantiate_cuda_kernel(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let context = frame.context()?;
    let state = Box::into_raw(Box::new(CudaCallSite::from_frame(frame))).cast();

    // SAFETY: A successful setter transfers the boxed state to XLA until its registered deleter is called, whereas on
    // failure XLA does not acquire it. The same type ID is used to borrow the state on execution.
    match unsafe { context.set_state(FfiExecutionStage::Instantiation, CUDA_CALL_SITE_TYPE_ID, state) } {
        Ok(()) => Ok(()),
        Err(error) => {
            // SAFETY: `set_state` failed, so XLA did not take ownership of `state`.
            unsafe { drop_cuda_call_site(state) };

            match error {
                FfiError::Unimplemented { .. } => Ok(()),
                _ => Err(error),
            }
        }
    }
}

/// Launches a verified artifact on the invocation stream. Stateless plugins verify every byte on each execution.
///
/// XLA activates the CUDA context of its stream before it runs the operations of an executable on this thread, so
/// tensor maps are encoded for the device of the launch. Encoding fails without a current context, and the launch
/// rejects a stream that belongs to another one before enqueueing any work.
fn launch_cuda_kernel<const STAGED: bool>(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let (context, data) = frame.session_runtime_data(CUDA_RUNTIME_TYPE_ID, "CUDA")?;
    let instantiated = if STAGED { CudaCallSite::instantiated(&context)? } else { None };
    let local;
    let site = match instantiated {
        Some(site) => site,
        None => {
            local = CudaCallSite::from_frame(frame)?;
            &local
        }
    };

    // SAFETY: The invocation retains the launcher registered by `CudaKernelRuntime::prepare` through completion.
    let launcher = unsafe { &*data.cast::<CudaKernelLauncher>() };

    // SAFETY: XLA supplies live device buffers and keeps them available to work enqueued on its invocation stream.
    let arguments = unsafe { site.arguments(frame, launcher) }?;

    // SAFETY: XLA owns buffer readiness, functional aliasing, and the invocation stream. The launcher checks context,
    // device, graph capture, and canonical launch limits, and session completion retains modules through all queued
    // work.
    let launch = unsafe { context.cuda_kernel_launch(arguments) }.map_err(FfiError::from)?;

    // SAFETY: The installer vouches for the native code and capture exclusion. The verified buffers and aliases match
    // the artifact ABI, and XLA supplies ordering and lifetime on its stream.
    unsafe { launcher.launch(&site.artifact, &launch) }.map_err(FfiError::from)?;
    Ok(())
}

/// Typed XLA FFI entry point for the shared CUDA artifact launcher.
///
/// # Safety
///
/// `frame` must be a valid pointer to an XLA-owned [`XLA_FFI_CallFrame`] for the duration of this callback, as required
/// by [`FfiHandler::dispatch`] and [`FfiCallFrame::from_c_api`].
unsafe extern "C" fn cuda_kernel_handler<const STAGED: bool>(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    let state_type_id = if STAGED { CUDA_CALL_SITE_TYPE_ID } else { FfiTypeId::UNKNOWN };

    // SAFETY: XLA supplies a call frame that outlives this invocation.
    unsafe {
        FfiHandler::dispatch(frame, state_type_id, |frame| match frame.stage() {
            FfiExecutionStage::Instantiation if STAGED => instantiate_cuda_kernel(frame),
            FfiExecutionStage::Execution => launch_cuda_kernel::<STAGED>(frame),
            _ => Ok(()),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashSet;
    use std::sync::{OnceLock, Weak};

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use std::convert::Infallible;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use std::env;
    #[cfg(feature = "cuda-13")]
    use std::fs;
    #[cfg(feature = "cuda-13")]
    use std::io::ErrorKind;
    #[cfg(feature = "cuda-13")]
    use std::process::Command;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use serde_json::{Value as JsonValue, json};

    #[cfg(feature = "cuda-13")]
    use tempfile::tempdir;

    use ryft_core::{
        Array as CoreArray, ArrayIrOperation, ArrayIrValue, ArrayOperation, Context, CustomCall, CustomCallBatching,
        Device, DimensionBounds, DimensionFromScalarOperation, DimensionVariable, EffectClasses, Layout, LogicalMesh,
        MeshAxis, MeshAxisType, Placeholder, ProgramBuilder, ReferenceRead, ReferenceWrite, StagedFunction,
        TiledLayout,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KERNEL_KEY_VERSION, KernelCallOperation, KernelDefinition, KernelOperation,
        KernelParameter, KernelParameterAccess, MappingExpression, ParameterWindow,
    };
    use ryft_pjrt::extensions::ffi::{
        XLA_FFI_Api, XLA_FFI_ArgType_BUFFER, XLA_FFI_AttrType_STRING, XLA_FFI_Buffer, XLA_FFI_ByteSpan,
        XLA_FFI_DataType, XLA_FFI_DataType_S32, XLA_FFI_DataType_TOKEN, XLA_FFI_Error_Code_INTERNAL,
        XLA_FFI_Error_Destroy_Args, XLA_FFI_Error_GetDetails_Args, XLA_FFI_RetType_BUFFER, XLA_FFI_State_Get_Args,
        XLA_FFI_State_Set_Args,
    };
    use ryft_pjrt::{ClientOptions, CpuClientOptions, ExecutionDeviceInputs, ExecutionInput};
    use ryft_xla::{
        Array, CompilationOptions, Constant, FromPjrt, KernelCustomCall, LoweringOptions, Operation as XlaOperation,
        Platform, ProgramLoweringExtension, RUNTIME_REQUIREMENTS_ATTRIBUTE, RuntimeExtensions, Session, Type, Value,
    };

    #[cfg(all(feature = "ptx", any(feature = "cuda-12", feature = "cuda-13")))]
    use ryft_core::Reduce;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_core::{Add, CompilationCacheDomain, CompilationTracer, OneLike, ProjectedValue};
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_kernels::{
        KernelCallContext, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelSchedule,
    };
    #[cfg(feature = "cuda-12")]
    use ryft_pjrt::load_cuda_12_plugin;
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::load_cuda_13_plugin;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_pjrt::{GpuClientOptions, GpuMemoryAllocator, GpuPlatform, VERSION as PJRT_VERSION, Value as PjrtValue};
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_xla::{KernelCompilerBinding, KernelExecutionFacts, KernelTarget};

    use crate::launchers::tests::test_launcher_for_version;
    use crate::launches::tests::test_device_pointer;
    use crate::tests::{test_artifact, test_fatbin};
    use crate::{CudaKernelParameterType, CudaScalarType, CudaScalarValue, CudaTensorMapLayout, CudaVersion};

    #[cfg(all(feature = "ptx", any(feature = "cuda-12", feature = "cuda-13")))]
    use crate::kernels::ptx::{
        Assembler, Axis, KernelSignature, Program, SpecialRegister, Target, WarpLayout, WarpReduction,
    };
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use crate::launchers::tests::TestContext;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use crate::{CudaComputeCapability, CudaKernelLaunch};

    use super::*;

    /// Forwards a preconstructed [`RuntimeExtension`] under a dedicated test requirement identifier.
    struct ForwardingProvider {
        /// Identifier used by the test requirement.
        identifier: &'static str,

        /// Shared runtime extension returned from `initialize`.
        extension: Arc<dyn RuntimeExtension>,
    }

    impl RuntimeProvider for ForwardingProvider {
        fn identifier(&self) -> &str {
            self.identifier
        }

        fn initialize(
            &self,
            client: &'static Client<'static>,
            requirement: &RuntimeRequirement,
        ) -> Result<Arc<dyn RuntimeExtension>, XlaError> {
            let _ = (client, requirement);
            Ok(self.extension.clone())
        }
    }

    /// Selects a CPU client by device count so a test can exercise two distinct clients on one platform.
    fn cpu_client(device_count: usize) -> Result<&'static Client<'static>, XlaError> {
        Platform::Cpu.client(Some(ClientOptions::CPU(CpuClientOptions {
            device_count: Some(device_count),
            ..Default::default()
        })))
    }

    /// Returns the CUDA client selected by `RYFT_TEST_EXECUTION_PLATFORM` along with its expected CUDA major version.
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    pub(crate) fn cuda_client() -> Result<Option<(u32, &'static Client<'static>)>, PjrtError> {
        let (major, plugin) = match env::var("RYFT_TEST_EXECUTION_PLATFORM").ok().as_deref() {
            #[cfg(feature = "cuda-12")]
            Some("cuda-12") => (12, load_cuda_12_plugin()?),
            #[cfg(feature = "cuda-13")]
            Some("cuda-13") => (13, load_cuda_13_plugin()?),
            _ => return Ok(None),
        };

        let session = Session::builder()
            .plugin(plugin)
            .client_options(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            }))
            .build()
            .map_err(|error| match error {
                XlaError::Pjrt(error) => error,
                other => PjrtError::internal(other.to_string()),
            })?;
        Ok(Some((major, session.client())))
    }

    /// Compiles the source under test for the selected Blackwell device, preserving subnormal values.
    #[cfg(feature = "cuda-13")]
    pub(super) fn packing_session(source: &str) -> Result<Option<(Session, Vec<u8>)>, XlaError> {
        let Some((13, client)) = cuda_client()? else { return Ok(None) };
        if client.addressable_devices()?[0].cuda_compute_capability()?.architecture() != "sm_100" {
            return Ok(None);
        }

        let compiler = env::var_os("CUDA_NVCC").unwrap_or_else(|| "/usr/local/cuda/bin/nvcc".into());
        let directory = tempdir().unwrap();
        let path = directory.path().join("pack.cu");
        let image = directory.path().join("pack.ptx");
        fs::write(&path, source).unwrap();
        let result = Command::new(compiler)
            .args(["-std=c++17", "--ptx", "-arch=sm_100a", "--ftz=false"])
            .arg(&path)
            .arg("-o")
            .arg(&image)
            .output();
        match result {
            Ok(result) => assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr)),
            Err(error) if error.kind() == ErrorKind::NotFound && env::var_os("CUDA_NVCC").is_none() => {
                eprintln!("skipping packing test because `nvcc` is unavailable (`CUDA_NVCC` is unset)");
                return Ok(None);
            }
            Err(error) => panic!("failed to run nvcc ({error})"),
        }

        // SAFETY: These tests submit only their matching packing kernels and exclude graph capture.
        let provider = unsafe { runtime_provider() };
        let extensions = RuntimeExtensions::new().with_provider(provider)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;
        Ok(Some((session, fs::read(image).unwrap())))
    }

    /// Compares every output buffer of the CUDA packer with its interpreted kernel definition.
    #[cfg(feature = "cuda-13")]
    pub(super) fn check_pack_launch(
        session: &Session,
        definition: &KernelDefinition,
        call: CustomCallOperation,
        inputs: Vec<CoreArray>,
    ) -> Result<(), XlaError> {
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            move |_, _, arguments| Ok(CustomCall::custom_call(&call, &arguments)?),
            vec![],
            inputs.iter().map(|input| Type::from(input.r#type().into_owned())).collect(),
            CompilationOptions::new(session.mesh([])?),
        )
        .unwrap();
        let executable = staged.lower(session)?.compile(session)?.into_executable();
        let arguments = inputs
            .iter()
            .map(|input| {
                Array::from_host_buffer(session, input.r#type().into_owned(), None, None, input.storage_bytes())
                    .map(Value::Array)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = executable.execute(session, arguments)?;
        let expected = definition.interpret(inputs, 1).unwrap();
        assert_eq!(outputs.len(), expected.len());
        for (output, expected) in outputs.iter().zip(expected) {
            assert_eq!(output.as_array().unwrap().copy_to_host()?, expected);
        }
        Ok(())
    }

    /// Returns a scalar identity kernel definition with a functional read-write alias and no external reference slot.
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

    /// Returns the same scalar identity with an observable bounds check on its input.
    fn checked_definition() -> KernelDefinition {
        let template = definition();
        KernelDefinition::trace(template.operation().clone(), |(references, _)| {
            let value = references[0].read()?;
            references[0].context().bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                    DimensionVariable::new("index", DimensionBounds::new(0, Some(1))?).into(),
                )),
                vec![],
                std::slice::from_ref(&value),
            )?;
            references[0].write(&value)
        })
        .unwrap()
    }

    /// Returns a definition with one aliased scalar, one independent input and one independent output.
    fn mixed_definition() -> KernelDefinition {
        let parameters =
            [KernelParameterAccess::ReadWrite, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .into_iter()
                .map(|access| KernelParameter::whole_array(ArrayType::scalar(DataType::I32), access).unwrap())
                .collect();
        let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[1].read()?)?;
            references[2].write(&references[1].read()?)
        })
        .unwrap()
    }

    /// Returns an identity kernel definition that reads and writes an `i32` matrix of shape `[8, 4]` in place.
    fn matrix_definition() -> KernelDefinition {
        let matrix = ArrayType::new_static(DataType::I32, [8, 4]);
        let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// Passes the matrix of [`matrix_definition`] as a tensor map with tiles of 4 rows and by its address.
    fn matrix_bindings() -> [CudaKernelParameterBinding; 2] {
        let layout = CudaTensorMapLayout::new(CudaScalarType::I32, [4, 8], [16], [4, 4]);
        [CudaKernelParameterBinding::TensorMap { array: 0, layout }, CudaKernelParameterBinding::Array(0)]
    }

    /// Returns a ready PTX artifact fixture constructed from the platform runtime's public types.
    fn artifact(parameters: impl Into<Vec<CudaKernelParameterType>>) -> CudaKernelArtifact {
        let ptx = indoc! {b"
            .version 8.0
            .target sm_90
            .address_size 64
            .visible .entry identity(.param .u64 data) { ret; }
        "};
        CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            ptx.to_vec(),
            "identity",
            "compute_90",
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap(),
            CudaKernelAbi::new("fixture.pointer", 1, parameters.into()).unwrap(),
        )
        .unwrap()
    }

    /// Returns the validated metadata of a fresh call.
    fn envelope(operation: &CustomCallOperation) -> CudaEnvelope {
        CudaEnvelope::from_operation(operation).unwrap().0
    }

    /// Returns the artifact as embedded in an XLA call before restoring any direct execution safeguards.
    pub(crate) fn embedded_artifact(operation: &CustomCallOperation) -> CudaKernelArtifact {
        CudaEnvelope::from_operation(operation).unwrap().1
    }

    /// Copies the call boundary and the attributes that the selected test leaves unchanged.
    fn copy_call(original: &CustomCallOperation, keep: impl Fn(&str) -> bool) -> CustomCallOperation {
        let mut operation = CustomCallOperation::new(original.target_name(), original.output_types().to_vec())
            .with_input_layouts(original.input_layouts().iter().cloned())
            .with_input_output_aliases(original.input_output_aliases().iter().copied())
            .unwrap()
            .with_batching(original.batching());
        if let Some(effect) = original.effect_class() {
            operation = operation.with_effect_class(effect);
        }

        for (name, value) in original.attributes() {
            if keep(name) {
                operation = operation.with_attribute(name, value.clone());
            }
        }
        operation
    }

    /// Replaces just the CUDA envelope and recomputes its digest, preserving the runtime and kernel annotations.
    fn with_envelope(original: &CustomCallOperation, envelope: &CudaEnvelope) -> CustomCallOperation {
        let artifact = embedded_artifact(original);
        let operation = copy_call(original, |name| !name.starts_with("ryft.cuda."));
        envelope.attach(operation, artifact.bytes()).unwrap()
    }

    /// Returns the metadata, PTX text, and digest as rendered by the StableHLO string printer.
    fn printed_payload(operation: &CustomCallOperation) -> (String, String, String) {
        let (envelope, artifact) = CudaEnvelope::from_operation(operation).unwrap();
        let metadata = serde_json::to_string(&envelope).unwrap();
        let image = String::from_utf8(artifact.bytes().to_vec()).unwrap().replace('\n', "\\0A");
        (metadata.replace('"', "\\22"), image, CudaEnvelope::digest(metadata.as_bytes(), artifact.bytes()))
    }

    /// Constructs a rank-0 FFI descriptor whose address is only compared inside the mock.
    pub(super) fn scalar_buffer(data_type: XLA_FFI_DataType, address: usize) -> XLA_FFI_Buffer {
        XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: ptr::null_mut(),
            data_type,
            data: ptr::without_provenance_mut(address),
            rank: 0,
            dimensions: ptr::null(),
        }
    }

    /// Provides a native call frame whose buffers, attributes and stage state live for the callback. A missing
    /// descriptor represents a null buffer handle.
    pub(super) fn with_cuda_test_frame<R>(
        fields: &[(&str, &[u8])],
        inputs: &mut [Option<XLA_FFI_Buffer>],
        outputs: &mut [Option<XLA_FFI_Buffer>],
        test: impl FnOnce(&FfiCallFrame<'_>) -> R,
    ) -> R {
        /// Stores the state pointer into the single test context slot with XLA's ownership transfer contract.
        unsafe extern "C" fn set(arguments: *mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error {
            // SAFETY: The caller passes a valid `XLA_FFI_State_Set_Args` whose `context` points to the local `state`
            // slot owned by `with_cuda_test_frame`.
            let arguments = unsafe { &*arguments };

            // SAFETY: `raw.context` was initialized with `(&raw mut state).cast()`, which outlives this callback.
            unsafe { *arguments.context.cast::<*mut c_void>() = arguments.state };
            ptr::null_mut()
        }

        /// Returns the immutable slot installed while this call site was instantiated.
        unsafe extern "C" fn get(arguments: *mut XLA_FFI_State_Get_Args) -> *mut XLA_FFI_Error {
            // SAFETY: The caller passes a valid `XLA_FFI_State_Get_Args` whose `context` points to the local `state`
            // slot owned by `with_cuda_test_frame`.
            let arguments = unsafe { &mut *arguments };

            // SAFETY: `raw.context` was initialized with `(&raw mut state).cast()`, which outlives this callback.
            arguments.state = unsafe { *arguments.context.cast::<*mut c_void>() };
            ptr::null_mut()
        }

        let mut input_types = vec![XLA_FFI_ArgType_BUFFER; inputs.len()];
        let mut output_types = vec![XLA_FFI_RetType_BUFFER; outputs.len()];
        let [mut inputs, mut outputs] = [inputs, outputs].map(|buffers| {
            buffers
                .iter_mut()
                .map(|buffer| buffer.as_mut().map_or(ptr::null_mut(), |buffer| ptr::from_mut(buffer).cast()))
                .collect::<Vec<_>>()
        });

        let mut name_spans = fields.iter().map(|(name, _)| XLA_FFI_ByteSpan::from(*name)).collect::<Vec<_>>();
        let mut value_spans = fields
            .iter()
            .map(|(_, value)| XLA_FFI_ByteSpan { ptr: value.as_ptr().cast(), len: value.len() })
            .collect::<Vec<_>>();
        let mut names = name_spans.iter_mut().map(ptr::from_mut).collect::<Vec<_>>();
        let mut values = value_spans.iter_mut().map(|value| ptr::from_mut(value).cast()).collect::<Vec<_>>();
        let mut types = vec![XLA_FFI_AttrType_STRING; fields.len()];

        let mut state: *mut c_void = ptr::null_mut();

        // SAFETY: The C structs contain numbers, nullable pointers, and optional callbacks, and all pointees outlive
        // the test.
        let mut api: XLA_FFI_Api = unsafe { mem::zeroed() };
        api.struct_size = size_of_val(&api);
        api.XLA_FFI_State_Set = Some(set);
        api.XLA_FFI_State_Get = Some(get);

        // SAFETY: `XLA_FFI_CallFrame` contains only integer and pointer fields.
        let mut raw: XLA_FFI_CallFrame = unsafe { mem::zeroed() };
        raw.struct_size = size_of_val(&raw);
        raw.api = &api;
        raw.context = (&raw mut state).cast();

        raw.args.struct_size = size_of_val(&raw.args);
        raw.args.size = inputs.len() as i64;
        raw.args.types = input_types.as_mut_ptr();
        raw.args.args = inputs.as_mut_ptr();

        raw.rets.struct_size = size_of_val(&raw.rets);
        raw.rets.size = outputs.len() as i64;
        raw.rets.types = output_types.as_mut_ptr();
        raw.rets.rets = outputs.as_mut_ptr();

        raw.attributes.struct_size = size_of_val(&raw.attributes);
        raw.attributes.size = fields.len() as i64;
        raw.attributes.names = names.as_mut_ptr();
        raw.attributes.types = types.as_mut_ptr();
        raw.attributes.attributes = values.as_mut_ptr();

        // SAFETY: `raw` and all of its metadata pointees remain live throughout `test(&frame)`.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        let result = test(&frame);

        if !state.is_null() {
            // SAFETY: `set` wrote the boxed `CudaCallSiteState` pointer installed by instantiation into `state`.
            unsafe { drop_cuda_call_site(state) };
        }
        result
    }

    /// Expected StableHLO for a scalar read-write call with one aliased result.
    fn scalar_call_module(target: &str, configuration: &str) -> String {
        let layout = "[dense<> : tensor<0xindex>]";
        let alias = "#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, \
                     operand_tuple_indices = []>";
        let abi = format!(
            "api_version = 4 : i32, backend_config = {{{configuration}}}, operand_layouts = {layout}, \
                           output_operand_aliases = [{alias}], result_layouts = {layout}",
        );

        formatdoc! {r#"
            module {{
              func.func @main(%arg0: tensor<i32>) -> tensor<i32> {{
                %0 = stablehlo.custom_call @{target}(%arg0) {{{abi}}} : (tensor<i32>) -> tensor<i32>
                return %0 : tensor<i32>
              }}
            }}
        "#}
    }

    /// Exercises the actual registered callback through a session that lacks CUDA authorization and through bare PJRT.
    fn check_missing_cuda_runtime(
        unprivileged: &Session,
        raw: &CustomCallOperation,
        input: &Array,
    ) -> Result<(), XlaError> {
        // Rebuild the same call by hand, omitting only the runtime requirement. This executes the registered handler
        // and reports that the invoking session did not supply its runtime before the artifact can launch.
        let unannotated = copy_call(raw, |name| name != RUNTIME_REQUIREMENTS_ATTRIBUTE);

        let unchecked = StagedFunction::<Session, Type, Type>::stage(
            move |_, _, input| Ok(CustomCall::custom_call(&unannotated, [&input])?.remove(0)),
            vec![],
            Type::Array(ArrayType::scalar(DataType::I32)),
            CompilationOptions::new(unprivileged.mesh([])?),
        )
        .unwrap()
        .lower(unprivileged)?
        .compile(unprivileged)?;

        let result = unchecked.executable().execute(unprivileged, Value::Array(input.clone())).and_then(|value| {
            let Value::Array(output) = value else { panic!("expected a scalar array") };
            output.block_until_ready()
        });
        assert!(
            matches!(
                result,
                Err(XlaError::Pjrt(PjrtError::InvalidArgument { ref message, .. }))
                    if message.contains("missing session CUDA runtime"),
            ),
            "{result:?}",
        );

        // Calling the loaded executable directly through PJRT also reaches the registered handler without a context.
        let native = unchecked.program().executable();
        let device = native.addressable_devices()?.remove(0);
        let buffer = input.device_shard(device.id()?).unwrap().buffer().unwrap().clone();
        let inputs = [ExecutionInput { buffer, donatable: false }];
        let arguments = ExecutionDeviceInputs { inputs: &inputs, ..Default::default() };

        let result = native
            .execute(vec![arguments], vec![], 0, None, None, None, None, &[])
            .and_then(|execution| execution.block_until_ready());
        assert!(matches!(
            result,
            Err(PjrtError::InvalidArgument { ref message, .. }) if message.contains("missing session CUDA runtime"),
        ));

        Ok(())
    }

    #[test]
    fn test_kernel_call_error_from_error() {
        let error = KernelCallError::from(Error::integration("missing CUDA context"));
        assert_eq!(error.to_string(), "missing CUDA context");
        assert!(matches!(
            error,
            KernelCallError::Platform(error) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::Integration { message, .. }) if message == "missing CUDA context",
            ),
        ));
    }

    #[test]
    fn test_ffi_error_from_error() {
        assert!(matches!(
            FfiError::from(Error::invalid_argument("invalid buffer")),
            FfiError::InvalidArgument { message, .. } if message == "invalid buffer",
        ));
        assert!(matches!(
            FfiError::from(Error::unavailable("device busy")),
            FfiError::Unavailable { message, .. } if message == "device busy",
        ));
        assert!(matches!(
            FfiError::from(Error::integration("stream missing")),
            FfiError::FailedPrecondition { message, .. } if message == "stream missing",
        ));
        assert!(matches!(
            FfiError::from(Error::internal("invalid driver response")),
            FfiError::Internal { message, .. } if message == "invalid driver response",
        ));

        let driver = Error::driver("cuLaunchKernel", 710, "CUDA_ERROR_ASSERT", "device-side assert triggered");
        assert!(matches!(
            FfiError::from(driver.clone()),
            FfiError::Internal { message, .. }
                if message == "the CUDA driver function `cuLaunchKernel` failed with `CUDA_ERROR_ASSERT` (710): \
                               device-side assert triggered",
        ));
        assert!(matches!(
            FfiError::from(Error::submission(driver)),
            FfiError::Internal { message, .. }
                if message == "the CUDA kernel may have been submitted: the CUDA driver function `cuLaunchKernel` \
                               failed with `CUDA_ERROR_ASSERT` (710): device-side assert triggered",
        ));
        assert!(matches!(
            FfiError::from(Error::Multiple { errors: vec![Error::internal("first"), Error::unavailable("second")] }),
            FfiError::Internal { message, .. } if message == "first; second",
        ));
    }

    #[test]
    fn test_xla_error_from_error() {
        let error = XlaError::from(Error::integration("missing CUDA context"));
        assert_eq!(error.to_string(), "missing CUDA context");
        assert!(matches!(
            error.downcast_custom::<Error>(),
            Some(Error::Integration { message, .. }) if message == "missing CUDA context",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_new() {
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        assert_eq!(adapter.target_name(), "ryft.test.ready");
        assert_eq!(adapter.parameters(), &[CudaKernelParameterBinding::Array(0)]);
        assert!(!adapter.row_major_layouts());
        assert!(!adapter.assertions());
        let distinct = CudaKernelCustomCallAdapter::new("ryft.test.other", [0]);
        let set = HashSet::from([adapter.clone()]);
        assert!(set.contains(&adapter));
        assert!(!set.contains(&distinct));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_parameters() {
        let nan = f32::from_bits(0x7fc0_1234);
        let parameters = vec![
            CudaKernelParameterBinding::from(4i32),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::U32(9)),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::F32(nan)),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::Bool(true)),
            CudaKernelParameterBinding::Array(0),
        ];
        let adapter = CudaKernelCustomCallAdapter::from_parameters("ryft.test.ready", parameters.clone());
        assert_eq!(adapter.parameters(), parameters);

        let definition = definition();
        let verified = definition.verify().unwrap();
        let parameter_types = vec![
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
            CudaKernelParameterType::Scalar(CudaScalarType::U32),
            CudaKernelParameterType::Scalar(CudaScalarType::F32),
            CudaKernelParameterType::Scalar(CudaScalarType::Bool),
            CudaKernelParameterType::DevicePointer,
        ];

        let fatbin = CudaKernelArtifact::new(
            CudaArtifactFormat::Fatbin,
            test_fatbin(&[1, 2, 3, 4]),
            "identity",
            "sm_90",
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap(),
            CudaKernelAbi::new("fixture.pointer", 1, parameter_types.clone()).unwrap(),
        )
        .unwrap();

        for output in [artifact(parameter_types.clone()), test_artifact(parameter_types.clone()), fatbin] {
            let custom_call = KernelCustomCall::from_output(&verified, b"static scalars", &output, &adapter).unwrap();
            let (decoded, decoded_artifact) =
                CudaKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap();
            assert_eq!(decoded, adapter);
            assert_eq!(decoded_artifact, output);

            // Artifact equality normalizes PTX terminators. The wire format must preserve the original bytes.
            assert_eq!(decoded_artifact.bytes(), output.bytes());
            assert_eq!(
                decoded.argument_bindings(&verified).unwrap(),
                vec![CudaKernelBufferBinding::ReadWrite { input: 0, output: 0 }],
            );
        }
        assert!(matches!(
            adapter.custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer])),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA artifact ABI does not match the declared parameter mapping",
        ));

        let missing =
            CudaKernelCustomCallAdapter::from_parameters("ryft.test.ready", [CudaKernelParameterBinding::from(0i32)]);
        assert!(matches!(
            missing.custom_call(&verified, &artifact(parameter_types)),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA parameter mapping must name every logical array at least once",
        ));

        let invalid_padding = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready",
            [CudaKernelParameterBinding::Array(0), CudaKernelParameterBinding::Scalar(CudaScalarValue::F4E2M1FN(0x10))],
        );
        let f4_output = artifact([
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::Scalar(CudaScalarType::F4E2M1FN),
        ]);
        assert!(matches!(
            invalid_padding.custom_call(&verified, &f4_output),
            Err(KernelCallError::Platform(error))
                if matches!(
                    error.downcast_ref::<Error>(),
                    Some(Error::InvalidArgument { message, .. })
                        if message == "CUDA `f4e2m1fn` scalar storage byte `0x10` has non-zero upper padding bits",
                ),
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]).with_pointer_alignment(512).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        let custom_call =
            KernelCustomCall::from_output(&verified, b"ready configuration", &artifact, &adapter).unwrap();
        assert!(custom_call.operation().runtime_requirements().unwrap().is_empty());

        let (decoded_adapter, decoded) =
            CudaKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap();
        assert_eq!(decoded_adapter, adapter);
        assert_eq!(
            adapter.argument_bindings(&verified).unwrap(),
            vec![CudaKernelBufferBinding::ReadWrite { input: 0, output: 0 }],
        );
        assert_eq!(decoded, artifact);

        let roundtrip =
            KernelCustomCall::from_output(&verified, b"ready configuration", &decoded, &decoded_adapter).unwrap();
        assert_eq!(roundtrip.operation().to_string(), custom_call.operation().to_string());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_tensor_map_and_cluster() {
        let definition = matrix_definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::TensorMap, CudaKernelParameterType::DevicePointer])
            .with_cluster([2, 1, 1])
            .unwrap();
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, matrix_bindings());
        let custom_call = KernelCustomCall::from_output(&verified, b"tensor map", &artifact, &adapter).unwrap();

        // Both arguments share one custom call buffer, whose output aliases its input.
        let operation = custom_call.operation();
        assert_eq!(operation.input_output_aliases(), &[CustomCallInputOutputAlias::new(0, 0)]);
        assert_eq!(
            envelope(operation).argument_bindings,
            vec![CudaKernelBufferBinding::ReadWrite { input: 0, output: 0 }],
        );

        let (decoded_adapter, decoded) = CudaKernelCustomCallAdapter::from_custom_call(&verified, operation).unwrap();
        assert_eq!(decoded_adapter, adapter);
        assert_eq!(decoded, artifact);
        assert_eq!(decoded.cluster(), Some([2, 1, 1]));
        assert_eq!(embedded_artifact(operation).cluster(), Some([2, 1, 1]));

        let roundtrip = KernelCustomCall::from_output(&verified, b"tensor map", &decoded, &decoded_adapter).unwrap();
        assert_eq!(roundtrip.operation().to_string(), operation.to_string());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_identity() {
        let definition = definition();
        let other: KernelDefinition = KernelDefinition::trace(definition.operation().clone(), |(references, _)| {
            let value = references[0].read()?;
            references[0].write(&value)?;
            references[0].write(&value)
        })
        .unwrap();

        let verified = definition.verify().unwrap();
        let other = other.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        let raw = adapter.custom_call(&verified, &artifact).unwrap();
        assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&other, &raw).unwrap().0, adapter);

        let custom_call = KernelCustomCall::from_output(&verified, b"fixture", &artifact, &adapter).unwrap();
        let call = custom_call.operation();
        let adapter_key = KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&adapter).unwrap();
        assert_eq!(call.validate_kernel_identity(&verified, Some((b"fixture", &adapter_key))), Ok(()));
        assert_eq!(
            call.validate_kernel_identity(&verified, Some((b"other", &adapter_key))),
            Err(KernelCallError::Invalid {
                message: "kernel configuration digest differs from the expected binding".into(),
            }),
        );
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&other, call),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));

        let unsupported = i64::from(KERNEL_KEY_VERSION) + 1;
        for (removed, replacement, message) in [
            ("ryft.kernel.semantic", None, "incomplete or mistyped kernel identity annotations"),
            (
                "ryft.kernel.configuration",
                Some(CustomCallAttribute::String("malformed".into())),
                "invalid SHA-256 kernel identity annotation",
            ),
            (
                "ryft.kernel.schema",
                Some(CustomCallAttribute::I64(unsupported)),
                &format!("unsupported kernel identity schema `{unsupported}`"),
            ),
        ] {
            let mut changed = raw.clone();
            for (name, value) in call.attributes().iter().filter(|(name, _)| name.starts_with("ryft.kernel.")) {
                if name != removed {
                    changed = changed.with_attribute(name, value.clone());
                } else if let Some(value) = replacement.clone() {
                    changed = changed.with_attribute(name, value);
                }
            }
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &changed),
                Err(KernelCallError::Invalid { message: actual }) if actual == message,
            ));
        }

        let vectorized = raw.clone().with_batching(CustomCallBatching::Vectorized);
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &vectorized),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA custom call signature differs from its verified kernel",
        ));

        let extra_requirement =
            raw.with_runtime_requirements([RuntimeRequirement::new("ryft.test.extra", 1).unwrap()]).unwrap();
        assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &extra_requirement).unwrap().0, adapter);

        let builtin = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0])
            .custom_call(&verified, &artifact)
            .unwrap();
        let stripped = copy_call(&builtin, |name| name != RUNTIME_REQUIREMENTS_ATTRIBUTE);
        let builtin_extra = stripped
            .clone()
            .with_runtime_requirements([
                RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET),
                RuntimeRequirement::new("ryft.test.extra", 1).unwrap(),
            ])
            .unwrap();

        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &builtin_extra),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA custom call signature differs from its verified kernel",
        ));
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &stripped),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA custom call signature differs from its verified kernel",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_input_layouts() {
        let row = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let column = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0, 1]);
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer; 2]);

        for (layout, order, other) in [(None, "[1, 0]", &column), (Some(column.clone()), "[0, 1]", &row)] {
            let array = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout.clone());
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                ],
            )
            .unwrap();

            let definition: KernelDefinition =
                KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
            let verified = definition.verify().unwrap();
            let custom_call = KernelCustomCall::from_output(&verified, b"layout", &artifact, &adapter).unwrap();
            let operation = custom_call.operation();
            assert_eq!(operation.input_layouts(), &[layout.clone(), layout.clone()]);
            assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&verified, operation).unwrap().0, adapter);

            let wrong_count = operation.clone().with_input_layouts([None]);
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &wrong_count),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA input layout count differs from its verified kernel",
            ));

            let changed = operation.clone().with_input_layouts([Some(other.clone()), layout.clone()]);
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &changed),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA input layout differs from its verified kernel",
            ));

            if layout.is_none() {
                for layouts in [vec![], vec![Some(row.clone()), Some(row.clone())]] {
                    let equivalent = operation.clone().with_input_layouts(layouts);
                    assert_eq!(
                        CudaKernelCustomCallAdapter::from_custom_call(&verified, &equivalent).unwrap().0,
                        adapter,
                    );
                }
            }

            let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
            let left = builder.add_input(array.clone().into());
            let right = builder.add_input(array.into());
            let outputs = builder.add_instruction(operation.clone(), vec![], vec![left, right], None).unwrap().to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder])
                .unwrap();
            let (module, _, _) = program
                .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))
                .unwrap()
                .into_parts();

            let (metadata, image, digest) = printed_payload(operation);
            let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
            let configuration = operation
                .attributes()
                .iter()
                .find_map(|(name, attribute)| match (name.as_str(), attribute) {
                    ("ryft.kernel.configuration", CustomCallAttribute::String(value)) => Some(value.as_str()),
                    _ => None,
                })
                .unwrap();

            let (arguments, result) = if layout.is_none() {
                ("%arg0: tensor<2x3xi32>, %arg1: tensor<2x3xi32>", "tensor<2x3xi32>")
            } else {
                (
                    "%arg0: tensor<2x3xi32> {mhlo.layout_mode = \"{0,1}\"}, \
                     %arg1: tensor<2x3xi32> {mhlo.layout_mode = \"{0,1}\"}",
                    r#"(tensor<2x3xi32> {mhlo.layout_mode = "{0,1}"})"#,
                )
            };
            let permutation = format!("dense<{order}> : tensor<2xindex>");
            let alias = "#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, \
                         operand_tuple_indices = []>";

            let cuda_wire = format!(
                r#"ryft.cuda.image = "{image}", ryft.cuda.metadata = "{metadata}", ryft.cuda.sha256 = "{digest}""#,
            );
            let identity_wire = format!(
                r#"ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = {KERNEL_KEY_VERSION} : i64, "#,
            );
            let wire = format!(r#"{cuda_wire}, {identity_wire}ryft.kernel.semantic = "{semantic}""#);
            let abi = format!(
                "api_version = 4 : i32, backend_config = {{{wire}}}, operand_layouts = [{permutation}, {permutation}], \
                 output_operand_aliases = [{alias}], result_layouts = [{permutation}]",
            );
            let call_signature = "(tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi32>";

            assert_eq!(
                module,
                formatdoc! {r#"
                    module {{
                      func.func @main({arguments}) -> {result} {{
                        %0 = stablehlo.custom_call @ryft.test.ready(%arg0, %arg1) {{{abi}}} : {call_signature}
                        return %0 : tensor<2x3xi32>
                      }}
                    }}
                "#},
            );
        }
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_output_layouts() {
        let row = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let column = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);

        for (layout, other) in [(None, &column), (Some(column.clone()), &row)] {
            let array = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout.clone());
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![KernelParameter::whole_array(array.clone(), KernelParameterAccess::WriteOnly).unwrap()],
            )
            .unwrap();

            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let zeros = CoreArray::from_elements(array.clone(), &[0i32; 6]).unwrap();
                let value = references[0].context().lift(ArrayIrValue::Array(zeros))?;
                references[0].write(&value)
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            let raw = adapter.custom_call(&verified, &artifact).unwrap();
            assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap().0, adapter);

            let rebuild = |outputs: Vec<ArrayType>| {
                let mut rebuilt = CustomCallOperation::new("ryft.test.ready", outputs);
                for (name, value) in raw.attributes() {
                    rebuilt = rebuilt.with_attribute(name.clone(), value.clone());
                }
                rebuilt
            };

            if layout.is_none() {
                let explicit_row = rebuild(vec![array.clone().with_layout(Some(row.clone()))]);
                let (decoded, _) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &explicit_row).unwrap();
                assert_eq!(decoded, adapter);
            } else {
                let implicit_row = rebuild(vec![array.clone().with_layout(None)]);
                assert!(matches!(
                    CudaKernelCustomCallAdapter::from_custom_call(&verified, &implicit_row),
                    Err(KernelCallError::Invalid { message })
                        if message == "CUDA output layout differs from its verified kernel",
                ));
            }

            let wrong_layout = rebuild(vec![array.clone().with_layout(Some(other.clone()))]);
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &wrong_layout),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA output layout differs from its verified kernel",
            ));

            let wrong_count = rebuild(vec![array.clone(), array]);
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &wrong_count),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA output layout count differs from its verified kernel",
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_rejects_corruption() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let operation = CustomCallOperation::new("ryft.test.ready", vec![])
            .with_attribute("ryft.cuda.metadata", "{}")
            .with_attribute("ryft.cuda.image", vec![1u8])
            .with_attribute("ryft.cuda.sha256", "corrupted");

        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation),
            Err(KernelCallError::Invalid { message }) if message == "CUDA payload digest mismatch",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_rejects_invalid_envelope() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        let original = adapter.custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer])).unwrap();
        let rejection =
            |operation: &CustomCallOperation| match CudaKernelCustomCallAdapter::from_custom_call(&verified, operation)
            {
                Err(KernelCallError::Invalid { message }) => message,
                result => panic!("expected an invalid envelope, got {result:?}"),
            };

        let missing = CustomCallOperation::new(original.target_name(), original.output_types().to_vec());
        assert_eq!(rejection(&missing), "missing CUDA attribute `ryft.cuda.metadata`");

        let mut unsupported = envelope(&original);
        unsupported.version = CudaKernelCustomCallAdapter::ENVELOPE_VERSION + 1;
        assert_eq!(
            rejection(&with_envelope(&original, &unsupported)),
            format!("unsupported CUDA custom call schema `{}`", unsupported.version),
        );

        let mut count = envelope(&original);
        count.argument_bindings.push(CudaKernelBufferBinding::Input(0));
        assert_eq!(
            rejection(&with_envelope(&original, &count)),
            "CUDA buffer binding count differs from its physical ABI",
        );

        let mut duplicate = envelope(&original);
        duplicate.argument_bindings.push(duplicate.argument_bindings[0]);
        duplicate.parameter_types.push(duplicate.parameter_types[0].clone());
        duplicate.parameters.push(CudaKernelParameterBinding::Array(1));
        assert_eq!(rejection(&with_envelope(&original, &duplicate)), "CUDA payload repeats a custom call buffer");

        let mut uncovered = envelope(&original);
        uncovered.argument_bindings[0] = CudaKernelBufferBinding::Input(0);
        assert_eq!(
            rejection(&with_envelope(&original, &uncovered)),
            "CUDA buffer bindings do not cover the declared signature",
        );

        let mut read_write_layout = envelope(&original);
        read_write_layout.parameter_types[0].1 = vec![2, 3];
        read_write_layout.input_layouts[0] = vec![1, 0];
        read_write_layout.output_layouts[0] = vec![0, 1];
        assert_eq!(
            rejection(&with_envelope(&original, &read_write_layout)),
            "CUDA read-write buffer binding has mismatched input and output layouts",
        );

        let mut out_of_order = envelope(&original);
        out_of_order.argument_bindings = vec![CudaKernelBufferBinding::Input(1), CudaKernelBufferBinding::Input(0)];
        out_of_order.parameter_types = vec![("i32".to_owned(), vec![]), ("i32".to_owned(), vec![])];
        out_of_order.input_layouts = vec![vec![], vec![]];
        out_of_order.output_layouts = vec![];
        out_of_order.input_count = 2;
        out_of_order.output_count = 0;
        out_of_order.parameters = vec![CudaKernelParameterBinding::Array(0), CudaKernelParameterBinding::Array(1)];
        assert_eq!(
            rejection(&with_envelope(&original, &out_of_order)),
            "CUDA buffer bindings must follow canonical parameter slot order",
        );

        let extra_cuda_attribute = original.clone().with_attribute("ryft.cuda.unexpected", "x");
        assert_eq!(rejection(&extra_cuda_attribute), "unknown CUDA attribute `ryft.cuda.unexpected`");

        let mut token = envelope(&original);
        token.assertions = true;
        assert_eq!(
            rejection(&with_envelope(&original, &token)),
            "CUDA layouts or buffer counts differ from the logical signature",
        );

        let mut row_major_input = envelope(&original);
        row_major_input.row_major_layouts = true;
        row_major_input.parameter_types[0].1 = vec![2, 3];
        row_major_input.input_layouts[0] = vec![0, 1];
        row_major_input.output_layouts[0] = vec![1, 0];
        assert_eq!(
            rejection(&with_envelope(&original, &row_major_input)),
            "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` input layouts",
        );

        let mut row_major_output = envelope(&original);
        row_major_output.row_major_layouts = true;
        row_major_output.parameter_types[0].1 = vec![2, 3];
        row_major_output.input_layouts[0] = vec![1, 0];
        row_major_output.output_layouts[0] = vec![0, 1];
        assert_eq!(
            rejection(&with_envelope(&original, &row_major_output)),
            "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` output layouts",
        );

        let mut input_rank = envelope(&original);
        input_rank.parameter_types[0].1 = vec![2];
        input_rank.output_layouts[0] = vec![0];
        assert_eq!(rejection(&with_envelope(&original, &input_rank)), "CUDA input layout rank differs from its shape");

        let mut output_rank = envelope(&original);
        output_rank.parameter_types[0].1 = vec![2];
        output_rank.input_layouts[0] = vec![0];
        assert_eq!(
            rejection(&with_envelope(&original, &output_rank)),
            "CUDA output layout rank differs from its shape",
        );

        let mut format = envelope(&original);
        format.format = "elf".to_owned();
        assert_eq!(rejection(&with_envelope(&original, &format)), "unsupported CUDA image format `elf`");

        let mut shape = envelope(&original);
        shape.parameter_types[0].1 = vec![0];
        shape.input_layouts[0] = vec![0];
        shape.output_layouts[0] = vec![0];
        assert_eq!(
            rejection(&with_envelope(&original, &shape)),
            "CUDA parameters require stored FFI buffers with non-zero extents",
        );

        let mut non_canonical = envelope(&original);
        non_canonical.parameter_types[0].0 = "s32".to_owned();
        assert_eq!(rejection(&with_envelope(&original, &non_canonical)), "CUDA buffer element type is not canonical");

        let mut element = envelope(&original);
        element.parameter_types[0].0 = "f6e2m3fn".to_owned();
        assert_eq!(rejection(&with_envelope(&original, &element)), "invalid XLA FFI data type `f6e2m3fn`");

        let mut buffer = envelope(&original);
        buffer.argument_bindings[0] = CudaKernelBufferBinding::ReadWrite { input: 0, output: 1 };
        assert_eq!(
            rejection(&with_envelope(&original, &buffer)),
            "CUDA payload references a missing custom call buffer",
        );

        let mut metadata = envelope(&original);
        let unchanged = with_envelope(&original, &metadata);
        assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &unchanged).unwrap().0, adapter);
        metadata.parameter_types[0].0 = "f32".to_owned();
        assert_eq!(
            rejection(&with_envelope(&original, &metadata)),
            "CUDA custom call signature differs from its verified kernel",
        );
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_with_row_major_layouts() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let original = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        let adapter = original.clone().with_row_major_layouts(true);
        assert!(adapter.row_major_layouts());
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let (decoded, _) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
        assert_eq!(decoded, adapter);
        assert_eq!(adapter.with_row_major_layouts(false), original);

        // The layout contract applies to custom CUDA targets as well as the built-in target.
        let (metadata, image, digest) = printed_payload(&operation);
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.into());
        let output = builder.add_instruction(operation, vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let lowered = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda"))).unwrap();
        let (module, _, _) = lowered.into_parts();
        let wire = format!(
            r#"ryft.cuda.image = "{image}", ryft.cuda.metadata = "{metadata}", ryft.cuda.sha256 = "{digest}""#,
        );
        assert_eq!(module, scalar_call_module("ryft.test.ready", &wire));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_with_assertions() {
        let definition = checked_definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]).with_assertions(true);
        assert!(adapter.assertions());
        let custom_call = KernelCustomCall::from_output(&verified, b"checked index", &artifact, &adapter).unwrap();
        assert_eq!(custom_call.operation().effect_class(), Some(EffectClass::OrderedAssertion));
        let (decoded, _) = CudaKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap();
        assert_eq!(decoded, adapter);

        let without_assertions = adapter.with_assertions(false);
        assert!(!without_assertions.assertions());
        assert!(matches!(
            without_assertions.custom_call(&verified, &artifact),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"checked index", &artifact, &without_assertions),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_with_assertions_rejects_extra_effect() {
        let pure = definition();
        let verified = pure.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]).with_assertions(true);
        assert!(matches!(
            adapter.custom_call(&verified, &artifact),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"identity", &artifact, &adapter),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));

        // The checked version has the same arrays and aliases. An unannotated call must still match the effects of the
        // supplied definition when decoded.
        let checked = checked_definition();
        let operation = adapter.custom_call(&checked.verify().unwrap(), &artifact).unwrap();
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_target_name() {
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.custom", [0]);
        assert_eq!(adapter.target_name(), "ryft.test.custom");

        let definition = definition();
        let verified = definition.verify().unwrap();
        let output = artifact([CudaKernelParameterType::DevicePointer]);
        for invalid_target in ["", "ryft.test\0bad"] {
            assert!(matches!(
                CudaKernelCustomCallAdapter::new(invalid_target, [0]).custom_call(&verified, &output),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA custom call target name must be non-empty and must not contain a NUL byte",
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_parameters() {
        let bindings = [CudaKernelParameterBinding::Array(0), CudaKernelParameterBinding::from(7i32)];
        let adapter = CudaKernelCustomCallAdapter::from_parameters("ryft.test.custom", &bindings);
        assert_eq!(adapter.parameters(), &bindings);
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_row_major_layouts() {
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.custom", [0]);
        assert!(!adapter.row_major_layouts());
        assert!(adapter.with_row_major_layouts(true).row_major_layouts());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_assertions() {
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.custom", [0]);
        assert!(!adapter.assertions());
        assert!(adapter.with_assertions(true).assertions());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_argument_bindings() {
        let definition = mixed_definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [2, 0, 1]);
        assert_eq!(
            adapter.argument_bindings(&verified).unwrap(),
            vec![
                CudaKernelBufferBinding::ReadWrite { input: 0, output: 0 },
                CudaKernelBufferBinding::Input(1),
                CudaKernelBufferBinding::Output(1),
            ],
        );

        let duplicate = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0, 0, 1]);
        assert!(matches!(
            duplicate.argument_bindings(&verified),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA parameter mapping must name every logical array at least once",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_configuration_key() {
        let base = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        let base_key = KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&base).unwrap();
        assert_eq!(
            base_key,
            serde_json::to_vec(&(
                CudaKernelCustomCallAdapter::CONFIGURATION_KEY_VERSION,
                "binary image and effective input and output layouts",
                "ryft.test.ready",
                &[CudaKernelParameterBinding::Array(0)],
                false,
                false,
            ))
            .unwrap(),
        );

        let other = CudaKernelCustomCallAdapter::new("ryft.test.other", [0]);
        let row_major = base.clone().with_row_major_layouts(true);
        let assertions = base.with_assertions(true);
        assert_ne!(base_key, KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&other).unwrap());
        assert_ne!(base_key, KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&row_major).unwrap());
        assert_ne!(base_key, KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&assertions).unwrap());

        let nan_a = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready",
            [
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::Scalar(CudaScalarValue::F32(f32::from_bits(0x7fc0_0001))),
            ],
        );

        let nan_b = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready",
            [
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::Scalar(CudaScalarValue::F32(f32::from_bits(0x7fc0_0002))),
            ],
        );

        assert_ne!(
            KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&nan_a).unwrap(),
            KernelCustomCallAdapter::<CudaKernelArtifact>::configuration_key(&nan_b).unwrap(),
        );
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        let custom_call = KernelCustomCall::from_output(&verified, b"identity", &artifact, &adapter).unwrap();
        let (metadata, image, digest) = printed_payload(custom_call.operation());

        // Keep the wire bytes and adapter identity pinned together. Revisit PAYLOAD_SCHEMA if the metadata changes.
        assert_eq!(digest, "8f7b6870b7cc8538f15ce37da6e7cfb71ac2c0700cd4c9cb02b906c5bc81c99a");
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = "3e940bb7e0269a9f6a982c4f9a79bdff29738b16cf745541ab0fb5ed119597af";

        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.into());
        let output = builder.add_instruction(custom_call.operation().clone(), vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let lowered = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda"))).unwrap();
        let (module, boundary_mapping, requirements) = lowered.into_parts();
        let wire = format!(
            r#"ryft.cuda.image = "{image}", ryft.cuda.metadata = "{metadata}", ryft.cuda.sha256 = "{digest}""#,
        );
        let identity = format!(
            r#"ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = {KERNEL_KEY_VERSION} : i64, "#,
        );
        let wire = format!(r#"{wire}, {identity}ryft.kernel.semantic = "{semantic}""#);
        assert_eq!(module, scalar_call_module("ryft.kernel.cuda", &wire));
        assert_eq!(requirements.as_ref(), &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)]);
        assert!(!boundary_mapping.has_effects());
        assert!(!boundary_mapping.requires_assertion_handler());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_rejects_effects() {
        let output = artifact([CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);

        for (effect, expected) in [
            (EffectClass::OrderedIo, "CUDA custom call adapter does not support `ordered_io` effects"),
            (EffectClass::DeviceOrderedIo, "CUDA custom call adapter does not support `device_ordered_io` effects"),
            (EffectClass::UnorderedIo, "CUDA custom call adapter does not support `unordered_io` effects"),
            (EffectClass::OrderedState, "CUDA custom call adapter does not support explicit ordered state"),
        ] {
            let logical = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, KernelOperation>::new();
            builder.add_input(logical.parameters()[0].body_type());
            builder
                .add_instruction(
                    ArrayOperation::<CoreArray>::CustomCall(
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
            assert!(matches!(
                adapter.custom_call(&verified, &output),
                Err(KernelCallError::Invalid { message }) if message == expected,
            ));
        }

        // Boundary assertions must also be rejected unless `with_assertions(true)` is enabled.
        let coordinate = MappingExpression::GridCoordinate(0);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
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
            adapter.custom_call(&verified, &output),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        assert_eq!(
            adapter.with_assertions(true).custom_call(&verified, &output).unwrap().effect_class(),
            Some(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_buffer_types() {
        let boolean_declaration =
            KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                .unwrap();
        let boolean_call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![boolean_declaration]).unwrap();
        let boolean_definition: KernelDefinition = KernelDefinition::trace(boolean_call, |_| Ok(())).unwrap();
        let boolean_verified = boolean_definition.verify().unwrap();
        let boolean_operation = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0])
            .custom_call(&boolean_verified, &artifact([CudaKernelParameterType::DevicePointer]))
            .unwrap();
        assert_eq!(envelope(&boolean_operation).parameter_types, vec![("pred".to_owned(), vec![])]);

        for (array, message) in [
            (ArrayType::scalar(DataType::I1), "CUDA custom call adapter does not support `i1` array buffers"),
            (ArrayType::scalar(DataType::U1), "CUDA custom call adapter does not support `u1` array buffers"),
            (ArrayType::scalar(DataType::F6E2M3FN), "CUDA FFI cannot represent element type `f6e2m3fn`"),
            (ArrayType::new_static(DataType::I32, [0]), "CUDA pointer arguments require non-empty arrays"),
        ] {
            let declaration = KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap();

            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![declaration]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
            let verified = definition.verify().unwrap();
            let artifact = artifact([CudaKernelParameterType::DevicePointer]);
            let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);

            assert!(matches!(
                adapter.custom_call(&verified, &artifact),
                Err(KernelCallError::Invalid { message: actual }) if actual == message,
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_rejects_host_memory() {
        let template = definition();
        let parameter = KernelParameter::new(
            ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true }),
            KernelParameterAccess::ReadWrite,
            template.operation().parameters()[0].mapping().clone(),
        )
        .unwrap();

        let operation = KernelCallOperation::new(template.operation().grid().clone(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();

        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        assert!(matches!(
            adapter.custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer])),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA pointer arguments require stored device arrays",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_rejects_physical_mapping() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let pointer = artifact([CudaKernelParameterType::DevicePointer]);
        let invalid = CudaKernelCustomCallAdapter::new("ryft.test.ready", [1]);
        assert!(matches!(
            invalid.custom_call(&verified, &pointer),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA parameter mapping names array 1, but the kernel has 1",
        ));

        let scalar = artifact([CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready", [0]);
        assert!(matches!(
            adapter.custom_call(&verified, &scalar),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA artifact ABI does not match the declared parameter mapping",
        ));

        // A tensor map has to describe the array that it is bound to.
        let map = artifact([CudaKernelParameterType::TensorMap]);
        let layout = CudaTensorMapLayout::new(CudaScalarType::I32, [4], [], [4]);
        let adapter = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready",
            [CudaKernelParameterBinding::TensorMap { array: 0, layout }],
        );
        assert!(matches!(
            adapter.custom_call(&verified, &map),
            Err(KernelCallError::Platform(error)) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::InvalidArgument { message, .. })
                    if message == "a CUDA tensor map of rank 1 cannot describe an array of rank 0",
            ),
        ));
    }

    #[test]
    fn test_runtime_provider() {
        // SAFETY: This test only inspects the provider identifier and registers it in an extension set without
        // executing code.
        let provider = unsafe { runtime_provider() };
        assert_eq!(provider.identifier(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        assert!(extensions.identifiers().any(|identifier| identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_runtime_provider_with_cache_limits() {
        let client = Platform::Cpu.client(None).unwrap();
        let limits = CudaKernelCacheLimits::new(8, 4096).unwrap();

        // SAFETY: The CPU client rejects CUDA initialization before loading a driver.
        let provider = unsafe { runtime_provider_with_cache_limits(limits) };
        let requirement = RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedPlatform { identifier, platform }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET && platform == "cpu",
        ));

        let unsupported = RuntimeRequirement::new(requirement.identifier(), requirement.abi_version() + 1).unwrap();
        assert!(matches!(
            provider.initialize(client, &unsupported),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET && version == unsupported.abi_version(),
        ));
    }

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    #[test]
    fn test_runtime_provider_cuda_kernel_execution_and_persistence() -> Result<(), XlaError> {
        /// Verifies that XLA instantiated the call site and preserved its artifact across execution.
        unsafe extern "C" fn require_instantiated_site(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: PJRT owns the frame and the image state was installed by the production instantiate callback.
            unsafe {
                FfiHandler::dispatch(raw, CUDA_CALL_SITE_TYPE_ID, |frame| {
                    if frame.stage() == FfiExecutionStage::Execution {
                        let context = frame.context()?;
                        let site = CudaCallSite::instantiated(&context)?.ok_or_else(|| {
                            FfiError::failed_precondition("CUDA plugin did not instantiate the call site")
                        })?;

                        if site.artifact.symbol() != "increment" {
                            return Err(FfiError::internal("CUDA plugin returned another call site's artifact"));
                        }

                        // The result aliases the initialized input, and this probe only inspects immutable metadata.
                        return site.envelope.validate_frame(frame);
                    }
                    Ok(())
                })
            }
        }

        /// Precompiled PTX artifact fixture admitted only for the exact verified scalar increment body.
        struct IncrementCompiler {
            /// Precompiled PTX increment artifact returned by compilation.
            artifact: CudaKernelArtifact,

            /// Expected portable semantic key of the scalar increment body.
            semantic: String,
        }

        /// PTX fixture target requiring the actual CUDA platform, FFI ABI, and supported device architecture.
        struct IncrementTarget;

        impl KernelTarget for IncrementTarget {
            fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
                let supported_devices = !facts.devices().is_empty()
                    && facts.devices().iter().all(|device| match device.attributes().get("compute_capability") {
                        Some(PjrtValue::String(capability)) => {
                            capability.parse::<CudaComputeCapability>().is_ok_and(|value| value.major() >= 8)
                        }
                        _ => false,
                    });

                if !facts.platform_name().eq_ignore_ascii_case("cuda")
                    || !facts.has_ffi_extension()
                    || facts.pjrt_version().major != PJRT_VERSION.major
                    || facts.pjrt_version().minor < PJRT_VERSION.minor
                    || !supported_devices
                {
                    return Err(KernelCallError::Invalid {
                        message:
                            "increment fixture requires CUDA compute capability 8.0 or newer and compatible PJRT FFI"
                                .to_owned(),
                    });
                }

                Ok(())
            }
        }

        impl KernelCompilerConfiguration for IncrementCompiler {
            type Target = IncrementTarget;
            type Options = ();
            type Error = Infallible;

            fn configuration_key(
                &self,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);
                let mut key = b"increment-fixture-v1;compute_80;pointer-abi-v1;grid1;block1;shared0".to_vec();
                key.extend_from_slice(self.artifact.bytes());
                Ok(key)
            }
        }

        impl KernelCompiler for IncrementCompiler {
            type Output = CudaKernelArtifact;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);

                if kernel.definition().semantic_key().unwrap() != self.semantic {
                    return Err(KernelCompilationError::Incompatible {
                        message: "increment fixture body changed".to_owned(),
                    });
                }
                Ok(())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<CudaKernelArtifact, KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                Ok(self.artifact.clone())
            }
        }

        let Some((_, client)) = cuda_client()? else {
            return Ok(());
        };
        let device = client.addressable_devices()?.into_iter().next().unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?,
            vec![Device::from_pjrt(device)?],
        )?;

        // Sessions execute the custom calls only when their runtime extensions include the CUDA kernel runtime.
        let session = |limits| {
            // SAFETY: The sessions execute only the scalar increment below and its local reload. All submissions use
            // buffers owned by PJRT and no session captures graphs on the shared context.
            let provider = unsafe { runtime_provider_with_cache_limits(limits) };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
            Session::builder().client(client).runtime_extensions(extensions).build().unwrap()
        };

        let producer = session(CudaKernelCacheLimits::default());
        let definition: KernelDefinition =
            KernelDefinition::trace(definition().operation().clone(), |(references, _)| {
                let value = ProjectedValue::new(references[0].read()?, ArrayType::scalar(DataType::I32));
                references[0].write(value.add(&value.one_like()?)?.value())?;
                Ok(())
            })
            .unwrap();

        // The observable scalar increment must execute through the handler. Keeping inputs live verifies that XLA
        // preserves functional array semantics while supplying an initialized aliased writable result.
        let ptx = indoc! {b"
            .version 7.0
            .target sm_80
            .address_size 64
            .visible .entry increment(.param .u64 data) {
                .reg .b64 pointer;
                .reg .b32 value;
                ld.param.u64 pointer, [data];
                ld.global.u32 value, [pointer];
                add.u32 value, value, 1;
                st.global.u32 [pointer], value;
                ret;
            }
        "};

        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            ptx.to_vec(),
            "increment",
            "compute_80",
            CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
            CudaKernelAbi::new("ryft.kernel.pointer", 1, vec![CudaKernelParameterType::DevicePointer]).unwrap(),
        )
        .unwrap();

        let verified = definition.verify().unwrap();
        let raw = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0])
            .custom_call(&verified, &artifact)
            .unwrap();

        let compiler = KernelCompilerBinding::new(
            IncrementCompiler { artifact: artifact.clone(), semantic: definition.semantic_key().unwrap() },
            IncrementTarget,
            (),
            KernelSchedule::default(),
            CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]),
            1,
        )
        .unwrap();

        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                Ok(inputs[0].context().call_kernel(&definition, &inputs)?)
            },
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(compiler),
        )
        .unwrap();

        let lowered = staged.lower(&producer).unwrap();
        let invocation = lowered.lowered_program().invocation();
        let requirements = [RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)];
        assert_eq!(invocation.runtime_requirements(), &requirements);
        assert!(!invocation.boundary_mapping().has_effects());

        let compiled = lowered.compile(&producer).unwrap();
        let input =
            Array::from_host_buffer(&producer, ArrayType::scalar(DataType::I32), None, None, 42i32.to_ne_bytes())
                .unwrap();

        // A stateless plugin still exercises the full increment, persistence, and teardown checks below.
        let probe_target = "ryft.test.cuda.instantiated";
        if CudaCallSite::register_staged(client, probe_target, require_instantiated_site)? {
            let probe_call = CudaKernelCustomCallAdapter::new(probe_target, [0]).custom_call(&verified, &artifact)?;
            let probe = StagedFunction::<Session, Type, Type>::stage(
                move |_, _, input| Ok(CustomCall::custom_call(&probe_call, [&input])?.remove(0)),
                vec![],
                Type::Array(ArrayType::scalar(DataType::I32)),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .lower(&producer)?
            .compile(&producer)?;
            let Value::Array(probe_output) = probe.executable().execute(&producer, Value::Array(input.clone()))? else {
                panic!("expected a scalar array")
            };
            assert_eq!(probe_output.copy_to_host()?.elements::<i32>()?, vec![42]);
            eprintln!("CUDA plugin executed the staged handler with instantiated call site state");
        } else {
            eprintln!("CUDA plugin uses the stateless handler");
        }

        let outputs = compiled.executable().execute(&producer, vec![Value::Array(input.clone())]).unwrap();
        let bytes = producer.serialize_program(compiled.program()).unwrap().unwrap();

        // Native registration is shared by both sessions. An annotated program still requires this session's own
        // provider before a native executable can load, including when the executable was previously serialized.
        let unprivileged = Session::builder().client(client).build()?;
        assert!(matches!(
            lowered.compile(&unprivileged),
            Err(XlaError::Runtime(RuntimeError::MissingProvider { identifier }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET,
        ));
        assert!(matches!(
            unprivileged.deserialize_program(lowered.lowered_program(), &bytes),
            Err(XlaError::Runtime(RuntimeError::MissingProvider { identifier }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET,
        ));

        // Limit the provider to eight bytes. A restored executable must respect its new session's cache budget.
        let expected = format!(
            "CUDA kernel artifact contains {} bytes, exceeding the per-context/device cache budget of 8 bytes",
            artifact.image().len(),
        );

        let limited = session(CudaKernelCacheLimits::new(1, 8)?);
        let program = limited.deserialize_program(lowered.lowered_program(), &bytes)?.unwrap();
        let executable = compiled.executable().with_compiled_program(Arc::new(program));
        let result = executable.execute(&limited, vec![Value::Array(input.clone())]).and_then(|outputs| {
            let Value::Array(output) = &outputs[0] else { panic!("expected a scalar array") };
            output.block_until_ready()
        });
        assert!(
            matches!(&result, Err(XlaError::Pjrt(PjrtError::Unavailable { message, .. })) if message == &expected),
            "{result:?}",
        );

        let restored_session = session(CudaKernelCacheLimits::default());
        let restored = restored_session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().runtime_requirements(), &requirements);
        let restored = compiled.executable().with_compiled_program(Arc::new(restored));

        let restored_outputs = restored.execute(&restored_session, vec![outputs[0].clone()]).unwrap();
        for (value, expected) in [(&Value::Array(input.clone()), 42), (&outputs[0], 43), (&restored_outputs[0], 44)] {
            let Value::Array(array) = value else { panic!("expected an array output") };
            assert_eq!(array.copy_to_host().unwrap().elements::<i32>().unwrap(), vec![expected]);
        }
        drop(outputs);
        drop(restored_outputs);

        // Both sessions retain their native launchers until the final queued execution completes, even though neither
        // this call's outputs nor the session's public handles are retained by the caller.
        drop(compiled.executable().execute(&producer, vec![Value::Array(input.clone())]).unwrap());
        drop(restored.execute(&restored_session, vec![Value::Array(input.clone())]).unwrap());
        check_missing_cuda_runtime(&unprivileged, &raw, &input)?;
        drop(input);
        drop(restored_session);
        drop(producer);
        Ok(())
    }

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    #[test]
    #[ignore = "requires `RYFT_TEST_EXECUTION_PLATFORM` and a CUDA device with compute capability 9.0 or newer"]
    fn test_runtime_provider_cuda_kernel_execution_tensor_map_and_cluster() -> Result<(), XlaError> {
        // Each of the two blocks in the cluster loads its half of the matrix through the tensor map. It then increments
        // the half that its peer loaded and stores the result through the address of the same matrix.
        let source = indoc! {b"
            .version 8.0
            .target sm_90
            .address_size 64
            .visible .entry increment_matrix(.param .align 64 .b8 map[128], .param .u64 matrix)
            .reqnctapercluster 2 {
                .shared .align 128 .b8 tile[64];
                .shared .align 8 .b8 barrier[8];
                .reg .u64 descriptor, source, target, offset, state;
                .reg .u32 value, block, peer, row, column, count;
                .reg .pred ready, more;
                mov.u32 block, %cluster_ctarank;
                xor.b32 peer, block, 1;
                mov.b64 descriptor, map;
                cvta.param.u64 descriptor, descriptor;
                mbarrier.init.shared::cta.b64 [barrier], 1;
                fence.proxy.async.shared::cta;
                mbarrier.arrive.expect_tx.shared::cta.b64 state, [barrier], 64;
                mul.lo.u32 row, block, 4;
                mov.u32 column, 0;
                cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
                    [tile], [descriptor, {column, row}], [barrier];
            wait:
                mbarrier.try_wait.parity.shared::cta.b64 ready, [barrier], 0;
                @!ready bra wait;
                barrier.cluster.arrive.release.aligned;
                barrier.cluster.wait.acquire.aligned;
                mov.u64 source, tile;
                mapa.shared::cluster.u64 source, source, peer;
                ld.param.u64 target, [matrix];
                mul.wide.u32 offset, peer, 64;
                add.u64 target, target, offset;
                mov.u32 count, 0;
            next:
                ld.shared::cluster.u32 value, [source];
                add.u32 value, value, 1;
                st.global.u32 [target], value;
                add.u64 source, source, 4;
                add.u64 target, target, 4;
                add.u32 count, count, 1;
                setp.lt.u32 more, count, 16;
                @more bra next;
                barrier.cluster.arrive.release.aligned;
                barrier.cluster.wait.acquire.aligned;
                ret;
            }
        "};
        let bindings = matrix_bindings();
        let parameters = bindings.iter().map(CudaKernelParameterBinding::r#type).collect::<Vec<_>>();
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            source.to_vec(),
            "increment_matrix",
            "compute_90",
            CudaKernelLaunchDimensions::from_1d(2, 1)?,
            CudaKernelAbi::new("ryft.kernel.tensor_map", 1, parameters)?,
        )?
        .with_cluster([2, 1, 1])?;

        let definition: KernelDefinition =
            KernelDefinition::trace(matrix_definition().operation().clone(), |(references, _)| {
                let value = references[0].read()?;
                let value = ProjectedValue::new(value, ArrayType::new_static(DataType::I32, [8, 4]));
                references[0].write(value.add(&value.one_like()?)?.value())
            })
            .unwrap();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, bindings);

        let (_, client) = cuda_client()?.unwrap();
        let session = || {
            // SAFETY: The sessions only execute the kernel above with buffers owned by PJRT and never capture graphs.
            let provider = unsafe { runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider)?;
            Session::builder().client(client).runtime_extensions(extensions).build()
        };
        let stage = |session: &Session, artifact: &CudaKernelArtifact| -> Result<_, XlaError> {
            let call = adapter.custom_call(&verified, artifact)?;
            let r#type = Type::Array(ArrayType::new_static(DataType::I32, [8, 4]));
            StagedFunction::<Session, Type, Type>::stage(
                move |_, _, input| Ok(CustomCall::custom_call(&call, [&input])?.remove(0)),
                vec![],
                r#type,
                CompilationOptions::new(session.mesh([])?),
            )
            .unwrap()
            .lower(session)
        };

        let producer = session()?;
        let inputs = [0, 100].map(|offset| {
            let values = std::array::from_fn::<_, 32, _>(|index| offset + index as i32);
            CoreArray::from_elements(ArrayType::new_static(DataType::I32, [8, 4]), &values).unwrap()
        });
        let arguments = inputs
            .iter()
            .map(|input| {
                let r#type = input.r#type().into_owned();
                Array::from_host_buffer(&producer, r#type, None, None, input.storage_bytes()).map(Value::Array)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let expected = inputs.each_ref().map(|input| definition.interpret(vec![input.clone()], 1).unwrap().remove(0));

        // All outputs stay alive together, so every execution has different buffers and needs its own tensor map.
        let lowered = stage(&producer, &artifact)?;
        let compiled = lowered.compile(&producer)?;
        let bytes = producer.serialize_program(compiled.program())?.unwrap();
        let consumer = session()?;
        let restored = consumer.deserialize_program(lowered.lowered_program(), &bytes)?.unwrap();
        let restored = compiled.executable().with_compiled_program(Arc::new(restored));
        let outputs = arguments
            .iter()
            .map(|argument| compiled.executable().execute(&producer, argument.clone()))
            .chain(arguments.iter().map(|argument| restored.execute(&consumer, argument.clone())))
            .collect::<Result<Vec<_>, _>>()?;
        for (output, expected) in outputs.iter().zip(expected.iter().cycle()) {
            assert_eq!(&output.as_array().unwrap().copy_to_host()?, expected);
        }

        // Submitting the artifact from the call directly has the same effect on the same values.
        let call = adapter.custom_call(&verified, &artifact)?;
        let (_, direct) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &call)?;
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0)?;
        let matrix = context.allocate(&std::array::from_fn::<_, 32, _>(|index| index as u32));
        let CudaKernelParameterBinding::TensorMap { layout, .. } = &adapter.parameters()[0] else { unreachable!() };
        let map = launcher.encode_tensor_map(matrix, layout)?;
        let launch = CudaKernelLaunch::new(context.stream(), [map.into(), matrix.into()]);
        assert_eq!(unsafe { launcher.launch(&direct, &launch) }, Ok(()));
        assert_eq!(context.read_array::<32>(matrix).map(|value| value as i32).to_vec(), expected[0].elements::<i32>()?);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        drop(context);

        // A declaration that contradicts the image has to survive the custom call and fail the launch.
        let mismatched = stage(&producer, &artifact.with_cluster([1; 3])?)?.compile(&producer)?;
        let result = mismatched
            .executable()
            .execute(&producer, arguments[0].clone())
            .and_then(|output| output.as_array().unwrap().block_until_ready());
        assert!(
            matches!(
                result,
                Err(XlaError::Pjrt(PjrtError::InvalidArgument { ref message, .. })) if message.contains(
                    "CUDA kernel `increment_matrix` declares a cluster of [1, 1, 1] blocks, but its loaded function \
                     requires [2, 1, 1]",
                ),
            ),
            "{result:?}",
        );
        Ok(())
    }

    #[cfg(all(feature = "ptx", any(feature = "cuda-12", feature = "cuda-13")))]
    #[test]
    #[ignore = "requires `RYFT_TEST_EXECUTION_PLATFORM`, `ptxas` and two B200s"]
    fn test_runtime_provider_cuda_kernel_execution_ptx_program() -> Result<(), XlaError> {
        // Each block adds up one row with one warp. The grid therefore depends on the number of rows, and the program,
        // which has one load for every 32 elements of a row, on the number of columns.
        let sum_rows = |[rows, columns]: [usize; 2]| {
            let mut signature = KernelSignature::new("sum_rows");
            let matrix = signature.pointer::<i32>("matrix", 4);
            let sums = signature.pointer::<i32>("sums", 4);
            let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
                let row = k.special(SpecialRegister::BlockIndex(Axis::X));
                let thread = k.special(SpecialRegister::WarpThreadIndex);
                let elements = k.parameter(matrix).offset(row * columns as u32 + thread);
                let chunks = (0..columns as u32 / 32).map(|chunk| elements.offset(chunk * 32).load());
                let sum = chunks.reduce(|sum, chunk| sum + chunk).unwrap().reduce(WarpReduction::Add);
                k.when(thread.equal(0), || k.parameter(sums).offset(row).store(sum));
                Ok(())
            });
            let program = program.unwrap().verify(Target::Sm100a).unwrap();
            let kernel = Assembler::from_env().assemble(&program, [rows as u32, 1, 1]).unwrap();

            let matrix = ArrayType::new_static(DataType::I32, [rows, columns]);
            let sums = ArrayType::new_static(DataType::I32, [rows]);
            let parameters = vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(sums, KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let value = ProjectedValue::new(references[0].read()?, matrix.clone());
                references[1].write(value.sum(&[1])?.value())
            })
            .unwrap();
            let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0, 1]);
            let call = adapter.custom_call(&definition.verify().unwrap(), kernel.artifact()).unwrap();
            (definition, call)
        };
        let shapes = [[3, 64], [5, 32]];
        let kernels = shapes.map(sum_rows);

        // Both devices share the session and therefore its launcher, which has to load each image into each context.
        let (_, client) = cuda_client()?.unwrap();
        // SAFETY: The session only executes the kernels above with buffers owned by PJRT and never captures graphs.
        let provider = unsafe { runtime_provider() };
        let extensions = RuntimeExtensions::new().with_provider(provider)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        let mut results = Vec::new();
        for (index, device) in client.addressable_devices()?.iter().take(2).enumerate() {
            let mesh = DeviceMesh::new(LogicalMesh::new(vec![])?, vec![Device::from_pjrt(device)?])?;
            let inputs = shapes.map(|shape| {
                let values = (0..shape[0] * shape[1]).map(|element| (element * element + index) as i32);
                let r#type = ArrayType::new_static(DataType::I32, shape);
                CoreArray::from_elements(r#type, &values.collect::<Vec<_>>()).unwrap()
            });

            // One program calls the kernel for both shapes.
            let calls = kernels.each_ref().map(|(_, call)| call.clone());
            let compiled = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                move |_, _, arguments| {
                    let calls = calls.iter().zip(&arguments);
                    let results = calls.map(|(call, argument)| CustomCall::custom_call(call, [argument]));
                    Ok(results.collect::<Result<Vec<_>, _>>()?.concat())
                },
                vec![],
                inputs.iter().map(|input| Type::Array(input.r#type().into_owned())).collect(),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .lower(&session)?
            .compile(&session)?;
            let arguments = inputs
                .iter()
                .map(|input| {
                    let (r#type, bytes) = (input.r#type().into_owned(), input.storage_bytes());
                    Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes).map(Value::Array)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = compiled.executable().execute(&session, arguments)?;
            results.push((inputs, outputs));
        }

        assert_eq!(results.len(), 2);
        for (inputs, outputs) in results {
            for (((definition, _), input), output) in kernels.iter().zip(inputs).zip(outputs) {
                let expected = definition.interpret(vec![input], 1).unwrap().remove(0);
                assert_eq!(output.as_array().unwrap().copy_to_host()?, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn test_cuda_envelope_decode_rejects_invalid_buffer_metadata() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let mut metadata = serde_json::to_value(envelope(&operation)).unwrap();

        let decode = |metadata: &JsonValue| {
            let metadata = serde_json::to_vec(metadata).unwrap();
            let digest = CudaEnvelope::digest(&metadata, artifact.bytes());
            CudaEnvelope::decode(&metadata, artifact.bytes(), digest.as_bytes())
        };

        assert_eq!(decode(&metadata).unwrap().artifact, artifact);

        let mut missing = metadata.clone();
        assert_eq!(missing.as_object_mut().unwrap().remove("snapshot_inputs"), Some(JsonValue::Bool(false)));
        assert!(matches!(decode(&missing), Err(KernelCallError::Payload(error)) if error.is_data()));

        // Unconstrained pointers keep the original representation. Explicit requirements must be powers of two.
        assert_eq!(metadata.get("pointer_alignment"), None);
        let mut invalid = metadata.clone();
        invalid["pointer_alignment"] = 12.into();
        assert!(matches!(
            decode(&invalid),
            Err(KernelCallError::Platform(error)) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::InvalidArgument { message, .. })
                    if message == "CUDA pointer alignment must be a power of two, got 12",
            ),
        ));

        assert_eq!(metadata.get("cluster"), None);
        let mut invalid = metadata.clone();
        invalid["cluster"] = json!([2, 0, 1]);
        assert!(matches!(
            decode(&invalid),
            Err(KernelCallError::Platform(error)) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::InvalidArgument { message, .. }) if message == "CUDA cluster dimensions must be non-zero",
            ),
        ));

        let mut extra = metadata.clone();
        extra["argument_bindings"][0]["ReadWrite"]["unexpected"] = true.into();
        assert!(matches!(decode(&extra), Err(KernelCallError::Payload(error)) if error.is_data()));

        for name in ["i1", "u1"] {
            metadata["parameter_types"][0][0] = name.into();
            assert!(matches!(
                decode(&metadata),
                Err(KernelCallError::Invalid { message })
                    if message == format!("CUDA custom call adapter does not support `{name}` array buffers"),
            ));
        }
    }

    #[test]
    fn test_cuda_envelope_decode_rejects_invalid_tensor_maps() {
        let definition = matrix_definition();
        let verified = definition.verify().unwrap();
        let artifact = artifact([CudaKernelParameterType::TensorMap, CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, matrix_bindings());
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let metadata = serde_json::to_value(envelope(&operation)).unwrap();

        let decode = |metadata: &JsonValue| {
            let metadata = serde_json::to_vec(metadata).unwrap();
            let digest = CudaEnvelope::digest(&metadata, artifact.bytes());
            CudaEnvelope::decode(&metadata, artifact.bytes(), digest.as_bytes()).map(|site| site.artifact)
        };
        assert_eq!(decode(&metadata).unwrap(), artifact);

        // A layout must be valid and stay inside the array that the same metadata declares.
        for (field, value, expected) in [
            (
                "tile",
                json!([3, 4]),
                "the innermost dimension of a CUDA tensor map tile must span a multiple of 16 bytes, got 12",
            ),
            (
                "element_type",
                json!("F32"),
                "a CUDA tensor map of `f32` elements cannot describe an array of `i32` elements",
            ),
            ("dimensions", json!([4, 9]), "a CUDA tensor map covers 144 bytes, exceeding the 128 bytes of its array"),
            ("strides", json!([32]), "a CUDA tensor map covers 240 bytes, exceeding the 128 bytes of its array"),
        ] {
            let mut invalid = metadata.clone();
            invalid["parameters"][0]["TensorMap"]["layout"][field] = value;
            assert_eq!(decode(&invalid).unwrap_err().to_string(), expected);
        }

        let mut missing = metadata;
        missing["parameters"][0]["TensorMap"]["array"] = 1.into();
        assert!(matches!(
            decode(&missing),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA parameter mapping names array 1, but the kernel has 1",
        ));
    }

    #[test]
    fn test_cuda_envelope_large_image_and_transport_limits() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        let small = artifact([CudaKernelParameterType::DevicePointer]);
        let valid_envelope = envelope(&adapter.custom_call(&verified, &small).unwrap());

        let mut oversized = valid_envelope;
        oversized.symbol = "\"".repeat(CudaEnvelope::MAXIMUM_METADATA_BYTES / 2);
        assert!(matches!(
            oversized.attach(CustomCallOperation::new("test", vec![]), &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call metadata exceeds 1 MiB",
        ));

        let cubin = test_artifact(vec![CudaKernelParameterType::DevicePointer]);
        let operation = adapter.custom_call(&verified, &cubin).unwrap();
        assert!(matches!(
            operation.attributes().iter().find(|(name, _)| name == "ryft.cuda.image"),
            Some((_, CustomCallAttribute::Bytes(bytes))) if bytes.as_slice() == cubin.bytes(),
        ));

        let image = vec![0; CudaEnvelope::MAXIMUM_IMAGE_BYTES + 1];
        let metadata = vec![0; CudaEnvelope::MAXIMUM_METADATA_BYTES + 1];
        assert!(matches!(
            envelope(&operation).attach(CustomCallOperation::new("test", vec![]), &image),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call image exceeds 64 MiB",
        ));

        assert_eq!(CudaEnvelope::validate_size(&metadata[1..], &image[1..]), Ok(()));
        assert!(matches!(
            CudaEnvelope::decode(&metadata, &[], &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call metadata exceeds 1 MiB",
        ));
        assert!(matches!(
            CudaEnvelope::decode(&[], &image, &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call image exceeds 64 MiB",
        ));
    }

    #[test]
    fn test_cuda_envelope_validate_frame() {
        let definition = checked_definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]).with_assertions(true);
        let operation = adapter.custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer])).unwrap();
        let envelope = envelope(&operation);

        let validate = |input_count, output_count, input_type, output_type, missing_input: bool, token_rank| {
            let dimensions = [4i64];
            let mut input = scalar_buffer(input_type, 0);
            input.rank = token_rank;
            input.dimensions = dimensions.as_ptr();
            let mut inputs = [
                Some(scalar_buffer(XLA_FFI_DataType_S32, 0x10)),
                (!missing_input).then_some(input),
                Some(scalar_buffer(XLA_FFI_DataType_S32, 0x20)),
            ];
            let mut outputs = [Some(scalar_buffer(XLA_FFI_DataType_S32, 0x10)), Some(scalar_buffer(output_type, 0))];

            with_cuda_test_frame(&[], &mut inputs[..input_count], &mut outputs[..output_count], |frame| {
                envelope.validate_frame(frame)
            })
        };
        assert_eq!(validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false, 0), Ok(()));
        assert!(matches!(
            validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false, 1),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "CUDA assertion ABI requires trailing input and result tokens",
        ));

        for (inputs, outputs) in [(1, 2), (2, 1), (0, 0), (3, 2)] {
            assert!(matches!(
                validate(inputs, outputs, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false, 0),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "CUDA frame buffer counts differ from the declared signature",
            ));
        }

        for (input, output) in
            [(XLA_FFI_DataType_S32, XLA_FFI_DataType_TOKEN), (XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_S32)]
        {
            assert!(matches!(
                validate(2, 2, input, output, false, 0),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "CUDA assertion ABI requires trailing input and result tokens",
            ));
        }

        assert!(matches!(
            validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, true, 0),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "encountered null buffer pointer for XLA FFI input",
        ));
    }

    #[test]
    fn test_cuda_wire_attributes() {
        let mut attributes = CudaWireAttributes::default();
        assert_eq!(attributes.insert("unrelated.attribute", None), Ok(()));
        assert!(matches!(
            attributes.insert("ryft.cuda.unexpected", Some(b"x")),
            Err(KernelCallError::Invalid { message }) if message == "unknown CUDA attribute `ryft.cuda.unexpected`",
        ));
        assert!(matches!(
            attributes.insert("ryft.cuda.image", None),
            Err(KernelCallError::Invalid { message }) if message == "invalid CUDA attribute `ryft.cuda.image`",
        ));

        assert_eq!(attributes.insert("ryft.cuda.metadata", Some(b"{}")), Ok(()));
        assert!(matches!(
            attributes.insert("ryft.cuda.metadata", Some(b"{}")),
            Err(KernelCallError::Invalid { message }) if message == "duplicate CUDA attribute `ryft.cuda.metadata`",
        ));
        assert!(matches!(
            CudaWireAttributes::default().decode(),
            Err(KernelCallError::Invalid { message }) if message == "missing CUDA attribute `ryft.cuda.metadata`",
        ));

        let mut missing_image = CudaWireAttributes::default();
        missing_image.insert("ryft.cuda.metadata", Some(b"{}")).unwrap();
        assert!(matches!(
            missing_image.decode(),
            Err(KernelCallError::Invalid { message }) if message == "missing CUDA attribute `ryft.cuda.image`",
        ));

        let mut missing_digest = CudaWireAttributes::default();
        missing_digest.insert("ryft.cuda.metadata", Some(b"{}")).unwrap();
        missing_digest.insert("ryft.cuda.image", Some(b"ptx")).unwrap();
        assert!(matches!(
            missing_digest.decode(),
            Err(KernelCallError::Invalid { message }) if message == "missing CUDA attribute `ryft.cuda.sha256`",
        ));
    }

    #[test]
    fn test_cuda_call_site_arguments() {
        let definition = mixed_definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::from_parameters(
            CUDA_KERNEL_CUSTOM_CALL_TARGET,
            [
                CudaKernelParameterBinding::Array(2),
                CudaKernelParameterBinding::from(7i32),
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::Array(1),
            ],
        );

        let artifact = artifact([
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::DevicePointer,
        ]);

        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let metadata = serde_json::to_vec(&envelope(&operation)).unwrap();
        let digest = CudaEnvelope::digest(&metadata, artifact.bytes());
        let fields = [
            ("ryft.cuda.metadata", metadata.as_slice()),
            ("ryft.cuda.image", artifact.bytes()),
            ("ryft.cuda.sha256", digest.as_bytes()),
        ];

        let mut inputs =
            [Some(scalar_buffer(XLA_FFI_DataType_S32, 0x10)), Some(scalar_buffer(XLA_FFI_DataType_S32, 0x20))];
        let mut outputs =
            [Some(scalar_buffer(XLA_FFI_DataType_S32, 0x10)), Some(scalar_buffer(XLA_FFI_DataType_S32, 0x30))];

        let launcher = test_launcher_for_version(CudaVersion::CUDA_12_0);
        with_cuda_test_frame(&fields, &mut inputs, &mut outputs, |frame| {
            // A stateless invocation decodes the frame without an instantiation callback.
            let site = CudaCallSite::from_frame(frame).unwrap();
            assert_eq!(site.artifact, artifact);

            // SAFETY: The mock only compares opaque addresses and never submits the arguments to CUDA.
            let arguments = unsafe { site.arguments(frame, &launcher) };
            assert_eq!(
                arguments,
                Ok(vec![
                    CudaKernelArgument::DevicePointer(test_device_pointer(0x30)),
                    CudaKernelArgument::from(7i32),
                    CudaKernelArgument::DevicePointer(test_device_pointer(0x10)),
                    CudaKernelArgument::DevicePointer(test_device_pointer(0x20)),
                ]),
            );
        });

        // Even when the addresses agree, validate the shape on each side of the read-write alias.
        let dimensions = [1i64];
        for (input_rank, output_rank) in [(1, 0), (0, 1)] {
            let input = inputs[0].as_mut().unwrap();
            input.rank = input_rank;
            input.dimensions = dimensions.as_ptr();
            let output = outputs[0].as_mut().unwrap();
            output.rank = output_rank;
            output.dimensions = dimensions.as_ptr();

            with_cuda_test_frame(&fields, &mut inputs, &mut outputs, |frame| {
                let site = CudaCallSite::from_frame(frame).unwrap();

                // SAFETY: The mock reads descriptor metadata without dereferencing or submitting its addresses.
                let arguments = unsafe { site.arguments(frame, &launcher) };
                assert!(matches!(
                    arguments,
                    Err(FfiError::InvalidArgument { message, .. })
                        if message == "CUDA buffer differs from its declared element type or shape",
                ));
            });
        }
    }

    #[test]
    fn test_cuda_call_site_arguments_tensor_map() {
        let definition = matrix_definition();
        let verified = definition.verify().unwrap();
        let bindings = matrix_bindings();
        let CudaKernelParameterBinding::TensorMap { layout, .. } = &bindings[0] else { unreachable!() };
        let call_site = |bindings: &[CudaKernelParameterBinding]| {
            let artifact = artifact(bindings.iter().map(CudaKernelParameterBinding::r#type).collect::<Vec<_>>());
            let operation = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, bindings)
                .custom_call(&verified, &artifact)
                .unwrap();
            let (envelope, artifact) = CudaEnvelope::from_operation(&operation).unwrap();
            CudaCallSite { envelope, artifact, buffer_types: vec![FfiBufferType::I32] }
        };
        let site = call_site(&bindings);
        let launcher = test_launcher_for_version(CudaVersion::CUDA_12_0);

        let dimensions = [8i64, 4];
        let buffer = |address| {
            let mut buffer = scalar_buffer(XLA_FFI_DataType_S32, address);
            buffer.rank = 2;
            buffer.dimensions = dimensions.as_ptr();
            Some(buffer)
        };

        // The instantiated call site encodes a new map when the buffers move.
        for address in [0x100, 0x200] {
            let pointer = test_device_pointer(address);
            with_cuda_test_frame(&[], &mut [buffer(address)], &mut [buffer(address)], |frame| {
                assert_eq!(
                    // SAFETY: The mock only stores opaque addresses and never submits the arguments to CUDA.
                    unsafe { site.arguments(frame, &launcher) },
                    Ok(vec![launcher.encode_tensor_map(pointer, layout).unwrap().into(), pointer.into()]),
                );
            });
        }

        // The alias check covers an array that only a tensor map names.
        let map_site = call_site(&bindings[..1]);
        with_cuda_test_frame(&[], &mut [buffer(0x100)], &mut [buffer(0x200)], |frame| {
            for site in [&site, &map_site] {
                assert!(matches!(
                    // SAFETY: The mock only compares opaque addresses.
                    unsafe { site.arguments(frame, &launcher) },
                    Err(FfiError::InvalidArgument { message, .. })
                        if message == "CUDA read-write kernel parameter buffer is not aliased in place",
                ));
            }
        });
    }

    #[test]
    fn test_cuda_kernel_runtime_validate() -> Result<(), XlaError> {
        let client = cpu_client(1)?;
        let session = Session::builder().client(client).build()?;
        let launcher = Arc::new(test_launcher_for_version(CudaVersion::CUDA_12_0));
        let products = Arc::new(cublaslt::CublasLtRuntime::new(CudaVersion::CUDA_12_0));
        let runtime = CudaKernelRuntime { client, launcher, products };
        assert_eq!(runtime.validate(&session.mesh([])?), Ok(()));

        let foreign_device = Device::from_pjrt(&cpu_client(2)?.addressable_devices()?[1])?;
        let foreign_mesh =
            DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?, vec![foreign_device])?;
        assert!(matches!(
            runtime.validate(&foreign_mesh),
            Err(XlaError::KernelCall(KernelCallError::Invalid { message }))
                if message
                    == "kernel execution requires the submitting client to address every mesh device of its process",
        ));
        Ok(())
    }

    #[test]
    fn test_cuda_kernel_runtime_prepare() -> Result<(), XlaError> {
        /// Delegates preparation to a temporary CUDA runtime, leaving only the invocation's launcher reference.
        struct DelegatingRuntime {
            /// Client for which the temporary runtime is initialized.
            client: &'static Client<'static>,

            /// Weak reference for checking that the launcher is released after execution.
            launcher: OnceLock<Weak<CudaKernelLauncher>>,
        }

        impl RuntimeExtension for DelegatingRuntime {
            fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
                let launcher = Arc::new(test_launcher_for_version(CudaVersion::CUDA_12_0));
                let observer = Arc::downgrade(&launcher);
                let products = Arc::new(cublaslt::CublasLtRuntime::new(CudaVersion::CUDA_12_0));
                CudaKernelRuntime { client: self.client, launcher, products }.prepare(resources)?;
                assert_eq!(observer.strong_count(), 1);
                self.launcher.set(observer).unwrap();
                Ok(())
            }
        }

        /// Verifies that `CudaKernelRuntime::prepare` installed the expected launcher pointer under its FFI type ID.
        unsafe extern "C" fn verify_runtime_data(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: PJRT owns the frame and the invocation retains the launcher under `CUDA_RUNTIME_TYPE_ID` even
            // though the delegated CUDA runtime has already been dropped.
            unsafe {
                FfiHandler::dispatch(raw, FfiTypeId::UNKNOWN, |frame| {
                    if frame.stage() == FfiExecutionStage::Execution {
                        let (_, data) = frame.session_runtime_data(CUDA_RUNTIME_TYPE_ID, "CUDA")?;
                        let launcher = &*data.cast::<CudaKernelLauncher>();
                        if launcher.cuda_version() != CudaVersion::CUDA_12_0 {
                            return Err(FfiError::internal("unexpected launcher CUDA version"));
                        }
                    }
                    Ok(())
                })
            }
        }

        let client_a = cpu_client(1)?;
        let client_b = cpu_client(2)?;
        assert!(!ptr::eq(client_a, client_b));

        let target = "ryft.test.cuda.runtime_prepare";
        let provider_id = "ryft.test.cuda.forwarding_runtime";
        for client in [client_a, client_b] {
            client.register_ffi_type(CUDA_RUNTIME_TYPE_NAME, CUDA_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
            client.register_ffi_type(
                cublaslt::CUBLASLT_RUNTIME_TYPE_NAME,
                cublaslt::CUBLASLT_RUNTIME_TYPE_ID,
                FfiTypeInformation::new(None),
            )?;
            client.register_ffi_handler(
                target,
                "CPU",
                FfiHandler::from(verify_runtime_data as XLA_FFI_Handler),
                FfiHandlerTraits::NONE,
            )?;
        }

        let delegate = Arc::new(DelegatingRuntime { client: client_a, launcher: OnceLock::new() });
        let provider = Arc::new(ForwardingProvider { identifier: provider_id, extension: delegate.clone() });
        let session_a = Session::builder()
            .client(client_a)
            .runtime_extensions(RuntimeExtensions::new().with_provider(provider.clone())?)
            .build()?;
        let session_b = Session::builder()
            .client(client_b)
            .runtime_extensions(RuntimeExtensions::new().with_provider(provider)?)
            .build()?;

        let call = CustomCallOperation::new(target, vec![ArrayType::scalar(DataType::I32)])
            .with_input_output_alias(0, 0)?
            .with_runtime_requirements([RuntimeRequirement::new(provider_id, 1)?])?;
        let build_executable = |session: &Session| -> Result<_, XlaError> {
            let operation = call.clone();
            StagedFunction::<Session, Type, Type>::stage(
                move |_, _, input| Ok(CustomCall::custom_call(&operation, [&input])?.remove(0)),
                vec![],
                Type::Array(ArrayType::scalar(DataType::I32)),
                CompilationOptions::new(session.mesh([])?),
            )
            .unwrap()
            .lower(session)?
            .compile(session)
        };

        let executable_a = build_executable(&session_a)?;
        let input_a =
            Array::from_host_buffer(&session_a, ArrayType::scalar(DataType::I32), None, None, 7i32.to_ne_bytes())?;
        let Value::Array(output_a) = executable_a.executable().execute(&session_a, Value::Array(input_a))? else {
            panic!("expected a scalar array")
        };
        assert_eq!(output_a.copy_to_host()?.elements::<i32>()?, vec![7]);

        drop(output_a);
        drop(executable_a);
        drop(session_a);
        assert_eq!(delegate.launcher.get().unwrap().strong_count(), 0);

        let executable_b = build_executable(&session_b)?;
        let input_b =
            Array::from_host_buffer(&session_b, ArrayType::scalar(DataType::I32), None, None, 7i32.to_ne_bytes())?;
        assert!(matches!(
            executable_b.executable().execute(&session_b, Value::Array(input_b)),
            Err(XlaError::Runtime(RuntimeError::InvalidConfiguration { identifier, reason }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET
                    && reason == "runtime was initialized for another PJRT client",
        ));
        Ok(())
    }

    #[test]
    fn test_instantiate_cuda_kernel() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, [0]);
        let artifact = artifact([CudaKernelParameterType::DevicePointer]);
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let metadata = serde_json::to_string(&envelope(&operation)).unwrap();
        let image = artifact.bytes();
        let digest = CudaEnvelope::digest(metadata.as_bytes(), image);
        let changed = [image, b" "].concat();

        for bytes in [changed.as_slice(), image, changed.as_slice()] {
            let fields = [
                ("ryft.cuda.metadata", metadata.as_bytes()),
                ("ryft.cuda.image", bytes),
                ("ryft.cuda.sha256", digest.as_bytes()),
            ];

            with_cuda_test_frame(&fields, &mut [], &mut [], |frame| {
                assert_eq!(instantiate_cuda_kernel(frame), Ok(()));
                let context = frame.context().unwrap();
                if bytes == image {
                    let site = CudaCallSite::instantiated(&context).unwrap().unwrap();
                    assert_eq!(site.artifact.bytes(), image);
                    assert!(ptr::eq(site, CudaCallSite::instantiated(&context).unwrap().unwrap()));
                } else {
                    assert!(matches!(
                        CudaCallSite::instantiated(&context),
                        Err(FfiError::InvalidArgument { message, .. })
                            if message == "invalid kernel custom call: CUDA payload digest mismatch",
                    ));
                }
            });
        }
    }

    #[test]
    fn test_instantiate_cuda_kernel_state_failures() {
        // The setter declines ownership. Its error is an opaque sentinel with static diagnostic text.
        unsafe extern "C" fn reject(_: *mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error {
            ptr::dangling_mut()
        }

        unsafe extern "C" fn details(arguments: *mut XLA_FFI_Error_GetDetails_Args) {
            // SAFETY: The wrapper supplies a writable argument record. The sentinel is never dereferenced.
            let arguments = unsafe { &mut *arguments };
            arguments.error_code = XLA_FFI_Error_Code_INTERNAL;
            arguments.message = c"state rejected".as_ptr();
        }

        unsafe extern "C" fn destroy(_: *mut XLA_FFI_Error_Destroy_Args) {}

        // No attributes are needed. Instantiation transfers a boxed validation error through the same API as a valid
        // site. Missing state support falls back to decoding the frame at execution.
        // SAFETY: These C records contain integers, pointers and optional callbacks. The context is opaque.
        let (mut api, mut raw): (XLA_FFI_Api, XLA_FFI_CallFrame) = unsafe { mem::zeroed() };
        api.struct_size = size_of_val(&api);
        raw.struct_size = size_of_val(&raw);
        raw.api = &api;
        raw.context = ptr::dangling_mut();

        // SAFETY: The records remain live and the empty argument, result and attribute lists are never indexed.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        assert_eq!(instantiate_cuda_kernel(&frame), Ok(()));
        assert!(CudaCallSite::instantiated(&frame.context().unwrap()).unwrap().is_none());

        // A concrete setter error must propagate after reclaiming the untransferred state.
        api.XLA_FFI_State_Set = Some(reject);
        api.XLA_FFI_Error_GetDetails = Some(details);
        api.XLA_FFI_Error_Destroy = Some(destroy);
        raw.api = &api;

        // SAFETY: The callbacks above use only the live records and static diagnostic.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        assert!(matches!(
            instantiate_cuda_kernel(&frame),
            Err(FfiError::Internal { message, .. }) if message == "state rejected",
        ));
    }

    #[test]
    fn test_launch_cuda_kernel_rejects_unaliased_read_write_buffer() -> Result<(), XlaError> {
        let client = Platform::Cpu.client(None)?;
        let target = "ryft.test.cuda.unaliased_read_write";
        let provider_id = "ryft.test.cuda.real_runtime";
        client.register_ffi_type(CUDA_RUNTIME_TYPE_NAME, CUDA_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
        client.register_ffi_type(
            cublaslt::CUBLASLT_RUNTIME_TYPE_NAME,
            cublaslt::CUBLASLT_RUNTIME_TYPE_ID,
            FfiTypeInformation::new(None),
        )?;
        client.register_ffi_handler(
            target,
            "CPU",
            FfiHandler::from(cuda_kernel_handler::<false> as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?;

        let launcher = Arc::new(test_launcher_for_version(CudaVersion::CUDA_12_0));
        let products = Arc::new(cublaslt::CublasLtRuntime::new(CudaVersion::CUDA_12_0));
        let runtime = Arc::new(CudaKernelRuntime { client, launcher, products });
        let provider = Arc::new(ForwardingProvider { identifier: provider_id, extension: runtime });
        let session = Session::builder()
            .client(client)
            .runtime_extensions(RuntimeExtensions::new().with_provider(provider)?)
            .build()?;

        let kernel = definition();
        let verified = kernel.verify().unwrap();
        let raw = CudaKernelCustomCallAdapter::new(target, [0])
            .custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer]))?;

        // Omit `with_input_output_alias` so XLA allocates distinct input and output buffers for a `ReadWrite` binding.
        let mut unaliased = CustomCallOperation::new(target, raw.output_types().to_vec())
            .with_runtime_requirements([RuntimeRequirement::new(provider_id, 1)?])?;
        for (name, attribute) in raw.attributes() {
            unaliased = unaliased.with_attribute(name, attribute.clone());
        }

        let executable = StagedFunction::<Session, Type, Type>::stage(
            move |_, _, input| Ok(CustomCall::custom_call(&unaliased, [&input])?.remove(0)),
            vec![],
            Type::Array(ArrayType::scalar(DataType::I32)),
            CompilationOptions::new(session.mesh([])?),
        )
        .unwrap()
        .lower(&session)?
        .compile(&session)?;

        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), None, None, 42i32.to_ne_bytes())?;
        let result = executable.executable().execute(&session, Value::Array(input)).and_then(|value| {
            let Value::Array(output) = value else { panic!("expected a scalar array") };
            output.block_until_ready()
        });
        assert!(
            matches!(
                result,
                Err(XlaError::Pjrt(PjrtError::InvalidArgument { ref message, .. }))
                    if message.contains("CUDA read-write kernel parameter buffer is not aliased in place"),
            ),
            "{result:?}",
        );

        Ok(())
    }

    #[test]
    fn test_cuda_kernel_handler_without_session_runtime() -> Result<(), XlaError> {
        let client = Platform::Cpu.client(None)?;
        let target = "ryft.test.cuda.unprivileged";
        client.register_ffi_handler(
            target,
            "CPU",
            FfiHandler::from(cuda_kernel_handler::<false> as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?;

        let session = Session::builder().client(client).build()?;
        let kernel = definition();
        let verified = kernel.verify().unwrap();
        let raw = CudaKernelCustomCallAdapter::new(target, [0])
            .custom_call(&verified, &artifact([CudaKernelParameterType::DevicePointer]))?;

        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), None, None, 42i32.to_ne_bytes())?;
        check_missing_cuda_runtime(&session, &raw, &input)
    }
}
