//! XLA integration of CUDA artifacts, including custom call construction, payload reconstruction, and execution.
//!
//! [`CudaKernelCustomCallAdapter`] turns a ready [`CudaKernelArtifact`] into an XLA custom call. The versioned payload
//! carries the raw image separately from its JSON launch metadata and array and scalar Application Binary Interface
//! (ABI). Their SHA-256 digest covers both fields. Metadata is limited to 1 MiB and images to 64 MiB.
//! [`CudaKernelCustomCallAdapter::from_custom_call`] reconstructs and validates that payload before native loading.
//! Construction and validation are available on hosts without CUDA. The optional `cutile` feature adds
//! `CuTileCustomCallAdapter`, which uses the same CUDA payload and launch path.
//!
//! Calls with the [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] target require the CUDA kernel runtime, which loads the system
//! CUDA driver, registers the shared native handler with the PJRT plugin, and launches artifacts on the invocation's
//! stream. The handler validates and caches each call site's artifact at instantiation when the PJRT plugin supports
//! staged GPU custom calls, falling back to stateless per-invocation verification otherwise. To enable the runtime, add
//! [`runtime_provider`] to the session's runtime extensions.
//!
//! ```no_run
//! # use ryft_pjrt::Client;
//! # use ryft_xla::{Error, RuntimeExtensions, Session};
//! # unsafe fn trusted_session(client: &'static Client<'static>) -> Result<Session, Error> {
//! // SAFETY: The caller controls every submitted native image and its buffer ABI, and excludes graph capture
//! // in the shared device contexts through session teardown.
//! let provider = unsafe { ryft_cuda::xla::runtime_provider() };
//! let extensions = RuntimeExtensions::new().with_provider(provider)?;
//! Session::builder().client(client).runtime_extensions(extensions).build()
//! # }
//! ```
//!
//! The lower-level [`ClientExtension`], [`FfiBufferExtension`], and [`FfiExecutionContextExtension`] adapt PJRT clients
//! and XLA FFI resources to this crate's [`CudaKernelLauncher`] for handlers that launch artifacts themselves.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use ryft_core::{
    ArrayType, CustomCallAttribute, CustomCallInputOutputAlias, CustomCallOperation, DataType, DeviceMesh, EffectClass,
    Memory, Operation, Typed,
};
use ryft_kernels::{KernelExtension, VerifiedKernel};
use ryft_pjrt::Client;
use ryft_pjrt::extensions::ffi::{
    FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiExecutionStage, FfiHandler, FfiHandlerTraits,
    FfiInput, FfiOutput, FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_pjrt::extensions::gpu_custom_call::GpuCustomCallTypedHandler;
use ryft_xla::kernels::distributed::validate_kernel_participants;
use ryft_xla::kernels::{
    dense_memory_layouts, handle_ffi_call, kernel_runtime_data, validate_custom_call_identity, validate_kernel_buffer,
};
use ryft_xla::{
    CustomCallOperationExtension, Error as XlaError, ExecutionResources, KernelCallError, KernelCustomCallAdapter,
    RuntimeExtension, RuntimeProvider, RuntimeRequirement, ToPjrt, Type, custom_call_layout,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArgument, CudaKernelArtifact, CudaKernelLaunchDimensions,
    CudaKernelLauncher, CudaKernelParameterBinding, CudaScalarValue, Error,
};

#[cfg(feature = "cutile")]
mod cutile;
mod pjrt;

#[cfg(feature = "cutile")]
pub use cutile::CuTileCustomCallAdapter;
pub use pjrt::{ClientExtension, FfiBufferExtension, FfiExecutionContextExtension};

// TODO(eaplatanios): Review this module.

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

/// Adapts a ready [`CudaKernelArtifact`] to an XLA custom call with array pointers and static scalar arguments.
///
/// Every logical array must appear exactly once in the physical parameter bindings. Read-only arrays use custom call
/// operands, writable arrays use results, and read-write arrays retain their canonical alias between an operand and a
/// result. Static scalars expand a compiler-owned ABI without adding logical array parameters or a second launch path.
///
/// Custom call construction and payload validation are available on CPU hosts. Select
/// [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] and add [`runtime_provider`] to the session's runtime extensions to use the
/// built-in native handler. The session initializes its launcher during compilation or reload, supplies execution
/// context user data at submission, and retains fences over whole executions through session cleanup.
///
/// Other target names select a separately registered handler. Its `ryft.cuda.metadata` attribute contains UTF-8 JSON,
/// including the effective input permutations, and `ryft.cuda.image` contains the raw PTX or cubin.
/// `ryft.cuda.sha256` is the lowercase hexadecimal SHA-256 digest of the metadata byte length as a little-endian
/// `u64`, the metadata bytes, and the image bytes, in that order. Owners of custom targets must update their handlers
/// and rebuild their executables when this wire contract changes. Construction alone does not authorize native code.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// Creates a mapping of pointer arguments for an explicitly selected registered target.
    pub fn new(target_name: String, parameter_order: Vec<usize>) -> Self {
        Self::from_parameters(target_name, parameter_order.into_iter().map(CudaKernelParameterBinding::Array).collect())
    }

    /// Creates a mapping of array and scalar arguments for an explicitly selected registered target.
    /// The adapter validates the full logical signature and physical ABI when it builds the custom call.
    pub fn from_parameters(target_name: String, parameters: Vec<CudaKernelParameterBinding>) -> Self {
        Self { target_name, parameters, row_major_layouts: false, assertions: false }
    }

    /// Requires dense row-major layouts for all logical buffers, including arrays without an explicit layout.
    /// This is part of the compiler ABI and is preserved through executable serialization.
    pub fn with_row_major_layouts(mut self, required: bool) -> Self {
        self.row_major_layouts = required;
        self
    }

    /// Declares that the native artifact implements every ordered assertion of the verified body and its mappings.
    /// XLA supplies trailing input and result tokens, and the CUDA handler uses the invocation stream. Device
    /// failures propagate through the existing fence over the whole execution, and tokens are never passed as kernel
    /// arguments.
    pub fn with_assertions(mut self, enabled: bool) -> Self {
        self.assertions = enabled;
        self
    }

    /// Reconstructs the CUDA artifact and physical argument mapping without loading native code.
    ///
    /// A raw call is checked against the verified array signature, effective layouts, aliases, effects, and batching
    /// policy. On a compiler-annotated call the semantic digest must also identify this exact definition. The
    /// configuration digest is checked for valid encoding. Call [`validate_custom_call_identity`] with the original
    /// binding components to compare its value. These checks do not authenticate the executable.
    ///
    /// # Errors
    ///
    /// Returns an error for a corrupt envelope, an inconsistent signature, or invalid compiler annotations.
    pub fn from_custom_call<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        operation: &CustomCallOperation,
    ) -> Result<(Self, CudaKernelArtifact), KernelCallError> {
        let (envelope, artifact) = CudaEnvelope::from_operation(operation)?;
        validate_custom_call_identity(operation, kernel, None)?;
        let adapter = Self::from_parameters(operation.target_name().to_owned(), envelope.parameters.clone())
            .with_row_major_layouts(envelope.row_major_layouts)
            .with_assertions(envelope.assertions);
        let (expected_envelope, expected) = adapter.signature(kernel, &artifact)?;
        if expected_envelope.argument_bindings != envelope.argument_bindings {
            return Err(KernelCallError::Invalid {
                message: "CUDA buffer bindings differ from the logical kernel signature".to_owned(),
            });
        }
        let inputs = kernel
            .definition()
            .operation()
            .input_types()
            .iter()
            .map(|input| <&ArrayType>::try_from(input).cloned())
            .collect::<Result<Vec<_>, _>>()?;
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
        if envelope != expected_envelope
            || operation.effect_class() != expected.effect_class()
            || operation.output_types() != expected.output_types()
            || operation.input_output_aliases() != expected.input_output_aliases()
            || operation.batching() != expected.batching()
            || expected.attributes().iter().any(|attribute| !operation.attributes().contains(attribute))
        {
            return Err(KernelCallError::Invalid {
                message: "CUDA custom call signature differs from its verified kernel".to_owned(),
            });
        }
        operation.infer_output_types(&inputs, &[])?;
        Ok((adapter, artifact))
    }

    /// Returns the physical argument sources in CUDA ABI order.
    pub fn parameters(&self) -> &[CudaKernelParameterBinding] {
        &self.parameters
    }

    /// Resolves each logical array, in declaration order, to the existing custom call input and result buffer slots.
    /// Writable arguments use results so input liveness and donation remain XLA's ordinary functional alias policy.
    fn argument_bindings<Extension: Operation<Type = Type>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<Vec<CudaKernelBufferBinding>, KernelCallError> {
        let logical = kernel.definition().operation();
        validate_parameter_mapping(&self.parameters, logical.parameters().len())?;
        Ok(logical
            .parameter_slots()
            .map(|(input, output)| {
                output.map(CudaKernelBufferBinding::Output).unwrap_or_else(|| {
                    CudaKernelBufferBinding::Input(input.expect("a read-only parameter has an input"))
                })
            })
            .collect())
    }

    /// Builds the declared call boundary and its wire metadata without copying or hashing the image.
    fn signature<Extension: Operation<Type = Type>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CudaKernelArtifact,
    ) -> Result<(CudaEnvelope, CustomCallOperation), KernelCallError> {
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "CUDA custom call adapter requires scalar prefetch specialization".to_owned(),
            });
        }
        let argument_bindings = self.argument_bindings(kernel)?;
        if output.abi().parameters()
            != self.parameters.iter().map(|parameter| parameter.parameter_type()).collect::<Vec<_>>()
        {
            return Err(KernelCallError::Invalid {
                message: "CUDA artifact ABI does not match the declared parameter mapping".to_owned(),
            });
        }
        let arrays = |types: Vec<Type>| {
            types.iter().map(|r#type| <&ArrayType>::try_from(r#type).cloned()).collect::<Result<Vec<_>, _>>()
        };
        let inputs = arrays(logical.input_types())?;
        let outputs = arrays(logical.output_types())?;
        if self.row_major_layouts {
            dense_memory_layouts(&inputs, &outputs, "CUDA kernel")?;
        }
        let layout = |array: &ArrayType| {
            custom_call_layout(array).map_err(|error| KernelCallError::Invalid { message: error.to_string() })
        };
        let input_layouts = inputs.iter().map(layout).collect::<Result<Vec<_>, _>>()?;
        for array in &outputs {
            layout(array)?;
        }
        let parameter_types = logical
            .parameters()
            .iter()
            .map(|parameter| {
                let array = parameter.r#type();
                let data_type = array.data_type().to_pjrt();
                if array.memory() != Memory::Device || matches!(array.data_type(), DataType::Zero | DataType::Token) {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA pointer arguments require stored device arrays".into(),
                    });
                }
                let buffer_type = FfiBufferType::from_proto(data_type.proto());
                if buffer_type == FfiBufferType::Invalid {
                    return Err(KernelCallError::Invalid {
                        message: format!("CUDA FFI cannot represent element type `{}`", array.data_type()),
                    });
                }
                let shape = array.static_shape().ok_or_else(|| KernelCallError::Invalid {
                    message: "CUDA pointer arguments require static logical array shapes".into(),
                })?;
                if shape.dimensions().contains(&0) {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA pointer arguments require nonempty arrays".into(),
                    });
                }
                Ok((buffer_type.to_string(), shape.dimensions().to_vec()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let launch = output.launch_dimensions();
        let envelope = CudaEnvelope {
            version: 1,
            format: match output.format() {
                CudaArtifactFormat::Cubin => "cubin",
                CudaArtifactFormat::Ptx => "ptx",
            }
            .to_owned(),
            symbol: output.symbol().to_owned(),
            architecture: output.target_architecture().to_owned(),
            abi_schema: output.abi().schema().to_owned(),
            abi_version: output.abi().version(),
            grid: launch.grid(),
            block: launch.block(),
            shared_memory_bytes: launch.dynamic_shared_memory_bytes(),
            parameters: self.parameters.clone(),
            row_major_layouts: self.row_major_layouts,
            assertions: self.assertions,
            argument_bindings,
            input_count: inputs.len() + usize::from(self.assertions),
            output_count: outputs.len() + usize::from(self.assertions),
            input_layouts,
            parameter_types,
        };
        let mut operation = CustomCallOperation::new(self.target_name.clone(), outputs)
            .with_input_layouts(inputs.iter().map(|array| array.layout().cloned()))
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
}

impl<Extension: Operation<Type = Type>> KernelCustomCallAdapter<CudaKernelArtifact, Extension>
    for CudaKernelCustomCallAdapter
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(serde_json::to_vec(&(
            2u32,
            "binary image and effective input layouts",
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
        let (envelope, operation) = self.signature(kernel, output)?;
        envelope.attach(operation, output.bytes())
    }
}

/// Returns the [`RuntimeProvider`] of the CUDA kernel runtime (i.e., `ryft.kernel.cuda`), which calls with the
/// [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] target require. Creating it loads neither a driver nor a PJRT plugin.
///
/// Sessions do not install this provider by default. Add it to their runtime extensions with
/// [`RuntimeExtensions::with_provider`](ryft_xla::RuntimeExtensions::with_provider), starting from
/// [`RuntimeExtensions::new`](ryft_xla::RuntimeExtensions::new) to keep the built-in providers, and pass those to
/// [`SessionBuilder::runtime_extensions`](ryft_xla::SessionBuilder::runtime_extensions). A session initializes the
/// runtime only when a program requires it, at which point the provider rejects a client whose platform is not CUDA,
/// loads the system CUDA driver, and registers the shared native handler with the PJRT plugin. Destructor cleanup
/// failures can be drained with [`Error::take_cleanup_errors`].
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
/// modules and no graph may retain them.
pub unsafe fn runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(CudaRuntimeProvider)
}

/// Name of the native type through which the built-in CUDA artifact handler recovers its session runtime.
const CUDA_RUNTIME_TYPE_NAME: &str = "ryft.kernel.cuda.runtime";

/// Explicit native type ID registered under [`CUDA_RUNTIME_TYPE_NAME`] and used to look up the session runtime.
const CUDA_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUDA_RUNTIME_TYPE_NAME);

/// Registered XLA FFI type for the boxed state owned by an executable call site.
const CUDA_CALL_SITE_TYPE_NAME: &str = "ryft.kernel.cuda.call_site";

/// Explicit native type ID used to borrow the state that the instantiation callback transfers to XLA.
const CUDA_CALL_SITE_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUDA_CALL_SITE_TYPE_NAME);

/// The native state also retains a validation failure. A call in a branch that never runs has no effect.
type CudaCallSiteState = Result<CudaCallSite, FfiError>;

/// Custom call buffer supplying one logical CUDA array parameter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum CudaKernelBufferBinding {
    /// Read-only custom call operand at the specified index.
    Input(usize),

    /// Writable custom call result at the specified index, including read-write aliased results.
    Output(usize),
}

/// Versioned XLA persistence envelope. Canonical CUDA objects are reconstructed through their own validators.
/// Fields serialize the existing artifact and launch metadata without introducing a second runtime representation.
#[derive(PartialEq, Eq, Serialize, Deserialize)]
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

    /// Grid launch dimensions.
    grid: [u32; 3],

    /// Block launch dimensions.
    block: [u32; 3],

    /// Dynamic shared memory byte count.
    shared_memory_bytes: u32,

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

    /// Exact FFI operand count, including entering read-write arrays and an optional trailing assertion token.
    input_count: usize,

    /// Exact FFI result count, including updated read-write arrays and an optional trailing assertion token.
    output_count: usize,
}

impl CudaEnvelope {
    /// Maximum byte length of the serialized signature metadata, independent of the image.
    const MAXIMUM_METADATA_BYTES: usize = 1024 * 1024;

    /// Maximum byte length of the raw PTX or cubin attribute.
    const MAXIMUM_IMAGE_BYTES: usize = 64 * 1024 * 1024;

    /// Binds the complete wire form to a single digest. The length separates the two byte strings unambiguously.
    fn digest(metadata: &[u8], image: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update((metadata.len() as u64).to_le_bytes());
        hasher.update(metadata);
        hasher.update(image);
        hex::encode(hasher.finalize())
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

    /// Writes a raw image attribute beside its bounded JSON metadata.
    fn attach(&self, operation: CustomCallOperation, image: &[u8]) -> Result<CustomCallOperation, KernelCallError> {
        Self::validate_size(&[], image)?;
        let metadata = ryft_xla::encode_bounded_metadata(self, Self::MAXIMUM_METADATA_BYTES)?.ok_or_else(|| {
            KernelCallError::Invalid { message: "CUDA custom call metadata exceeds 1 MiB".to_owned() }
        })?;
        let digest = Self::digest(metadata.as_bytes(), image);
        Ok(operation
            .with_attribute("ryft.cuda.image", image.to_vec())
            .with_attribute("ryft.cuda.metadata", metadata)
            .with_attribute("ryft.cuda.sha256", digest))
    }

    /// Reads the same envelope as the native handler, with exact attribute kinds checked before lowering.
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
                        message: "CUDA parameters require stored FFI buffers with nonzero extents".to_owned(),
                    });
                }
                Ok(element_type)
            })
            .collect::<Result<_, _>>()?;
        Ok(CudaCallSite { envelope, artifact, buffer_types })
    }

    /// Checks the frame's input and output counts, trailing assertion tokens, and input ranks against the envelope.
    fn validate_frame(&self, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.input_count() != self.input_count || frame.output_count() != self.output_count {
            return Err(FfiError::invalid_argument("CUDA frame buffer counts differ from the declared signature"));
        }
        if self.assertions {
            let FfiInput::Buffer { buffer: input } = frame.input(self.input_count - 1)?;
            let FfiOutput::Buffer { buffer: output } = frame.output(self.output_count - 1)?;
            if input.element_type() != FfiBufferType::Token || output.element_type() != FfiBufferType::Token {
                return Err(FfiError::invalid_argument("CUDA assertion ABI requires trailing input and result tokens"));
            }
        }
        for (index, layout) in self.input_layouts.iter().enumerate() {
            let FfiInput::Buffer { buffer } = frame.input(index)?;
            if buffer.rank() != layout.len() {
                return Err(FfiError::invalid_argument("CUDA buffer rank differs from its declared input layout"));
            }
        }
        Ok(())
    }

    /// Reconstructs the canonical driver artifact after validating the versioned metadata and buffer slots.
    fn artifact(&self, image: &[u8]) -> Result<CudaKernelArtifact, KernelCallError> {
        if self.version != 1 {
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
            || outputs > self.parameter_types.len()
            || inputs > self.parameter_types.len()
        {
            return Err(KernelCallError::Invalid {
                message: "CUDA input layouts or buffer counts differ from the logical signature".to_owned(),
            });
        }
        for layout in &self.input_layouts {
            ryft_core::Permutation::from(layout.clone()).normalize(layout.len())?;
            if self.row_major_layouts && !layout.iter().copied().eq((0..layout.len()).rev()) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` input layouts".to_owned(),
                });
            }
        }
        let mut input_slots = vec![false; inputs];
        let mut output_slots = vec![false; outputs];
        for (binding, (_, shape)) in self.argument_bindings.iter().zip(&self.parameter_types) {
            let slot = match *binding {
                CudaKernelBufferBinding::Input(index) if index < inputs => {
                    if self.input_layouts[index].len() != shape.len() {
                        return Err(KernelCallError::Invalid {
                            message: "CUDA input layout rank differs from its shape".to_owned(),
                        });
                    }
                    &mut input_slots[index]
                }
                CudaKernelBufferBinding::Output(index) if index < outputs => &mut output_slots[index],
                _ => {
                    return Err(KernelCallError::Invalid {
                        message: "CUDA payload references a missing custom call buffer".to_owned(),
                    });
                }
            };
            if std::mem::replace(slot, true) {
                return Err(KernelCallError::Invalid {
                    message: "CUDA payload repeats a custom call buffer".to_owned(),
                });
            }
        }
        // Read-write parameters consume an input and use the corresponding output as their physical pointer.
        if output_slots.contains(&false) || input_slots.iter().filter(|used| !**used).count() > outputs {
            return Err(KernelCallError::Invalid {
                message: "CUDA buffer bindings do not cover the declared signature".to_owned(),
            });
        }
        validate_parameter_mapping(&self.parameters, self.parameter_types.len())?;
        let format = match self.format.as_str() {
            "cubin" => CudaArtifactFormat::Cubin,
            "ptx" => CudaArtifactFormat::Ptx,
            _ => return Err(KernelCallError::Invalid { message: "unsupported CUDA image format".to_owned() }),
        };
        let abi = CudaKernelAbi::new(
            self.abi_schema.clone(),
            self.abi_version,
            self.parameters.iter().map(|parameter| parameter.parameter_type()).collect::<Vec<_>>(),
        )?;
        let launch = CudaKernelLaunchDimensions::new(self.grid, self.block, self.shared_memory_bytes)?;
        Ok(CudaKernelArtifact::new(
            format,
            image.to_vec(),
            self.symbol.clone(),
            self.architecture.clone(),
            launch,
            abi,
        )?)
    }
}

/// Borrowed wire fields from a custom call operation or a native FFI frame.
#[derive(Default)]
struct CudaWireAttributes<'o> {
    /// UTF-8 JSON containing only the launch and signature metadata.
    metadata: Option<&'o [u8]>,

    /// Raw cubin or PTX, independent of its UTF-8 representation.
    image: Option<&'o [u8]>,

    /// ASCII SHA-256 digest of the metadata and the image.
    digest: Option<&'o [u8]>,
}

impl<'o> CudaWireAttributes<'o> {
    /// Selects the three reserved wire fields while rejecting mistyped or duplicate attributes.
    fn insert(&mut self, name: &str, bytes: Option<&'o [u8]>) -> Result<(), KernelCallError> {
        let slot = match name {
            "ryft.cuda.metadata" => &mut self.metadata,
            "ryft.cuda.image" => &mut self.image,
            "ryft.cuda.sha256" => &mut self.digest,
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
        let missing = |name| KernelCallError::Invalid { message: format!("missing CUDA attribute `{name}`") };
        CudaEnvelope::decode(
            self.metadata.ok_or_else(|| missing("ryft.cuda.metadata"))?,
            self.image.ok_or_else(|| missing("ryft.cuda.image"))?,
            self.digest.ok_or_else(|| missing("ryft.cuda.sha256"))?,
        )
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
    /// Registers the runtime user-data type and custom call handler once per PJRT client, preferring staged GPU
    /// custom calls so each call site validates and caches its artifact at instantiation and falling back to stateless
    /// FFI execution callbacks when the plugin does not expose the GPU custom call extension.
    fn register(client: &'static Client<'static>) -> Result<(), ryft_pjrt::Error> {
        static REGISTERED_CLIENTS: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
        let mut registered = REGISTERED_CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
        let client_address = std::ptr::from_ref(client).addr();
        if registered.contains(&client_address) {
            return Ok(());
        }
        client.register_ffi_type(CUDA_RUNTIME_TYPE_NAME, CUDA_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
        let handler = FfiHandler::from(cuda_kernel_handler::<true> as XLA_FFI_Handler);
        let staged = GpuCustomCallTypedHandler::new(Some(handler), None, None, handler, None, FfiHandlerTraits::NONE);
        client.register_ffi_type(
            CUDA_CALL_SITE_TYPE_NAME,
            CUDA_CALL_SITE_TYPE_ID,
            FfiTypeInformation::new(Some(drop_cuda_call_site)),
        )?;
        match client.register_gpu_custom_call(CUDA_KERNEL_CUSTOM_CALL_TARGET, staged) {
            Ok(()) => {}
            Err(ryft_pjrt::Error::Unimplemented { .. } | ryft_pjrt::Error::MissingFunction { .. }) => {
                client.register_ffi_handler(
                    CUDA_KERNEL_CUSTOM_CALL_TARGET,
                    "CUDA",
                    FfiHandler::from(cuda_kernel_handler::<false> as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )?;
            }
            Err(error) => return Err(error),
        }
        registered.insert(client_address);
        Ok(())
    }

    /// Borrows the validated executable state. Older serialized thunks can contain an empty state, in which case XLA
    /// skips instantiation on reload and the caller must decode their attributes before launch.
    fn instantiated<'o>(context: &FfiExecutionContext<'o>) -> Result<Option<&'o Self>, FfiError> {
        match context.state(FfiExecutionStage::Instantiation, CUDA_CALL_SITE_TYPE_ID) {
            Ok(state) => {
                // SAFETY: Only this backend installs a boxed CudaCallSiteState for this stage and type. XLA keeps
                // it alive for the invocation and all executions of the site share the immutable allocation.
                let state = unsafe { state.cast::<CudaCallSiteState>().as_ref() }
                    .ok_or_else(|| FfiError::internal("CUDA call site state is null"))?;
                state.as_ref().map(Some).map_err(Clone::clone)
            }
            Err(FfiError::NotFound { .. } | FfiError::Unimplemented { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Reads all image bytes before trusting the digest. Independent sites can never reuse inconsistent attributes.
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
}

/// Launcher owned by the session and borrowed by native execution contexts. The session waits on its existing
/// execution fences before dropping this object, so cached modules are released while the externally borrowed PJRT
/// client is alive.
struct CudaKernelRuntime {
    /// PJRT client against which this runtime validates invocation meshes.
    client: &'static Client<'static>,

    /// Concrete bounded CUDA module owner.
    launcher: CudaKernelLauncher,
}

impl CudaKernelRuntime {
    /// Loads the driver and idempotently registers the shared handler for this CUDA plugin.
    fn new(client: &'static Client<'static>) -> Result<Self, XlaError> {
        let launcher = client.cuda_kernel_launcher()?;
        CudaCallSite::register(client)?;
        Ok(Self { client, launcher })
    }
}

impl RuntimeExtension for CudaKernelRuntime {
    fn validate(&self, mesh: &DeviceMesh) -> Result<(), XlaError> {
        validate_kernel_participants(self.client, mesh)?;
        Ok(())
    }

    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
        if !std::ptr::eq(self.client, resources.client()) {
            return Err(ryft_xla::RuntimeError::InvalidConfiguration {
                identifier: CUDA_KERNEL_CUSTOM_CALL_TARGET.into(),
                reason: "runtime was initialized for another PJRT client".into(),
            }
            .into());
        }
        // SAFETY: The session owns this stable instance and retains its invocation lease until the whole launch
        // completes, and the handler reads the data only as a `CudaKernelRuntime` under `CUDA_RUNTIME_TYPE_ID`.
        let data = (self as *const Self).cast_mut().cast();
        unsafe { resources.add_ffi_user_data(FfiUserData::new(CUDA_RUNTIME_TYPE_ID, data)) }
    }
}

/// Lazily initializes CUDA launch support for a selected PJRT client.
struct CudaRuntimeProvider;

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
            return Err(ryft_xla::RuntimeError::UnsupportedPlatform {
                identifier: self.identifier().to_owned(),
                platform: platform.into_owned(),
            }
            .into());
        }
        Ok(Arc::new(CudaKernelRuntime::new(client)?))
    }
}

/// Requires one physical pointer per logical parameter. Static scalar arguments occupy their own ABI slots.
fn validate_parameter_mapping(
    parameters: &[CudaKernelParameterBinding],
    logical_count: usize,
) -> Result<(), KernelCallError> {
    let invalid = || KernelCallError::Invalid {
        message: "CUDA pointer mapping must name every logical parameter exactly once".into(),
    };
    let mut seen = vec![false; logical_count];
    for parameter in parameters {
        if let CudaKernelParameterBinding::Array(index) = parameter {
            let slot = seen.get_mut(*index).ok_or_else(invalid)?;
            if *slot {
                return Err(invalid());
            }
            *slot = true;
        }
    }
    if seen.contains(&false) {
        return Err(invalid());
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
    // SAFETY: A successful setter transfers the boxed state to XLA until its registered deleter is called. On
    // failure XLA did not acquire it. The same type ID is used to borrow it on execution.
    match unsafe { context.set_state(FfiExecutionStage::Instantiation, CUDA_CALL_SITE_TYPE_ID, state) } {
        Ok(()) => Ok(()),
        Err(error) => {
            unsafe { drop_cuda_call_site(state) };
            match error {
                FfiError::Unimplemented { .. } => Ok(()),
                _ => Err(error),
            }
        }
    }
}

/// Launches a verified artifact on the invocation stream. Stateless plugins verify every byte on each execution.
fn launch_cuda_kernel<const STAGED: bool>(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let (context, data) = kernel_runtime_data(frame, CUDA_RUNTIME_TYPE_ID, "CUDA")?;
    // SAFETY: The provider installed this type's session runtime, and its invocation lease outlives the launch.
    let runtime = unsafe { &*data.cast::<CudaKernelRuntime>() };
    let instantiated = if STAGED { CudaCallSite::instantiated(&context)? } else { None };
    let local;
    let site = match instantiated {
        Some(site) => site,
        None => {
            local = CudaCallSite::from_frame(frame)?;
            &local
        }
    };
    let envelope = &site.envelope;
    envelope.validate_frame(frame)?;
    let mut buffers = Vec::with_capacity(envelope.argument_bindings.len());
    for (logical, binding) in envelope.argument_bindings.iter().enumerate() {
        let buffer = match *binding {
            CudaKernelBufferBinding::Input(index) => {
                let FfiInput::Buffer { buffer } = frame.input(index)?;
                buffer
            }
            CudaKernelBufferBinding::Output(index) => {
                let FfiOutput::Buffer { buffer } = frame.output(index)?;
                buffer
            }
        };
        validate_kernel_buffer(&buffer, site.buffer_types[logical], &envelope.parameter_types[logical].1, "CUDA")?;
        buffers.push(buffer);
    }
    // SAFETY: Each buffer pointer stays valid for the duration of this handler call, because XLA owns the operand and
    // result buffers of the invocation until the handler returns and the launch below is enqueued on the invocation
    // stream.
    let arguments = envelope
        .parameters
        .iter()
        .map(|parameter| match *parameter {
            CudaKernelParameterBinding::Array(index) => unsafe { buffers[index].cuda_kernel_argument() },
            CudaKernelParameterBinding::I32(value) => Ok(CudaKernelArgument::Scalar(CudaScalarValue::I32(value))),
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(FfiError::from)?;
    // SAFETY: XLA owns buffer readiness, functional aliasing, and the invocation stream. The CUDA owner checks context,
    // device, graph capture, and canonical launch limits, and session completion retains modules through all queued
    // work.
    let launch = unsafe { context.cuda_kernel_launch(arguments) }.map_err(FfiError::from)?;
    unsafe { runtime.launcher.launch(&site.artifact, &launch) }.map_err(FfiError::from)
}

/// Typed XLA FFI entry point for the shared CUDA artifact launcher.
unsafe extern "C" fn cuda_kernel_handler<const STAGED: bool>(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    let state_type_id = if STAGED { CUDA_CALL_SITE_TYPE_ID } else { FfiTypeId::UNKNOWN };
    // SAFETY: XLA supplies a call frame that outlives this invocation.
    unsafe {
        handle_ffi_call(frame, state_type_id, |frame| match frame.stage() {
            FfiExecutionStage::Instantiation if STAGED => instantiate_cuda_kernel(frame),
            FfiExecutionStage::Execution => launch_cuda_kernel::<STAGED>(frame),
            _ => Ok(()),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::ffi::c_void;
    #[cfg(feature = "cuda-13")]
    use std::sync::Arc;

    use indoc::formatdoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayIrOperation, ArrayType, Context, CustomCallBatching, DataType, DimensionBounds,
        DimensionFromScalarOperation, DimensionVariable, Layout, Placeholder, ProgramBuilder, ReferenceRead,
        ReferenceWrite, StagedFunction, TiledLayout,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelDefinition, KernelParameter,
        KernelParameterAccess, KernelSchedule, VerifiedKernel, whole_array_parameter,
    };
    use ryft_pjrt::extensions::ffi::{
        XLA_FFI_Api, XLA_FFI_ArgType_BUFFER, XLA_FFI_AttrType_STRING, XLA_FFI_Buffer, XLA_FFI_ByteSpan,
        XLA_FFI_DataType_S32, XLA_FFI_DataType_TOKEN, XLA_FFI_RetType_BUFFER, XLA_FFI_State_Get_Args,
        XLA_FFI_State_Set_Args,
    };
    use ryft_xla::{
        Array, CompilationOptions, CompiledKernel, Constant, KernelAotBundle, KernelAotError, KernelCompilerBinding,
        KernelExecutionFacts, KernelTarget, LoweringOptions, Operation as XlaOperation, Platform,
        ProgramLoweringExtension, RuntimeError, RuntimeExtensions, Session, Value,
    };

    #[cfg(feature = "cuda-13")]
    use ryft_core::{
        Add, CompilationCacheDomain, CompilationTracer, Device, LogicalMesh, MeshAxis, MeshAxisType, OneLike,
        ProjectedValue,
    };
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};
    #[cfg(feature = "cuda-13")]
    use ryft_xla::{FromPjrt, stage_kernel};

    use crate::{CudaKernelParameterType, CudaScalarType};

    use super::*;

    /// Supplies an existing artifact to exercise bundle compilation and loading through their public paths.
    struct ReadyCompiler(CudaKernelArtifact);

    /// Allows the host and CUDA test plugins to compile the ready image fixture.
    struct FixtureTarget;

    impl KernelTarget for FixtureTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            let _ = facts;
            Ok(())
        }
    }

    impl KernelCompiler for ReadyCompiler {
        type Target = FixtureTarget;
        type Options = ();
        type Output = CudaKernelArtifact;
        type Error = Infallible;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &FixtureTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }

        fn configuration_key(
            &self,
            target: &FixtureTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
            let _ = (target, options, schedule);
            Ok(Sha256::digest(self.0.bytes()).to_vec())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &FixtureTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(self.0.clone())
        }
    }

    /// A scalar identity with a functional read-write alias and no external reference slot.
    pub(super) fn definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Ready artifact fixture constructed solely from the platform runtime's public types.
    fn artifact(parameters: Vec<CudaKernelParameterType>) -> CudaKernelArtifact {
        CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            b".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry identity(.param .u64 data) { ret; }\n"
                .to_vec(),
            "identity",
            "compute_90",
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap(),
            CudaKernelAbi::new("fixture.pointer", 1, parameters).unwrap(),
        )
        .unwrap()
    }

    /// Returns the validated metadata of a fresh call.
    fn envelope(operation: &CustomCallOperation) -> CudaEnvelope {
        CudaEnvelope::from_operation(operation).unwrap().0
    }

    /// Rebuilds the call with a matching digest so validation reaches the selected metadata field.
    fn with_envelope(original: &CustomCallOperation, envelope: &CudaEnvelope) -> CustomCallOperation {
        let (_, artifact) = CudaEnvelope::from_operation(original).unwrap();
        let operation = CustomCallOperation::new(original.target_name(), original.output_types().to_vec())
            .with_input_output_alias(0, 0)
            .unwrap();
        envelope.attach(operation, artifact.bytes()).unwrap()
    }

    /// Returns the metadata, PTX text and digest as rendered by the StableHLO string printer.
    fn printed_payload(operation: &CustomCallOperation) -> (String, String, String) {
        let (envelope, artifact) = CudaEnvelope::from_operation(operation).unwrap();
        let metadata = serde_json::to_string(&envelope).unwrap();
        let image = std::str::from_utf8(artifact.bytes()).unwrap().replace('\n', "\\0A");
        (metadata.replace('"', "\\22"), image, CudaEnvelope::digest(metadata.as_bytes(), artifact.bytes()))
    }

    /// Provides a native call frame whose attribute storage and stage state live for the callback.
    fn with_cuda_test_frame(fields: &[(&str, &[u8])], test: impl FnOnce(&FfiCallFrame<'_>)) {
        /// The test invoke context points to a single slot with the same ownership transfer as XLA's state setter.
        unsafe extern "C" fn set(arguments: *mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error {
            let arguments = unsafe { &*arguments };
            unsafe { *arguments.context.cast::<*mut c_void>() = arguments.state };
            std::ptr::null_mut()
        }

        /// Returns the immutable slot installed while this call site was instantiated.
        unsafe extern "C" fn get(arguments: *mut XLA_FFI_State_Get_Args) -> *mut XLA_FFI_Error {
            let arguments = unsafe { &mut *arguments };
            arguments.state = unsafe { *arguments.context.cast::<*mut c_void>() };
            std::ptr::null_mut()
        }

        let mut name_spans = fields.iter().map(|(name, _)| XLA_FFI_ByteSpan::from(name)).collect::<Vec<_>>();
        let mut value_spans = fields
            .iter()
            .map(|(_, value)| XLA_FFI_ByteSpan { ptr: value.as_ptr().cast(), len: value.len() })
            .collect::<Vec<_>>();
        let mut names = name_spans.iter_mut().map(std::ptr::from_mut).collect::<Vec<_>>();
        let mut values = value_spans.iter_mut().map(|value| std::ptr::from_mut(value).cast()).collect::<Vec<_>>();
        let mut types = vec![XLA_FFI_AttrType_STRING; fields.len()];
        let mut state: *mut c_void = std::ptr::null_mut();
        // The C structs contain numbers, nullable pointers, and optional callbacks. All pointees outlive the test.
        let mut api: XLA_FFI_Api = unsafe { std::mem::zeroed() };
        api.struct_size = size_of_val(&api);
        api.XLA_FFI_State_Set = Some(set);
        api.XLA_FFI_State_Get = Some(get);
        let mut raw: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        raw.struct_size = size_of_val(&raw);
        raw.api = &api;
        raw.context = (&raw mut state).cast();
        raw.attributes.struct_size = size_of_val(&raw.attributes);
        raw.attributes.size = fields.len() as i64;
        raw.attributes.names = names.as_mut_ptr();
        raw.attributes.types = types.as_mut_ptr();
        raw.attributes.attributes = values.as_mut_ptr();
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        test(&frame);
        if !state.is_null() {
            unsafe { drop_cuda_call_site(state) };
        }
    }

    /// Expected StableHLO for a scalar read-write call with one aliased result.
    fn scalar_call_module(target: &str, configuration: &str) -> String {
        let layout = "[dense<> : tensor<0xindex>]";
        let alias = "#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, \
                     operand_tuple_indices = []>";
        let abi = format!(
            "api_version = 4 : i32, backend_config = {{{configuration}}}, operand_layouts = {layout}, \
                           output_operand_aliases = [{alias}], result_layouts = {layout}"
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
        // and reports that the invoking session did not supply its runtime, before the artifact can launch.
        let mut unannotated = CustomCallOperation::new(raw.target_name(), raw.output_types().to_vec())
            .with_input_layouts(raw.input_layouts().iter().cloned())
            .with_input_output_alias(0, 0)
            .unwrap();
        for (name, attribute) in raw.attributes() {
            if name != ryft_xla::RUNTIME_REQUIREMENTS_ATTRIBUTE {
                unannotated = unannotated.with_attribute(name, attribute.clone());
            }
        }
        let unchecked = StagedFunction::<Session, Type, Type>::stage(
            move |_, _, input| Ok(ryft_core::CustomCall::custom_call(&unannotated, [&input])?.remove(0)),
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
            matches!(result,
            Err(XlaError::Pjrt(ryft_pjrt::Error::InvalidArgument { ref message, .. }))
                if message.contains("missing session CUDA runtime")),
            "{result:?}"
        );

        // Calling the loaded executable directly through PJRT also reaches the registered handler without a context.
        let native = unchecked.program().executable();
        let device = native.addressable_devices()?.remove(0);
        let buffer = input.device_shard(device.id()?).unwrap().buffer().unwrap().clone();
        let inputs = [ryft_pjrt::ExecutionInput { buffer, donatable: false }];
        let arguments = ryft_pjrt::ExecutionDeviceInputs { inputs: &inputs, ..Default::default() };
        let result = native
            .execute(vec![arguments], vec![], 0, None, None, None, None, &[])
            .and_then(|execution| execution.block_until_ready());
        assert!(matches!(result,
            Err(ryft_pjrt::Error::InvalidArgument { ref message, .. })
                if message.contains("missing session CUDA runtime")));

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
    fn test_ffi_error_from_cuda_error() {
        assert!(matches!(FfiError::from(Error::invalid_argument("invalid buffer")),
            FfiError::InvalidArgument { message, .. } if message == "invalid buffer"));
        assert!(matches!(FfiError::from(Error::unavailable("device busy")),
            FfiError::Unavailable { message, .. } if message == "device busy"));
        assert!(matches!(FfiError::from(Error::integration("stream missing")),
            FfiError::FailedPrecondition { message, .. } if message == "stream missing"));
        assert!(matches!(FfiError::from(Error::internal("invalid driver response")),
            FfiError::Internal { message, .. } if message == "invalid driver response"));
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
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0]);
        assert_eq!(adapter.parameters(), &[CudaKernelParameterBinding::Array(0)]);
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_parameters() {
        let parameters = vec![
            CudaKernelParameterBinding::I32(4),
            CudaKernelParameterBinding::Array(0),
            CudaKernelParameterBinding::I32(1),
        ];
        let adapter = CudaKernelCustomCallAdapter::from_parameters("ryft.test.ready".to_owned(), parameters.clone());
        assert_eq!(adapter.parameters(), parameters);
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let output = artifact(vec![
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
        ]);
        let compiled = CompiledKernel::from_output(&verified, b"static strides", &output, &adapter).unwrap();
        let (decoded, decoded_artifact) =
            CudaKernelCustomCallAdapter::from_custom_call(&verified, compiled.custom_call()).unwrap();
        assert_eq!(decoded, adapter);
        assert_eq!(decoded_artifact.abi(), output.abi());
        assert_eq!(decoded.argument_bindings(&verified).unwrap(), vec![CudaKernelBufferBinding::Output(0)]);
        let changed = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready".to_owned(),
            vec![
                CudaKernelParameterBinding::I32(5),
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::I32(1),
            ],
        );
        assert_ne!(
            <CudaKernelCustomCallAdapter as KernelCustomCallAdapter<CudaKernelArtifact>>::configuration_key(&adapter)
                .unwrap(),
            <CudaKernelCustomCallAdapter as KernelCustomCallAdapter<CudaKernelArtifact>>::configuration_key(&changed)
                .unwrap(),
        );
        assert!(matches!(
            adapter.custom_call(&verified, &artifact(vec![CudaKernelParameterType::DevicePointer])),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA artifact ABI does not match the declared parameter mapping",
        ));
        let missing = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready".to_owned(),
            vec![CudaKernelParameterBinding::I32(0)],
        );
        assert!(matches!(
            missing.custom_call(&verified, &output),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA pointer mapping must name every logical parameter exactly once",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_with_row_major_layouts() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let original = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0]);
        let adapter = original.clone().with_row_major_layouts(true);
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        let (decoded, _) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
        assert_eq!(decoded, adapter);
        assert_ne!(
            <CudaKernelCustomCallAdapter as KernelCustomCallAdapter<CudaKernelArtifact>>::configuration_key(&original)
                .unwrap(),
            <CudaKernelCustomCallAdapter as KernelCustomCallAdapter<CudaKernelArtifact>>::configuration_key(&adapter)
                .unwrap(),
        );
        assert_eq!(adapter.with_row_major_layouts(false), original);

        // The layout contract applies to caller-registered CUDA targets as well as the built-in target.
        let (metadata, image, digest) = printed_payload(&operation);
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.clone().into());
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
        let template = definition();
        let definition: KernelDefinition = KernelDefinition::trace(template.operation().clone(), |(references, _)| {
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
        .unwrap();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let adapter =
            CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]).with_assertions(true);
        let compiled = CompiledKernel::from_output(&verified, b"checked index", &artifact, &adapter).unwrap();
        assert_eq!(compiled.custom_call().effect_class(), Some(EffectClass::OrderedAssertion));
        let (decoded, _) = CudaKernelCustomCallAdapter::from_custom_call(&verified, compiled.custom_call()).unwrap();
        assert_eq!(decoded, adapter);
        let without_assertions = adapter.with_assertions(false);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"checked index", &artifact, &without_assertions),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0]);
        let compiled = CompiledKernel::from_output(&verified, b"ready configuration", &artifact, &adapter).unwrap();
        assert!(compiled.custom_call().runtime_requirements().unwrap().is_empty());
        let (decoded_adapter, decoded) =
            CudaKernelCustomCallAdapter::from_custom_call(&verified, compiled.custom_call()).unwrap();
        assert_eq!(decoded_adapter, adapter);
        assert_eq!(adapter.argument_bindings(&verified).unwrap(), vec![CudaKernelBufferBinding::Output(0)]);
        assert_eq!(decoded.bytes(), artifact.bytes());
        assert_eq!(decoded.abi(), artifact.abi());
        assert_eq!(decoded.launch_dimensions(), artifact.launch_dimensions());
        assert_eq!(decoded.target_architecture(), artifact.target_architecture());
        assert_eq!(decoded.symbol(), artifact.symbol());
        let roundtrip =
            CompiledKernel::from_output(&verified, b"ready configuration", &decoded, &decoded_adapter).unwrap();
        assert_eq!(roundtrip.custom_call().to_string(), compiled.custom_call().to_string());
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
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let other = VerifiedKernel::new(&other, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".into(), vec![0]);
        let raw = adapter.custom_call(&verified, &artifact).unwrap();
        assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&other, &raw).unwrap().0, adapter);
        let compiled = CompiledKernel::from_output(&verified, b"fixture", &artifact, &adapter).unwrap();
        let call = compiled.custom_call();
        let adapter_key =
            <CudaKernelCustomCallAdapter as KernelCustomCallAdapter<CudaKernelArtifact>>::configuration_key(&adapter)
                .unwrap();
        assert_eq!(validate_custom_call_identity(call, &verified, Some((b"fixture", &adapter_key))), Ok(()));
        assert_eq!(
            validate_custom_call_identity(call, &verified, Some((b"other", &adapter_key))),
            Err(KernelCallError::Invalid {
                message: "kernel configuration digest differs from the expected binding".into()
            })
        );
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&other, call),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition"
        ));
        for (removed, replacement, message) in [
            ("ryft.kernel.semantic", None, "incomplete or mistyped kernel identity annotations"),
            (
                "ryft.kernel.configuration",
                Some(CustomCallAttribute::String("malformed".into())),
                "invalid SHA-256 kernel identity annotation",
            ),
            ("ryft.kernel.schema", Some(CustomCallAttribute::I64(2)), "unsupported kernel identity schema `2`"),
        ] {
            let mut changed = raw.clone();
            for (name, value) in call.attributes().iter().filter(|(name, _)| name.starts_with("ryft.kernel.")) {
                if name != removed {
                    changed = changed.with_attribute(name, value.clone());
                } else if let Some(value) = replacement.clone() {
                    changed = changed.with_attribute(name, value);
                }
            }
            assert!(matches!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &changed),
                Err(KernelCallError::Invalid { message: actual }) if actual == message));
        }
        let vectorized = raw.with_batching(CustomCallBatching::Vectorized);
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &vectorized),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA custom call signature differs from its verified kernel"
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_input_layouts() {
        let row = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let column = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".into(), vec![0, 1]);
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer; 2]);
        for (layout, order, other) in [(None, "[1, 0]", &column), (Some(column.clone()), "[0, 1]", &row)] {
            let array = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout.clone());
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(array.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
            let verified = VerifiedKernel::new(&definition, 1).unwrap();
            let compiled = CompiledKernel::from_output(&verified, b"layout", &artifact, &adapter).unwrap();
            let operation = compiled.custom_call();
            assert_eq!(operation.input_layouts(), &[layout.clone(), layout.clone()]);
            assert_eq!(CudaKernelCustomCallAdapter::from_custom_call(&verified, operation).unwrap().0, adapter);
            let changed = operation.clone().with_input_layouts([Some(other.clone()), layout.clone()]);
            assert!(matches!(
                CudaKernelCustomCallAdapter::from_custom_call(&verified, &changed),
                Err(KernelCallError::Invalid { message })
                    if message == "CUDA input layout differs from its verified kernel"
            ));
            if layout.is_none() {
                for layouts in [vec![], vec![Some(row.clone()), Some(row.clone())]] {
                    let equivalent = operation.clone().with_input_layouts(layouts);
                    assert_eq!(
                        CudaKernelCustomCallAdapter::from_custom_call(&verified, &equivalent).unwrap().0,
                        adapter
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
            let permutation = format!("dense<{order}> : tensor<2xindex>");
            assert!(module.contains(&format!("operand_layouts = [{permutation}, {permutation}]")), "{module}");
            assert!(module.contains(&format!("result_layouts = [{permutation}]")), "{module}");
            assert!(module.contains("operand_index = 1"), "{module}");
        }
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_rejects_corruption() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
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
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        let original = adapter.custom_call(&verified, &artifact(vec![CudaKernelParameterType::DevicePointer])).unwrap();
        let rejection =
            |operation: &CustomCallOperation| match CudaKernelCustomCallAdapter::from_custom_call(&verified, operation)
            {
                Err(KernelCallError::Invalid { message }) => message,
                result => panic!("expected an invalid envelope, got {result:?}"),
            };

        let missing = CustomCallOperation::new(original.target_name(), original.output_types().to_vec());
        assert_eq!(rejection(&missing), "missing CUDA attribute `ryft.cuda.metadata`");

        let mut version = envelope(&original);
        version.version = 2;
        assert_eq!(rejection(&with_envelope(&original, &version)), "unsupported CUDA custom call schema `2`");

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
            "CUDA buffer bindings do not cover the declared signature"
        );

        let mut token = envelope(&original);
        token.assertions = true;
        assert_eq!(
            rejection(&with_envelope(&original, &token)),
            "CUDA input layouts or buffer counts differ from the logical signature"
        );

        let mut row_major = envelope(&original);
        row_major.row_major_layouts = true;
        row_major.parameter_types[0].1 = vec![2, 3];
        row_major.input_layouts[0] = vec![0, 1];
        assert_eq!(
            rejection(&with_envelope(&original, &row_major)),
            "CUDA row-major ABI requires minor-to-major `[rank - 1, ..., 0]` input layouts",
        );

        let mut shape = envelope(&original);
        shape.parameter_types[0].1 = vec![0];
        assert_eq!(
            rejection(&with_envelope(&original, &shape)),
            "CUDA parameters require stored FFI buffers with nonzero extents"
        );

        let mut non_canonical = envelope(&original);
        non_canonical.parameter_types[0].0 = "s32".to_owned();
        assert_eq!(rejection(&with_envelope(&original, &non_canonical)), "CUDA buffer element type is not canonical");

        let mut element = envelope(&original);
        element.parameter_types[0].0 = "f6e2m3fn".to_owned();
        assert_eq!(rejection(&with_envelope(&original, &element)), "invalid XLA FFI data type `f6e2m3fn`");

        let mut buffer = envelope(&original);
        buffer.argument_bindings[0] = CudaKernelBufferBinding::Output(1);
        assert_eq!(
            rejection(&with_envelope(&original, &buffer)),
            "CUDA payload references a missing custom call buffer",
        );

        let mut bindings = envelope(&original);
        bindings.argument_bindings[0] = CudaKernelBufferBinding::Input(0);
        bindings.output_count = 0;
        assert_eq!(
            rejection(&with_envelope(&original, &bindings)),
            "CUDA buffer bindings differ from the logical kernel signature",
        );

        let mut metadata = envelope(&original);
        metadata.parameter_types[0].1 = vec![4];
        assert_eq!(
            rejection(&with_envelope(&original, &metadata)),
            "CUDA custom call signature differs from its verified kernel",
        );
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_argument_bindings() {
        let template = definition();
        let mapping = template.operation().parameters()[0].mapping().clone();
        let scalar = ArrayType::scalar(DataType::I32);
        let parameters =
            [KernelParameterAccess::ReadWrite, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .into_iter()
                .map(|access| KernelParameter::new(scalar.clone(), access, mapping.clone()).unwrap())
                .collect();
        let operation = KernelCallOperation::new(template.operation().grid().clone(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[1].read()?)?;
            references[2].write(&references[1].read()?)
        })
        .unwrap();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![2, 0, 1]);
        assert_eq!(
            adapter.argument_bindings(&verified).unwrap(),
            vec![
                CudaKernelBufferBinding::Output(0),
                CudaKernelBufferBinding::Input(1),
                CudaKernelBufferBinding::Output(1),
            ],
        );
        let duplicate = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0, 0, 1]);
        assert!(matches!(
            duplicate.argument_bindings(&verified),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA pointer mapping must name every logical parameter exactly once",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        let compiled = CompiledKernel::from_output(&verified, b"identity", &artifact, &adapter).unwrap();
        let (metadata, image, digest) = printed_payload(compiled.custom_call());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = "307c235a7a0ddb9cd3dd904b887f81efb241181c2426f66d5ef091d87ecbb055";
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.clone().into());
        let output = builder.add_instruction(compiled.custom_call().clone(), vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda"))).unwrap();
        let (module, boundary_mapping, requirements) = lowered.into_parts();
        let wire = format!(
            r#"ryft.cuda.image = "{image}", ryft.cuda.metadata = "{metadata}", ryft.cuda.sha256 = "{digest}""#,
        );
        let identity = format!(r#"ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = 1 : i64, "#,);
        let wire = format!(r#"{wire}, {identity}ryft.kernel.semantic = "{semantic}""#);
        assert_eq!(module, scalar_call_module("ryft.kernel.cuda", &wire));
        assert_eq!(requirements.as_ref(), &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)]);
        assert!(!boundary_mapping.has_effects());
        assert!(!boundary_mapping.requires_assertion_handler());
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_buffer_types() {
        for (array, message) in [
            (ArrayType::scalar(DataType::F6E2M3FN), "CUDA FFI cannot represent element type `f6e2m3fn`"),
            (ArrayType::new_static(DataType::I32, [0]), "CUDA pointer arguments require nonempty arrays"),
        ] {
            let declaration = whole_array_parameter(array, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![declaration]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
            let verified = VerifiedKernel::new(&definition, 1).unwrap();
            let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
            let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".into(), vec![0]);
            assert!(matches!(adapter.custom_call(&verified, &artifact),
                Err(KernelCallError::Invalid { message: actual }) if actual == message));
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
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        assert!(matches!(
            adapter.custom_call(&verified, &artifact(vec![CudaKernelParameterType::DevicePointer])),
            Err(KernelCallError::Invalid { message })
                if message == "CUDA pointer arguments require stored device arrays",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_rejects_physical_mapping() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let pointer = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let invalid = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![1]);
        assert!(matches!(invalid.custom_call(&verified, &pointer), Err(KernelCallError::Invalid { message })
            if message == "CUDA pointer mapping must name every logical parameter exactly once"));
        let scalar = artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0]);
        assert!(matches!(adapter.custom_call(&verified, &scalar), Err(KernelCallError::Invalid { message })
            if message == "CUDA artifact ABI does not match the declared parameter mapping"));
    }

    #[test]
    fn test_runtime_provider() {
        // SAFETY: This test only inspects the provider or requests initialization on the CPU.
        let provider = unsafe { runtime_provider() };
        assert_eq!(provider.identifier(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        assert!(extensions.identifiers().any(|identifier| identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_runtime_provider_initialize() {
        let client = Platform::Cpu.client(None).unwrap();
        // SAFETY: This test only inspects the provider or requests initialization on the CPU.
        let provider = unsafe { runtime_provider() };
        assert!(matches!(
            provider.initialize(client, &RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)),
            Err(XlaError::Runtime(RuntimeError::UnsupportedPlatform { identifier, platform }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET && platform == "cpu",
        ));
        let requirement = RuntimeRequirement::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, 2).unwrap();
        assert!(matches!(provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_runtime_provider_cuda_kernel_execution_and_persistence() -> Result<(), XlaError> {
        /// The qualification call must recover the exact image during execution. The stateless fallback cannot
        /// satisfy this callback, so a passing device test establishes that staged state works on the selected plugin.
        unsafe extern "C" fn require_instantiated_site(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: PJRT owns the frame and the image state was installed by the production instantiate callback.
            unsafe {
                ryft_xla::kernels::handle_ffi_call(raw, CUDA_CALL_SITE_TYPE_ID, |frame| {
                    if frame.stage() == FfiExecutionStage::Execution {
                        let context = frame.context()?;
                        let site = CudaCallSite::instantiated(&context)?.ok_or_else(|| {
                            FfiError::failed_precondition("CUDA plugin did not instantiate the call site")
                        })?;
                        if site.artifact.symbol() != "increment" {
                            return Err(FfiError::internal("CUDA plugin returned another call site's artifact"));
                        }
                        // The result aliases the initialized input. This probe only inspects immutable metadata.
                        return site.envelope.validate_frame(frame);
                    }
                    Ok(())
                })
            }
        }

        /// Hand-authored artifact fixture admitted only for the exact verified scalar increment body.
        struct IncrementCompiler {
            artifact: CudaKernelArtifact,
            semantic: String,
        }

        /// PTX fixture target requiring the actual CUDA platform, FFI ABI, and supported device architecture.
        struct IncrementTarget;

        impl KernelTarget for IncrementTarget {
            fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
                let supported_devices = !facts.devices().is_empty()
                    && facts.devices().iter().all(|device| match device.attributes().get("compute_capability") {
                        Some(ryft_pjrt::Value::String(capability)) => capability
                            .split('.')
                            .next()
                            .and_then(|major| major.parse::<usize>().ok())
                            .is_some_and(|major| major >= 8),
                        _ => false,
                    });
                if !facts.platform_name().eq_ignore_ascii_case("cuda")
                    || !facts.has_ffi_extension()
                    || facts.pjrt_version().major != ryft_pjrt::VERSION.major
                    || facts.pjrt_version().minor < ryft_pjrt::VERSION.minor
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

        impl KernelCompiler for IncrementCompiler {
            type Target = IncrementTarget;
            type Options = ();
            type Output = CudaKernelArtifact;
            type Error = Infallible;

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

        if std::env::var("RYFT_TEST_EXECUTION_PLATFORM").ok().as_deref() != Some("cuda-13") {
            return Ok(());
        }
        let client = Platform::Cuda.client(Some(ClientOptions::GPU(GpuClientOptions {
            platform: Some(GpuPlatform::CUDA),
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            ..Default::default()
        })))?;
        let device = client.addressable_devices()?.into_iter().next().expect("the selected CUDA plugin has no devices");
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?,
            vec![Device::from_pjrt(device)?],
        )?;

        // Sessions execute the custom calls only when their runtime extensions include the CUDA kernel runtime.
        let session = || {
            // SAFETY: Both sessions execute only the one-pointer scalar increment below and its local reload.
            // All submissions use PJRT-owned buffers and neither session captures graphs on the shared context.
            let provider = unsafe { runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
            Session::builder().client(client).runtime_extensions(extensions).build().unwrap()
        };
        let producer = session();
        let definition: KernelDefinition =
            KernelDefinition::trace(definition().operation().clone(), |(references, _)| {
                let value = ProjectedValue::new(references[0].read()?, ArrayType::scalar(DataType::I32));
                references[0].write(value.add(&value.one_like()?)?.value())?;
                Ok(())
            })
            .unwrap();

        // The observable scalar increment must execute through the handler. Keeping inputs live verifies that XLA
        // preserves functional array semantics while supplying an initialized aliased writable result.
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry increment(.param .u64 data) {\n\
              .reg .b64 pointer;\n.reg .b32 value;\nld.param.u64 pointer, [data];\nld.global.u32 value, [pointer];\n\
              add.u32 value, value, 1;\nst.global.u32 [pointer], value;\nret;\n}\n"
                .to_vec(),
            "increment",
            "compute_80",
            CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
            CudaKernelAbi::new("ryft.kernel.pointer", 1, vec![CudaKernelParameterType::DevicePointer]).unwrap(),
        )
        .unwrap();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let raw = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0])
            .custom_call(&verified, &artifact)
            .unwrap();
        let probe_target = "ryft.test.cuda.instantiated";
        client.register_ffi_type(
            CUDA_CALL_SITE_TYPE_NAME,
            CUDA_CALL_SITE_TYPE_ID,
            FfiTypeInformation::new(Some(drop_cuda_call_site)),
        )?;
        client.register_gpu_custom_call(
            probe_target,
            GpuCustomCallTypedHandler::new(
                Some(FfiHandler::from(cuda_kernel_handler::<true> as XLA_FFI_Handler)),
                None,
                None,
                FfiHandler::from(require_instantiated_site as XLA_FFI_Handler),
                None,
                FfiHandlerTraits::NONE,
            ),
        )?;
        let probe_call =
            CudaKernelCustomCallAdapter::new(probe_target.to_owned(), vec![0]).custom_call(&verified, &artifact)?;
        let probe = StagedFunction::<Session, Type, Type>::stage(
            move |_, _, input| Ok(ryft_core::CustomCall::custom_call(&probe_call, [&input])?.remove(0)),
            vec![],
            Type::Array(ArrayType::scalar(DataType::I32)),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .lower(&producer)?
        .compile(&producer)?;
        let compiler = KernelCompilerBinding::new(
            IncrementCompiler { artifact, semantic: definition.semantic_key().unwrap() },
            IncrementTarget,
            (),
            KernelSchedule::default(),
            CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]),
            1,
        )
        .unwrap();
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                Ok(stage_kernel(inputs[0].context(), &definition, &inputs)?)
            },
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(compiler),
        )
        .unwrap();
        let lowered = staged.lower(&producer).unwrap();
        let invocation = lowered.lowered_program().invocation();
        assert!(
            invocation
                .runtime_requirements()
                .iter()
                .any(|requirement| requirement.identifier() == "ryft.kernel.cuda")
        );
        assert!(!invocation.boundary_mapping().has_effects());

        let compiled = lowered.compile(&producer).unwrap();
        let input =
            Array::from_host_buffer(&producer, ArrayType::scalar(DataType::I32), None, None, 42i32.to_ne_bytes())
                .unwrap();
        let Value::Array(probe_output) = probe.executable().execute(&producer, Value::Array(input.clone()))? else {
            panic!("expected a scalar array")
        };
        assert_eq!(probe_output.copy_to_host()?.elements::<i32>()?, vec![42]);
        let outputs = compiled.executable().execute(&producer, vec![Value::Array(input.clone())]).unwrap();
        let bytes = producer.serialize_program(compiled.program()).unwrap().unwrap();

        // Native registration is shared by both sessions. An annotated program still requires this session's own
        // provider before a native executable can load, including when the executable was previously serialized.
        let unprivileged = Session::builder().client(client).build()?;
        assert!(matches!(lowered.compile(&unprivileged),
            Err(XlaError::Runtime(RuntimeError::MissingProvider { identifier }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
        assert!(matches!(unprivileged.deserialize_program(lowered.lowered_program(), &bytes),
            Err(XlaError::Runtime(RuntimeError::MissingProvider { identifier }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));

        let restored_session = session();
        let restored = restored_session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        assert!(
            restored
                .invocation()
                .runtime_requirements()
                .iter()
                .any(|requirement| requirement.identifier() == "ryft.kernel.cuda")
        );
        let restored = compiled.executable().with_compiled_program(Arc::new(restored));

        let restored_outputs = restored.execute(&restored_session, vec![outputs[0].clone()]).unwrap();
        for (value, expected) in [(&Value::Array(input.clone()), 42), (&outputs[0], 43), (&restored_outputs[0], 44)] {
            let Value::Array(array) = value else { panic!("expected an array output") };
            assert_eq!(array.copy_to_host().unwrap().elements::<i32>().unwrap(), vec![expected]);
        }
        drop(outputs);
        drop(restored_outputs);

        // Both sessions retain their native launchers until the final queued execution completes, even though
        // neither this call's outputs nor the session's public handles are retained by the caller.
        drop(compiled.executable().execute(&producer, vec![Value::Array(input.clone())]).unwrap());
        drop(restored.execute(&restored_session, vec![Value::Array(input.clone())]).unwrap());
        check_missing_cuda_runtime(&unprivileged, &raw, &input)?;
        drop(input);
        drop(restored_session);
        drop(producer);
        Ok(())
    }

    #[test]
    fn test_cuda_envelope_large_image_and_transport_limits() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        let small = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let mut oversized = envelope(&adapter.custom_call(&verified, &small).unwrap());
        oversized.symbol = "\"".repeat(CudaEnvelope::MAXIMUM_METADATA_BYTES / 2);
        assert!(matches!(
            oversized.attach(CustomCallOperation::new("test", vec![]), &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call metadata exceeds 1 MiB"
        ));

        let mut image = crate::tests::test_cubin(100, &[]);
        image.resize(33 * 1024 * 1024, 255);
        let artifact = crate::tests::test_artifact_with_bytes(image, vec![CudaKernelParameterType::DevicePointer]);
        let operation = adapter.custom_call(&verified, &artifact).unwrap();
        assert!(matches!(
            operation.attributes().iter().find(|(name, _)| name == "ryft.cuda.image"),
            Some((_, CustomCallAttribute::Bytes(image))) if image.as_slice() == artifact.bytes()
        ));

        // The same valid embedding fails its AOT transport before native compilation. Run the lowering on
        // CPU so this test can check the escaped StableHLO without a CUDA driver, plugin or executable.
        drop(operation);
        let binding = KernelCompilerBinding::new(
            ReadyCompiler(artifact),
            FixtureTarget,
            (),
            KernelSchedule::default(),
            adapter,
            1,
        )
        .unwrap();
        let session = Session::builder().client(Platform::Cpu.client(None).unwrap()).build().unwrap();
        let options = CompilationOptions::new(session.mesh([]).unwrap()).with_kernel_compiler_binding(binding);
        assert!(matches!(
            KernelAotBundle::compile(&definition, &session, options, 1),
            Err(KernelAotError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));

        let image = vec![0; CudaEnvelope::MAXIMUM_IMAGE_BYTES + 1];
        let metadata = vec![0; CudaEnvelope::MAXIMUM_METADATA_BYTES + 1];
        assert_eq!(CudaEnvelope::validate_size(&metadata[1..], &image[1..]), Ok(()));
        assert!(matches!(
            CudaEnvelope::decode(&metadata, &[], &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call metadata exceeds 1 MiB"
        ));
        assert!(matches!(
            CudaEnvelope::decode(&[], &image, &[]),
            Err(KernelCallError::Invalid { message }) if message == "CUDA custom call image exceeds 64 MiB"
        ));
    }

    #[test]
    fn test_cuda_envelope_decode_rejects_mismatched_image_before_and_after_valid_image() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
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
            with_cuda_test_frame(&fields, |frame| {
                assert_eq!(instantiate_cuda_kernel(frame), Ok(()));
                let context = frame.context().unwrap();
                if bytes == image {
                    let site = CudaCallSite::instantiated(&context).unwrap().unwrap();
                    assert_eq!(site.artifact.bytes(), image);
                    assert!(std::ptr::eq(site, CudaCallSite::instantiated(&context).unwrap().unwrap()));
                } else {
                    assert!(matches!(
                        CudaCallSite::instantiated(&context),
                        Err(FfiError::InvalidArgument { message, .. })
                            if message == "invalid kernel custom call: CUDA payload digest mismatch"
                    ));
                }
            });
        }
    }

    #[test]
    fn test_cuda_envelope_validate_frame() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter =
            CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]).with_assertions(true);
        let operation =
            adapter.custom_call(&verified, &artifact(vec![CudaKernelParameterType::DevicePointer])).unwrap();
        let envelope = envelope(&operation);

        // All C fields are integers or pointers, so zero initialization is valid. Only buffer metadata is read, because
        // these frames deliberately have no API, execution context, device allocation, or initialized runtime.
        let validate = |input_count, output_count, input_type, output_type, missing_input, rank| {
            let mut array: XLA_FFI_Buffer = unsafe { std::mem::zeroed() };
            let mut dimensions = [4i64];
            array.struct_size = size_of_val(&array);
            array.data_type = XLA_FFI_DataType_S32;
            array.rank = rank;
            array.dimensions = dimensions.as_mut_ptr();
            let mut input: XLA_FFI_Buffer = unsafe { std::mem::zeroed() };
            input.struct_size = size_of::<XLA_FFI_Buffer>();
            input.data_type = input_type;
            let mut output: XLA_FFI_Buffer = unsafe { std::mem::zeroed() };
            output.struct_size = size_of::<XLA_FFI_Buffer>();
            output.data_type = output_type;
            let mut input_types = [XLA_FFI_ArgType_BUFFER; 2];
            let mut output_types = [XLA_FFI_RetType_BUFFER; 2];
            let mut inputs = [(&raw mut array).cast(), (&raw mut input).cast()];
            let mut outputs = [std::ptr::null_mut(), (&mut output as *mut XLA_FFI_Buffer).cast()];
            if missing_input {
                inputs[1] = std::ptr::null_mut();
            }
            let mut raw: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
            raw.struct_size = size_of::<XLA_FFI_CallFrame>();
            raw.args.struct_size = size_of_val(&raw.args);
            raw.args.size = input_count;
            raw.args.types = input_types.as_mut_ptr();
            raw.args.args = inputs.as_mut_ptr();
            raw.rets.struct_size = size_of_val(&raw.rets);
            raw.rets.size = output_count;
            raw.rets.types = output_types.as_mut_ptr();
            raw.rets.rets = outputs.as_mut_ptr();
            // The frame and all metadata pointees remain alive until validation returns.
            let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
            envelope.validate_frame(&frame)
        };
        assert_eq!(validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false, 0), Ok(()));
        assert!(matches!(
            validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false, 1),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "CUDA buffer rank differs from its declared input layout",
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
        let verified = VerifiedKernel::new(&kernel, 1).unwrap();
        let raw = CudaKernelCustomCallAdapter::new(target.to_owned(), vec![0])
            .custom_call(&verified, &artifact(vec![CudaKernelParameterType::DevicePointer]))?;
        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), None, None, 42i32.to_ne_bytes())?;
        check_missing_cuda_runtime(&session, &raw, &input)
    }
}
