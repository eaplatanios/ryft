//! XLA integration of CUDA artifacts, including custom call construction, payload reconstruction, and execution.
//!
//! [`CudaKernelCustomCallAdapter`] turns a ready [`CudaKernelArtifact`] into an XLA custom call. The versioned payload
//! records the artifact and its array and scalar Application Binary Interface (ABI).
//! [`CudaKernelCustomCallAdapter::from_custom_call`] reconstructs and validates that payload before native loading.
//! Construction and validation are available on hosts without CUDA. The optional `cutile` feature adds
//! [`CuTileCustomCallAdapter`], which uses the same CUDA payload and launch path.
//!
//! Calls with the [`CUDA_KERNEL_CUSTOM_CALL_TARGET`] target require the CUDA kernel runtime, which loads the system
//! CUDA driver, registers the shared native handler with the PJRT plugin, and launches artifacts on the invocation's
//! stream. Sessions do not install it by default. Add [`runtime_provider`] to the session's runtime extensions:
//!
//! ```ignore
//! use ryft_xla::{RuntimeExtensions, Session};
//!
//! let extensions = RuntimeExtensions::new().with_provider(ryft_cuda::xla::runtime_provider())?;
//! let session = Session::builder().client(client).runtime_extensions(extensions).build()?;
//! ```
//!
//! The lower-level [`ClientExtension`], [`FfiBufferExtension`], and [`FfiExecutionContextExtension`] adapt PJRT clients
//! and XLA FFI resources to this crate's [`CudaKernelLauncher`] for handlers that launch artifacts themselves.

use std::sync::Arc;

use ryft_core::{
    CustomCallAttribute, CustomCallOperation, DataType, DeviceMesh, EffectClass, Memory, Operation, Typed,
};
use ryft_kernels::{KernelParameterAccess, VerifiedKernel};
use ryft_pjrt::Client;
use ryft_pjrt::extensions::ffi::{
    FfiAttribute, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput,
    FfiOutput, FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_xla::kernels::dense_memory_layouts;
use ryft_xla::kernels::distributed::validate_kernel_participants;
use ryft_xla::{
    CustomCallOperationExtension, Error as XlaError, ExecutionResources, KernelCustomCallAdapter,
    KernelCustomCallError, RuntimeExtension, RuntimeProvider, RuntimeRequirement, ToPjrt, Type,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArgument, CudaKernelArtifact, CudaKernelLaunchDimensions,
    CudaKernelLauncher, CudaKernelParameterType, CudaScalarType, CudaScalarValue, Error,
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

/// Name of the native type through which the built-in CUDA artifact handler recovers its session runtime.
const CUDA_RUNTIME_TYPE_NAME: &str = "ryft.kernel.cuda.runtime";

/// Explicit native type ID registered under [`CUDA_RUNTIME_TYPE_NAME`] and used to look up the session runtime.
const CUDA_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUDA_RUNTIME_TYPE_NAME);

// Preserve concrete CUDA errors as platform errors.
impl From<Error> for KernelCustomCallError {
    fn from(error: Error) -> Self {
        Self::Platform(Box::new(error))
    }
}

impl From<Error> for XlaError {
    fn from(error: Error) -> Self {
        Self::custom(error)
    }
}

/// Custom call buffer supplying one logical CUDA array parameter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaKernelBufferBinding {
    /// Read-only custom call operand at the specified index.
    Input(usize),

    /// Writable custom call result at the specified index, including read-write aliased results.
    Output(usize),
}

/// Physical CUDA argument supplied by a logical array or an exact static scalar.
///
/// Array indices refer to [`KernelCallOperation::parameters`](ryft_kernels::KernelCallOperation::parameters),
/// including read-write parameters. Scalars are copied into each launch frame and never read from device memory.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaKernelParameterBinding {
    /// Device address of the indexed logical kernel parameter.
    Array(usize),

    /// Static signed 32-bit argument, including compiler-declared shape and stride values.
    I32(i32),
}

impl CudaKernelParameterBinding {
    /// Returns the canonical CUDA ABI type required by this physical argument.
    fn parameter_type(self) -> CudaKernelParameterType {
        match self {
            Self::Array(_) => CudaKernelParameterType::DevicePointer,
            Self::I32(_) => CudaKernelParameterType::Scalar(CudaScalarType::I32),
        }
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
/// Other target names select explicitly registered handlers with the
/// same payload contract. Artifact and custom call construction alone do not establish the safety of executable code.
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

    /// Reconstructs and validates a serialized CUDA artifact and its argument mapping before any native loading.
    /// Unknown versions, corruption, invalid canonical artifact metadata, and disagreement with the verified
    /// logical signature or buffer mapping are rejected. This does not invoke a compiler or load native code.
    pub fn from_custom_call<Extension: Operation<Type = Type>>(
        kernel: &VerifiedKernel<'_, Extension>,
        operation: &CustomCallOperation,
    ) -> Result<(Self, CudaKernelArtifact), KernelCustomCallError> {
        let attribute = |name: &str| {
            let values = operation.attributes().iter().filter(|(key, _)| key == name).collect::<Vec<_>>();
            match values.as_slice() {
                [(_, CustomCallAttribute::String(value))] => Ok(value.as_str()),
                _ => Err(KernelCustomCallError::Invalid {
                    message: format!("expected exactly one string attribute `{name}`"),
                }),
            }
        };
        let payload = attribute("ryft.cuda.payload")?;
        let digest = attribute("ryft.cuda.sha256")?;
        if hex::encode(Sha256::digest(payload.as_bytes())) != digest {
            return Err(KernelCustomCallError::Invalid { message: "cuda payload digest mismatch".to_owned() });
        }
        let envelope: CudaEnvelope = serde_json::from_str(payload)?;
        if envelope.version != 1 {
            return Err(KernelCustomCallError::Invalid {
                message: format!("unsupported CUDA custom call schema `{}`", envelope.version),
            });
        }
        if envelope.argument_bindings.len() != envelope.parameter_types.len() {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda buffer binding count differs from its physical ABI".to_owned(),
            });
        }
        for binding in &envelope.argument_bindings {
            let valid = match binding {
                CudaKernelBufferBinding::Input(index) => *index < envelope.input_count,
                CudaKernelBufferBinding::Output(index) => *index < operation.output_types().len(),
            };
            if !valid {
                return Err(KernelCustomCallError::Invalid {
                    message: "cuda payload references a missing custom-call buffer".to_owned(),
                });
            }
        }
        let adapter = Self::from_parameters(operation.target_name().to_owned(), envelope.parameters.clone())
            .with_row_major_layouts(envelope.row_major_layouts)
            .with_assertions(envelope.assertions);
        if adapter.argument_bindings(kernel)? != envelope.argument_bindings {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda buffer bindings differ from the logical kernel signature".to_owned(),
            });
        }
        let artifact = envelope.artifact()?;
        let expected = adapter.custom_call(kernel, &artifact)?;
        if operation.effect_class() != expected.effect_class()
            || operation.output_types() != expected.output_types()
            || operation.input_output_aliases() != expected.input_output_aliases()
            || expected.attributes().iter().any(|attribute| !operation.attributes().contains(attribute))
        {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda custom-call signature differs from its verified kernel".to_owned(),
            });
        }
        Ok((adapter, artifact))
    }

    /// Requires dense row-major layouts for all logical buffers, including arrays without an explicit layout.
    /// This is part of the compiler ABI and is preserved through executable serialization.
    pub fn with_row_major_layouts(mut self, required: bool) -> Self {
        self.row_major_layouts = required;
        self
    }

    /// Declares that the native artifact implements every ordered assertion in the verified body. XLA supplies
    /// trailing input and result tokens, while the shared CUDA handler submits work on the invocation stream. Device
    /// failures propagate through the existing fence over the whole execution, and tokens are never passed as kernel
    /// arguments.
    pub fn with_assertions(mut self, enabled: bool) -> Self {
        self.assertions = enabled;
        self
    }

    /// Returns the physical argument sources in CUDA ABI order.
    pub fn parameters(&self) -> &[CudaKernelParameterBinding] {
        &self.parameters
    }

    /// Resolves each logical array, in declaration order, to the existing custom call input and result buffer slots.
    /// Writable arguments use results so input liveness and donation remain XLA's ordinary functional alias policy.
    pub fn argument_bindings<Extension: Operation<Type = Type>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<Vec<CudaKernelBufferBinding>, KernelCustomCallError> {
        let mut sorted = self
            .parameters
            .iter()
            .filter_map(|parameter| match parameter {
                CudaKernelParameterBinding::Array(index) => Some(*index),
                CudaKernelParameterBinding::I32(_) => None,
            })
            .collect::<Vec<_>>();
        sorted.sort_unstable();
        if sorted != (0..kernel.definition().operation().parameters().len()).collect::<Vec<_>>() {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda pointer mapping must name every logical parameter exactly once".to_owned(),
            });
        }
        let mut input = 0;
        let mut output = 0;
        let logical = kernel
            .definition()
            .operation()
            .parameters()
            .iter()
            .map(|parameter| match parameter.access() {
                KernelParameterAccess::ReadOnly => {
                    let binding = CudaKernelBufferBinding::Input(input);
                    input += 1;
                    binding
                }
                KernelParameterAccess::WriteOnly => {
                    let binding = CudaKernelBufferBinding::Output(output);
                    output += 1;
                    binding
                }
                KernelParameterAccess::ReadWrite => {
                    let binding = CudaKernelBufferBinding::Output(output);
                    input += 1;
                    output += 1;
                    binding
                }
            })
            .collect::<Vec<_>>();
        Ok(logical)
    }
}

impl<Extension: Operation<Type = Type>> KernelCustomCallAdapter<CudaKernelArtifact, Extension>
    for CudaKernelCustomCallAdapter
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
        Ok(serde_json::to_vec(&(2u32, &self.target_name, &self.parameters, self.row_major_layouts, self.assertions))?)
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CudaKernelArtifact,
    ) -> Result<CustomCallOperation, KernelCustomCallError> {
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda custom call adapter requires scalar prefetch specialization".to_owned(),
            });
        }
        let argument_bindings = self.argument_bindings(kernel)?;
        if output.abi().parameters()
            != self.parameters.iter().map(|parameter| parameter.parameter_type()).collect::<Vec<_>>()
        {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda artifact ABI does not match the declared parameter mapping".to_owned(),
            });
        }
        for parameter in logical.parameters() {
            if parameter.r#type().memory() != Memory::Device
                || matches!(parameter.r#type().data_type(), DataType::Zero | DataType::Token)
            {
                return Err(KernelCustomCallError::Invalid {
                    message: "cuda pointer arguments require stored device arrays".to_owned(),
                });
            }
            if parameter.r#type().static_shape().is_none() {
                return Err(KernelCustomCallError::Invalid {
                    message: "cuda pointer arguments require static logical array shapes".to_owned(),
                });
            }
        }
        if self.row_major_layouts {
            let inputs = logical
                .parameters()
                .iter()
                .filter(|parameter| parameter.access() != KernelParameterAccess::WriteOnly)
                .map(|parameter| parameter.r#type().into_owned())
                .collect::<Vec<_>>();
            let outputs = logical
                .parameters()
                .iter()
                .filter(|parameter| parameter.access() != KernelParameterAccess::ReadOnly)
                .map(|parameter| parameter.r#type().into_owned())
                .collect::<Vec<_>>();
            dense_memory_layouts(&inputs, &outputs, "cuda kernel")?;
        }
        let launch = output.launch_dimensions();
        let envelope = CudaEnvelope {
            version: 1,
            format: match output.format() {
                CudaArtifactFormat::Cubin => "cubin",
                CudaArtifactFormat::Ptx => "ptx",
            }
            .to_owned(),
            image: output.bytes().to_vec(),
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
            input_count: logical
                .parameters()
                .iter()
                .filter(|parameter| parameter.access() != KernelParameterAccess::WriteOnly)
                .count()
                + usize::from(self.assertions),
            output_count: logical
                .parameters()
                .iter()
                .filter(|parameter| parameter.access() != KernelParameterAccess::ReadOnly)
                .count()
                + usize::from(self.assertions),
            parameter_types: logical
                .parameters()
                .iter()
                .map(|parameter| {
                    let array_type = parameter.r#type();
                    (
                        array_type.data_type().to_pjrt().to_string(),
                        array_type.static_shape().unwrap().dimensions().to_vec(),
                    )
                })
                .collect(),
        };
        let payload = serde_json::to_string(&envelope)?;
        let mut operation = CustomCallOperation::new(
            self.target_name.clone(),
            logical
                .parameters()
                .iter()
                .filter(|parameter| parameter.access() != KernelParameterAccess::ReadOnly)
                .map(|parameter| parameter.r#type().into_owned())
                .collect(),
        )
        .with_attribute("ryft.cuda.sha256", hex::encode(Sha256::digest(payload.as_bytes())))
        .with_attribute("ryft.cuda.payload", payload);
        if self.assertions {
            operation = operation.with_effect_class(EffectClass::OrderedAssertion);
        }
        for (output, input) in logical.aliases() {
            operation = operation.with_input_output_alias(input, output)?;
        }
        if self.target_name == CUDA_KERNEL_CUSTOM_CALL_TARGET {
            operation = operation
                .with_runtime_requirements([RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)])
                .map_err(|error| KernelCustomCallError::Invalid { message: error.to_string() })?;
        }
        Ok(operation)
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
/// loads the system CUDA driver, and registers the shared native handler with the PJRT plugin.
pub fn runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(CudaRuntimeProvider)
}

/// Versioned XLA persistence envelope. Canonical CUDA objects are reconstructed through their own validators.
/// Fields serialize the existing artifact and launch metadata without introducing a second runtime representation.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CudaEnvelope {
    /// Envelope decoder version, which stays at 1 until the first release. Earlier development payloads are rejected
    /// by their contents, because unknown fields are denied.
    version: u32,

    /// Canonical image format.
    format: String,

    /// Owned image bytes.
    image: Vec<u8>,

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

    /// Exact FFI operand count, including entering read-write arrays and an optional trailing assertion token.
    input_count: usize,

    /// Exact FFI result count, including updated read-write arrays and an optional trailing assertion token.
    output_count: usize,
}

impl CudaEnvelope {
    /// Checks physical FFI counts and trailing assertion tokens before accessing the execution context.
    fn validate_frame(&self, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.input_count() != self.input_count || frame.output_count() != self.output_count {
            return Err(FfiError::invalid_argument("cuda frame buffer counts differ from the declared signature"));
        }
        if self.assertions {
            let FfiInput::Buffer { buffer: input } = frame.input(self.input_count - 1)?;
            let FfiOutput::Buffer { buffer: output } = frame.output(self.output_count - 1)?;
            if input.element_type() != FfiBufferType::Token || output.element_type() != FfiBufferType::Token {
                return Err(FfiError::invalid_argument("cuda assertion ABI requires trailing input and result tokens"));
            }
        }
        Ok(())
    }

    /// Reconstructs the canonical driver artifact after validating the versioned envelope.
    fn artifact(&self) -> Result<CudaKernelArtifact, KernelCustomCallError> {
        if self.version != 1 || self.argument_bindings.len() != self.parameter_types.len() {
            return Err(KernelCustomCallError::Invalid {
                message: "invalid cuda custom call schema or parameter count".to_owned(),
            });
        }
        if self.assertions && (self.input_count == 0 || self.output_count == 0) {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda assertion ABI requires trailing input and result tokens".to_owned(),
            });
        }
        let mut order = self
            .parameters
            .iter()
            .filter_map(|parameter| match parameter {
                CudaKernelParameterBinding::Array(index) => Some(*index),
                CudaKernelParameterBinding::I32(_) => None,
            })
            .collect::<Vec<_>>();
        order.sort_unstable();
        if order != (0..self.parameter_types.len()).collect::<Vec<_>>() {
            return Err(KernelCustomCallError::Invalid {
                message: "cuda parameter order is not a permutation".to_owned(),
            });
        }
        let format = match self.format.as_str() {
            "cubin" => CudaArtifactFormat::Cubin,
            "ptx" => CudaArtifactFormat::Ptx,
            _ => return Err(KernelCustomCallError::Invalid { message: "unsupported cuda image format".to_owned() }),
        };
        let abi = CudaKernelAbi::new(
            self.abi_schema.clone(),
            self.abi_version,
            self.parameters.iter().map(|parameter| parameter.parameter_type()).collect::<Vec<_>>(),
        )?;
        let launch = CudaKernelLaunchDimensions::new(self.grid, self.block, self.shared_memory_bytes)?;
        Ok(CudaKernelArtifact::new(
            format,
            self.image.clone(),
            self.symbol.clone(),
            self.architecture.clone(),
            launch,
            abi,
        )?)
    }
}

/// Launcher owned by the session and borrowed by native execution contexts. The session waits on its existing
/// execution fences before dropping this object, so cached modules are released while the externally borrowed PJRT
/// client is alive.
struct CudaKernelRuntime {
    /// PJRT client against which this runtime validates invocation meshes.
    client: &'static Client<'static>,

    /// Existing driver owner, including its canonical bounded module cache and cleanup reporting.
    launcher: CudaKernelLauncher,
}

impl CudaKernelRuntime {
    /// Loads the driver and idempotently registers the shared handler for this CUDA plugin.
    fn new(client: &'static Client<'static>) -> Result<Self, XlaError> {
        let launcher = client.cuda_kernel_launcher()?;
        client.register_ffi_type(CUDA_RUNTIME_TYPE_NAME, CUDA_RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;
        client.register_ffi_handler(
            CUDA_KERNEL_CUSTOM_CALL_TARGET,
            "CUDA",
            FfiHandler::from(cuda_kernel_handler as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?;
        Ok(Self { client, launcher })
    }
}

impl RuntimeExtension for CudaKernelRuntime {
    fn validate(&self, mesh: &DeviceMesh) -> Result<(), XlaError> {
        validate_kernel_participants(self.client, mesh)?;
        Ok(())
    }

    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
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
        if !client.platform_name()?.eq_ignore_ascii_case("cuda") {
            return Err(XlaError::custom(KernelCustomCallError::Invalid {
                message: "cuda artifact calls require a cuda platform".to_owned(),
            }));
        }
        Ok(Arc::new(CudaKernelRuntime::new(client)?))
    }
}

/// Decodes one ready artifact and submits it on the invocation's current CUDA stream.
fn launch_cuda_kernel(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let mut payload = None;
    let mut digest = None;
    for attribute in frame.attributes() {
        let (name, attribute) = attribute?;
        if name == "ryft.cuda.payload" || name == "ryft.cuda.sha256" {
            let FfiAttribute::String { string } = attribute else {
                return Err(FfiError::invalid_argument("cuda payload attributes must be strings"));
            };
            let slot = if name == "ryft.cuda.payload" { &mut payload } else { &mut digest };
            if slot.replace(string).is_some() {
                return Err(FfiError::invalid_argument("duplicate cuda payload attribute"));
            }
        }
    }
    let payload = payload.ok_or_else(|| FfiError::invalid_argument("missing cuda payload"))?;
    if digest != Some(hex::encode(Sha256::digest(payload.as_bytes())).as_str()) {
        return Err(FfiError::invalid_argument("cuda payload digest mismatch"));
    }
    let envelope: CudaEnvelope =
        serde_json::from_str(payload).map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    let artifact = envelope.artifact().map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    envelope.validate_frame(frame)?;
    let context = frame.context()?;
    let data = context.user_data(CUDA_RUNTIME_TYPE_ID)?.data;
    if data.is_null() {
        return Err(FfiError::invalid_argument("missing session cuda runtime"));
    }
    // SAFETY: The only producer is this runtime's preparation hook. The session retains its stable allocation through
    // every execution of the whole program, including calls whose output handles were dropped.
    let runtime = unsafe { &*data.cast::<CudaKernelRuntime>() };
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
        let (element_type, dimensions) = &envelope.parameter_types[logical];
        if buffer.element_type().to_string() != *element_type
            || buffer
                .dimensions()
                .iter()
                .map(|&value| usize::try_from(value))
                .collect::<Result<Vec<_>, _>>()
                .ok()
                .as_ref()
                != Some(dimensions)
        {
            return Err(FfiError::invalid_argument("cuda buffer differs from its declared element type or shape"));
        }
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
        .map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    // SAFETY: XLA owns buffer readiness, functional aliasing, and the invocation stream. The CUDA owner checks context,
    // device, graph capture, and canonical launch limits, and session completion retains modules through all queued
    // work.
    let launch =
        unsafe { context.cuda_kernel_launch(arguments) }.map_err(|error| FfiError::internal(error.to_string()))?;
    unsafe { runtime.launcher.launch(&artifact, &launch) }.map_err(|error| FfiError::internal(error.to_string()))
}

/// Typed XLA FFI entry point for the shared CUDA artifact launcher.
unsafe extern "C" fn cuda_kernel_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA passes a valid call frame that outlives this invocation.
    let frame = match unsafe { FfiCallFrame::from_c_api(frame) } {
        Ok(frame) => frame,
        Err(_) => return std::ptr::null_mut(),
    };
    if frame.register_metadata(FfiTypeId::UNKNOWN) || frame.stage() != FfiExecutionStage::Execution {
        return std::ptr::null_mut();
    }
    match launch_cuda_kernel(&frame) {
        Ok(()) => std::ptr::null_mut(),
        Err(error) => match frame.api() {
            // SAFETY: The API belongs to the invocation, which takes ownership of the returned error.
            Ok(api) => unsafe { error.to_c_api(api) },
            Err(_) => std::ptr::null_mut(),
        },
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-13")]
    use std::convert::Infallible;
    #[cfg(feature = "cuda-13")]
    use std::sync::Arc;

    use indoc::formatdoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayIrOperation, ArrayType, Context, DataType, DimensionBounds, DimensionFromScalarOperation,
        DimensionVariable, Placeholder, ProgramBuilder, ReferenceRead, ReferenceWrite,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelParameter, VerifiedKernel, whole_array_parameter,
    };
    use ryft_pjrt::extensions::ffi::{
        XLA_FFI_ArgType_BUFFER, XLA_FFI_Buffer, XLA_FFI_DataType_S32, XLA_FFI_DataType_TOKEN, XLA_FFI_RetType_BUFFER,
    };
    use ryft_xla::{
        CompiledKernel, Constant, LoweringOptions, Operation as XlaOperation, Platform, ProgramLoweringExtension,
        RuntimeError, RuntimeExtensions,
    };

    #[cfg(feature = "cuda-13")]
    use ryft_core::{
        Add, CompilationCacheDomain, CompilationTracer, Device, LogicalMesh, MeshAxis, MeshAxisType, OneLike,
        ProjectedValue, StagedFunction,
    };
    #[cfg(feature = "cuda-13")]
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};
    #[cfg(feature = "cuda-13")]
    use ryft_xla::{
        Array, CompilationOptions, FromPjrt, KernelCompilerBinding, KernelExecutionFacts, KernelTarget, Session, Value,
        stage_kernel,
    };

    use super::*;

    /// A scalar identity with a functional read-write alias and no external reference slot.
    fn definition() -> KernelDefinition {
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

    /// Decodes the envelope in the payload attribute of `operation`.
    fn envelope(operation: &CustomCallOperation) -> CudaEnvelope {
        let payload = operation
            .attributes()
            .iter()
            .find_map(|(name, attribute)| match (name.as_str(), attribute) {
                ("ryft.cuda.payload", CustomCallAttribute::String(payload)) => Some(payload),
                _ => None,
            })
            .unwrap();
        serde_json::from_str(payload).unwrap()
    }

    /// Rebuilds `original` around `envelope`, with a matching digest so that only the envelope contents are invalid.
    fn with_envelope(original: &CustomCallOperation, envelope: &CudaEnvelope) -> CustomCallOperation {
        let payload = serde_json::to_string(envelope).unwrap();
        CustomCallOperation::new(original.target_name(), original.output_types().to_vec())
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute("ryft.cuda.sha256", hex::encode(Sha256::digest(payload.as_bytes())))
            .with_attribute("ryft.cuda.payload", payload)
    }

    /// Returns the payload of `operation` as StableHLO prints it inside a string attribute, and its digest.
    fn printed_payload(operation: &CustomCallOperation) -> (String, String) {
        let payload = serde_json::to_string(&envelope(operation)).unwrap();
        (payload.replace('"', "\\22"), hex::encode(Sha256::digest(payload.as_bytes())))
    }

    #[test]
    fn test_kernel_custom_call_error_from_error() {
        let error = KernelCustomCallError::from(Error::integration("missing CUDA context"));
        assert_eq!(error.to_string(), "missing CUDA context");
        assert!(matches!(
            error,
            KernelCustomCallError::Platform(error) if matches!(
                error.downcast_ref::<Error>(),
                Some(Error::Integration { message, .. }) if message == "missing CUDA context",
            ),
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
    fn test_cuda_kernel_parameter_binding_parameter_type() {
        assert_eq!(CudaKernelParameterBinding::Array(3).parameter_type(), CudaKernelParameterType::DevicePointer);
        assert_eq!(
            CudaKernelParameterBinding::I32(-4).parameter_type(),
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
        );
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
            Err(KernelCustomCallError::Invalid { message })
                if message == "cuda artifact ABI does not match the declared parameter mapping",
        ));
        let missing = CudaKernelCustomCallAdapter::from_parameters(
            "ryft.test.ready".to_owned(),
            vec![CudaKernelParameterBinding::I32(0)],
        );
        assert!(matches!(
            missing.custom_call(&verified, &output),
            Err(KernelCustomCallError::Invalid { message })
                if message == "cuda pointer mapping must name every logical parameter exactly once",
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
    fn test_cuda_kernel_custom_call_adapter_from_custom_call_rejects_corruption() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let operation = CustomCallOperation::new("ryft.test.ready", vec![])
            .with_attribute("ryft.cuda.payload", "{}")
            .with_attribute("ryft.cuda.sha256", "corrupted");
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation),
            Err(KernelCustomCallError::Invalid { message }) if message == "cuda payload digest mismatch",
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
                Err(KernelCustomCallError::Invalid { message }) => message,
                result => panic!("expected an invalid envelope, got {result:?}"),
            };

        let missing = CustomCallOperation::new(original.target_name(), original.output_types().to_vec());
        assert_eq!(rejection(&missing), "expected exactly one string attribute `ryft.cuda.payload`");

        let mut version = envelope(&original);
        version.version = 2;
        assert_eq!(rejection(&with_envelope(&original, &version)), "unsupported CUDA custom call schema `2`");

        // The envelope first had version 1 while it carried `parameter_order`, which `parameters`, `row_major_layouts`,
        // and `assertions` later replaced. A payload of that earlier format names the current version again, and it
        // must still be rejected by its contents.
        let mut historical = serde_json::to_value(envelope(&original)).unwrap();
        let fields = historical.as_object_mut().unwrap();
        for field in ["parameters", "row_major_layouts", "assertions"] {
            fields.remove(field);
        }
        fields.insert("parameter_order".to_owned(), serde_json::json!([0]));
        assert_eq!(fields["version"], serde_json::json!(1));
        let payload = historical.to_string();
        let historical = CustomCallOperation::new(original.target_name(), original.output_types().to_vec())
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute("ryft.cuda.sha256", hex::encode(Sha256::digest(payload.as_bytes())))
            .with_attribute("ryft.cuda.payload", payload);
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, &historical),
            Err(KernelCustomCallError::Payload(error))
                if error.to_string().starts_with("unknown field `parameter_order`"),
        ));

        let mut count = envelope(&original);
        count.argument_bindings.push(CudaKernelBufferBinding::Input(0));
        assert_eq!(
            rejection(&with_envelope(&original, &count)),
            "cuda buffer binding count differs from its physical ABI",
        );

        let mut buffer = envelope(&original);
        buffer.argument_bindings[0] = CudaKernelBufferBinding::Output(1);
        assert_eq!(
            rejection(&with_envelope(&original, &buffer)),
            "cuda payload references a missing custom-call buffer",
        );

        let mut bindings = envelope(&original);
        bindings.argument_bindings[0] = CudaKernelBufferBinding::Input(0);
        assert_eq!(
            rejection(&with_envelope(&original, &bindings)),
            "cuda buffer bindings differ from the logical kernel signature",
        );

        let mut metadata = envelope(&original);
        metadata.parameter_types[0].1 = vec![4];
        assert_eq!(
            rejection(&with_envelope(&original, &metadata)),
            "cuda custom-call signature differs from its verified kernel",
        );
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
        let (payload, digest) = printed_payload(&operation);
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.clone().into());
        let output = builder.add_instruction(operation, vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda"))).unwrap();
        let (module, _, _) = lowered.into_parts();
        assert_eq!(
            module,
            formatdoc! {r#"
            module {{
              func.func @main(%arg0: tensor<i32>) -> tensor<i32> {{
                %0 = stablehlo.custom_call @ryft.test.ready(%arg0) {{api_version = 4 : i32, backend_config = {{ryft.cuda.payload = "{payload}", ryft.cuda.sha256 = "{digest}"}}, operand_layouts = [dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<> : tensor<0xindex>]}} : (tensor<i32>) -> tensor<i32>
                return %0 : tensor<i32>
              }}
            }}
        "#},
        );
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
            Err(KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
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
            Err(KernelCustomCallError::Invalid { message })
                if message == "cuda pointer mapping must name every logical parameter exactly once",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let artifact = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let adapter = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]);
        let compiled = CompiledKernel::from_output(&verified, b"identity", &artifact, &adapter).unwrap();
        let (payload, digest) = printed_payload(compiled.custom_call());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = "31cb32dbd5d2f6a4a82541f4443af30574ac09c9ef92c26deb583159d519412c";
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<Constant, XlaOperation>::new();
        let input = builder.add_input(scalar.clone().into());
        let output = builder.add_instruction(compiled.custom_call().clone(), vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda"))).unwrap();
        let (module, boundary_mapping, requirements) = lowered.into_parts();
        assert_eq!(
            module,
            formatdoc! {r#"
            module {{
              func.func @main(%arg0: tensor<i32>) -> tensor<i32> {{
                %0 = stablehlo.custom_call @ryft.kernel.cuda(%arg0) {{api_version = 4 : i32, backend_config = {{ryft.cuda.payload = "{payload}", ryft.cuda.sha256 = "{digest}", ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = 1 : i64, ryft.kernel.semantic = "{semantic}"}}, operand_layouts = [dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<> : tensor<0xindex>]}} : (tensor<i32>) -> tensor<i32>
                return %0 : tensor<i32>
              }}
            }}
        "#},
        );
        assert_eq!(requirements.as_ref(), &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)]);
        assert!(!boundary_mapping.has_effects());
        assert!(!boundary_mapping.requires_assertion_handler());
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
            Err(KernelCustomCallError::Invalid { message })
                if message == "cuda pointer arguments require stored device arrays",
        ));
    }

    #[test]
    fn test_cuda_kernel_custom_call_adapter_custom_call_rejects_physical_mapping() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let pointer = artifact(vec![CudaKernelParameterType::DevicePointer]);
        let invalid = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![1]);
        assert!(matches!(invalid.custom_call(&verified, &pointer), Err(KernelCustomCallError::Invalid { message })
            if message == "cuda pointer mapping must name every logical parameter exactly once"));
        let scalar = artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        let adapter = CudaKernelCustomCallAdapter::new("ryft.test.ready".to_owned(), vec![0]);
        assert!(matches!(adapter.custom_call(&verified, &scalar), Err(KernelCustomCallError::Invalid { message })
            if message == "cuda artifact ABI does not match the declared parameter mapping"));
    }

    #[test]
    fn test_runtime_provider() {
        let provider = runtime_provider();
        assert_eq!(provider.identifier(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        assert!(extensions.identifiers().any(|identifier| identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[test]
    fn test_runtime_provider_initialize() {
        let client = Platform::Cpu.client(None).unwrap();
        let provider = runtime_provider();
        let error = provider
            .initialize(client, &RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET))
            .err()
            .unwrap();
        assert!(
            matches!(error.downcast_custom::<KernelCustomCallError>(), Some(KernelCustomCallError::Invalid { message })
            if message == "cuda artifact calls require a cuda platform")
        );
        let requirement = RuntimeRequirement::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, 2).unwrap();
        assert!(matches!(provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == CUDA_KERNEL_CUSTOM_CALL_TARGET));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_runtime_provider_cuda_kernel_execution_and_persistence() {
        /// Hand-authored artifact fixture admitted only for the exact verified scalar increment body.
        struct IncrementCompiler {
            artifact: CudaKernelArtifact,
            semantic: String,
        }

        /// PTX fixture target requiring the actual CUDA platform, FFI ABI, and supported device architecture.
        struct IncrementTarget;

        impl KernelTarget for IncrementTarget {
            fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCustomCallError> {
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
                    return Err(KernelCustomCallError::Invalid {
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

        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices[..1].to_vec(),
        )
        .unwrap();

        // Sessions execute the custom calls only when their runtime extensions include the CUDA kernel runtime.
        let session = || {
            let extensions = RuntimeExtensions::new().with_provider(runtime_provider()).unwrap();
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
        let outputs = compiled.executable().execute(&producer, vec![Value::Array(input.clone())]).unwrap();
        let bytes = producer.serialize_program(compiled.program()).unwrap().unwrap();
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
        drop(input);
        drop(restored_session);
        drop(producer);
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
        let validate = |input_count, output_count, input_type, output_type, missing_input| {
            let mut input: XLA_FFI_Buffer = unsafe { std::mem::zeroed() };
            input.struct_size = size_of::<XLA_FFI_Buffer>();
            input.data_type = input_type;
            let mut output: XLA_FFI_Buffer = unsafe { std::mem::zeroed() };
            output.struct_size = size_of::<XLA_FFI_Buffer>();
            output.data_type = output_type;
            let mut input_types = [XLA_FFI_ArgType_BUFFER; 2];
            let mut output_types = [XLA_FFI_RetType_BUFFER; 2];
            let mut inputs = [std::ptr::null_mut(), (&mut input as *mut XLA_FFI_Buffer).cast()];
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
        assert_eq!(validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false), Ok(()));
        for (inputs, outputs) in [(1, 2), (2, 1), (0, 0), (3, 2)] {
            assert!(matches!(
                validate(inputs, outputs, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, false),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "cuda frame buffer counts differ from the declared signature",
            ));
        }
        for (input, output) in
            [(XLA_FFI_DataType_S32, XLA_FFI_DataType_TOKEN), (XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_S32)]
        {
            assert!(matches!(
                validate(2, 2, input, output, false),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "cuda assertion ABI requires trailing input and result tokens",
            ));
        }
        assert!(matches!(
            validate(2, 2, XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN, true),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "encountered null buffer pointer for XLA FFI input",
        ));
    }
}
