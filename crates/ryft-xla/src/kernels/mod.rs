//! Kernel staging, compilation, and execution in XLA programs.
//!
//! # Staging and Compilation
//!
//! [`stage_kernel`] attaches a kernel call and its body to the surrounding program, where they remain available to
//! batching, control flow, and rematerialization. The body can contain portable operations and [`KernelExtension`]
//! operations enabled by the configured [`KernelCompilerBinding`]. During lowering, XLA uses that binding to compile
//! the body and replace the kernel call with a custom call. The resulting program uses the same executable caching,
//! persistence, and PJRT completion fences as other XLA programs.
//!
//! Platform crates own their compiler outputs and implement the [`KernelCustomCallAdapter`] trait defined here to
//! validate and translate those outputs into custom calls. [`CompiledKernel`] retains the verified source alongside
//! the selected custom call. Use [`CompiledKernel::bind`] to stage a custom call that has already been selected.
//!
//! Differentiation requires an explicit [`stage_kernel_with_jvp`], [`stage_kernel_with_vjp`], or pure
//! [`stage_kernel_with_fallback`] contract, or custom derivative rules retained with [`stage_kernel_with_rules`].
//! Specialize scalar prefetch values with [`KernelDefinition::specialize_prefetch`] before XLA staging, because
//! transforms never read captured device buffers back to the host.
//!
//! Per-shard compilation retains the full sharding metadata and requires inputs to be local to the device. Each axis
//! that an input is sharded over or varies along must be manual and bound by an enclosing shard map with the same axis
//! descriptor. Kernel selection relies on the surrounding program to perform any necessary partitioning and
//! collectives. Verification rejects unsupported operations in portable kernel bodies, including SPMD collectives,
//! before native compilation.
//!
//! Platform crates also supply the [`RuntimeProvider`](crate::RuntimeProvider) implementations that execute their
//! custom calls. Register the platform's provider, such as `ryft_cuda::xla::runtime_provider`, with
//! [`RuntimeExtensions::with_provider`](crate::RuntimeExtensions::with_provider) when configuring the session.
//!
//! ## Example
//!
//! Given a portable kernel with at least one array input and a session configured with the corresponding runtime
//! provider, stage a function, compile it for the selected mesh, and await its outputs.
//!
//! ```no_run
//! # use ryft_core::{DeviceMesh, StagedFunction};
//! # use ryft_kernels::KernelDefinition;
//! # use ryft_xla::{CompilationOptions, Error, KernelCompilerBinding, Session, Type, Value, stage_kernel};
//!
//! fn run_kernel(
//!     session: &Session,
//!     mesh: DeviceMesh,
//!     binding: KernelCompilerBinding,
//!     definition: &KernelDefinition,
//!     inputs: Vec<Value>,
//! ) -> Result<Vec<Value>, Error> {
//!     let options = CompilationOptions::new(mesh).with_kernel_compiler_binding(binding);
//!     let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
//!         |_, _, inputs| Ok(stage_kernel(inputs[0].context(), definition, &inputs)?),
//!         Vec::new(),
//!         definition.operation().input_types(),
//!         options,
//!     )?;
//!     let compiled = staged.lower(session)?.compile(session)?;
//!     compiled.executable().execute_async(session, inputs).r#await()
//! }
//! ```
//!
//! # Tuning
//!
//! [`KernelTuningRequest`] defines a finite, fingerprinted schedule search. Call [`KernelTuner::load`] or
//! [`KernelTuner::run`] explicitly. [`KernelTuner::for_session`] uses the session compilation cache's auxiliary disk
//! storage when configured. Share one tuner per device to serialize measurements, and coordinate other processes and
//! unrelated device workloads separately.
//!
//! Samples measure host submission through completion of the whole [`Execution`](ryft_core::Execution), including
//! dispatch and synchronization. The runner declares any readback included in the measurement. Preparation and warmup
//! count toward the deadline and lie outside the samples. Cancellation and deadlines are cooperative. The runner stops
//! submitting work, retains its buffers, and awaits every submitted invocation. Compare schedules under the measured
//! device and workload conditions.
//!
//! # Ahead-of-Time Deployment
//!
//! For ahead-of-time (AOT) deployment, [`KernelAotBundle::compile`] packages checked portable source, a
//! [`KernelCompilationReport`], StableHLO, compatibility metadata, and the complete serialized XLA executable,
//! including native backend artifacts. The core source codec determines which kernels the bundle can store and
//! reports unsupported source before native compilation. [`KernelAotBundle::from_bytes`] decodes and validates the
//! bundle. [`KernelAotBundle::load`] checks the supplied compiler binding's identity and the live execution
//! environment before loading the executable. This path returns a [`LoadedKernel`] for asynchronous execution
//! without invoking the compiler. Callers can explicitly recompile the retained source if compatibility changes.
//! Load bundles from trusted sources because their checksums detect corruption and provide no producer authentication.
//!
//! # Distributed Execution
//!
//! Native kernel calls require a fixed device mesh whose devices are all addressable by the submitting process.
//! XLA checks the mesh before resharding inputs, donating buffers, or submitting work, including for restored
//! executables and stateful calls. The PJRT [`ExecutionFence`](ryft_pjrt::ExecutionFence) joins completion and
//! asynchronous failures across all participating local devices.
//!
//! The [`DistributedRuntime`](crate::DistributedRuntime) owns compilation agreement. Its
//! [`artifact exchange`](crate::DistributedRuntime::new_compilation_artifact_exchange) addresses every checksummed
//! artifact by its exact persistent compilation key within one launch, so processes may compile programs in different
//! orders. Before receiving an artifact, the follower's [`CompilationCache`](ryft_core::CompilationCache) checks
//! that the leader announced the same key and process count. Callers using the exchange directly can request this
//! check with [`validate_compatibility`](ryft_core::CompilationArtifactExchange::validate_compatibility). The keys
//! include kernel compiler, target, plugin, and topology identities. Native launch still requires a fully addressable
//! local mesh even when processes agree on the artifact.
//!
//! [`DistributedKernel`] provides experimental coordination of local invocations across processes through explicit
//! host transfers. Each participant uses one local device and calls the same kernel with the same compiler
//! configuration in the same order. For each input, the participant identifies the process supplying its value.
//! Transfers use local PJRT downloads and uploads and bounded chunks in the runtime's key-value store, including on
//! CPU. This route supports functional inputs and outputs and rejects external references and observable I/O.
//!
//! [`DistributedKernel::call_async`] blocks for preflight and host transfers before submission, then returns an
//! execution handle that retains the runtime and native fence. Awaiting the handle drives the distributed readiness
//! barrier. Readiness queries report cached terminal results. [`DistributedKernel::call`] submits and awaits the same
//! path. Outputs stay private until all participants advertise successful native completion. A network failure after
//! readiness can still prevent a participant from receiving its outputs.
//!
//! Use a trusted runtime service and cooperative participants. The key-value store allocates returned values before
//! receivers can check their size, and the service retains records for the lifetime of the runtime launch.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use ryft_core::{
    ArrayType, Context, CustomCallAttribute, CustomCallOperation, DataType, EffectClass, Memory, MeshAxis,
    MeshAxisType, Operation, ProgramError, ShardingDimension, TypeError, Typed,
};
use ryft_kernels::{
    KERNEL_KEY_VERSION, KernelCompiler, KernelDefinition, KernelError, KernelExtension as PortableKernelExtension,
    KernelInitializationError, KernelSchedule, NoKernelExtension, VerifiedKernel,
};
use ryft_mlir::dialects::stable_hlo::CustomCallMemoryLayouts;
use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error,
};

use crate::Type;

pub mod aot;
pub mod distributed;
pub mod staging;
pub mod tuning;

pub use aot::{KernelAotBundle, KernelAotError, KernelCompilationReport, LoadedKernel};
pub use distributed::{DistributedKernel, DistributedKernelError, DistributedKernelOptions};
pub use staging::{
    KernelCompilerBinding, KernelDeviceFacts, KernelExecutionFacts, KernelExtension, KernelOperation, KernelTarget,
    stage_kernel, stage_kernel_with_fallback, stage_kernel_with_jvp, stage_kernel_with_rules, stage_kernel_with_vjp,
};
pub use tuning::{
    KernelTuner, KernelTuningBudget, KernelTuningError, KernelTuningRequest, KernelTuningResult, KernelTuningRunner,
    SessionKernelTuningRunner,
};

/// Reserved prefix for Ryft kernel custom call attributes.
const KERNEL_ATTRIBUTE_PREFIX: &str = "ryft.kernel.";

/// Custom-call attribute recording the schema version of a Ryft kernel call.
const KERNEL_SCHEMA_ATTRIBUTE: &str = "ryft.kernel.schema";

/// Custom-call attribute recording the semantic digest of a Ryft kernel.
const KERNEL_SEMANTIC_ATTRIBUTE: &str = "ryft.kernel.semantic";

/// Custom-call attribute recording the digest of the compiler and adapter configurations.
const KERNEL_CONFIGURATION_ATTRIBUTE: &str = "ryft.kernel.configuration";

/// Custom-call attribute recording the serialized provenance of a Ryft kernel.
const KERNEL_PROVENANCE_ATTRIBUTE: &str = "ryft.kernel.provenance";

/// Represents errors produced while compiling a kernel or converting it to an XLA custom call
/// through [`CompiledKernel`]. Converting to [`crate::Error`] preserves the concrete error in
/// [`Error::KernelCall`](crate::Error::KernelCall). Compiler, platform, and JSON sources
/// compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum KernelCustomCallError {
    #[error(transparent)]
    Runtime(#[from] ryft_pjrt::Error),

    #[error(transparent)]
    Platform(Arc<dyn std::error::Error + Send + Sync>),

    #[error(transparent)]
    Payload(Arc<serde_json::Error>),

    #[error("kernel compilation failed: {0}")]
    Compiler(#[source] Arc<dyn std::error::Error + Send + Sync>),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error("invalid kernel custom call: {0}")]
    Definition(#[source] Box<KernelError>),

    #[error("invalid kernel custom call: {0}")]
    Verification(#[source] Box<KernelInitializationError>),

    #[error("invalid kernel custom call: {message}")]
    Invalid { message: String },

    #[error("kernel custom call does not support external effect `{effect}`")]
    UnsupportedEffect { effect: EffectClass },
}

impl From<serde_json::Error> for KernelCustomCallError {
    fn from(error: serde_json::Error) -> Self {
        Self::Payload(Arc::new(error))
    }
}

impl From<KernelError> for KernelCustomCallError {
    fn from(error: KernelError) -> Self {
        Self::Definition(Box::new(error))
    }
}

impl From<KernelInitializationError> for KernelCustomCallError {
    fn from(error: KernelInitializationError) -> Self {
        Self::Verification(Box::new(error))
    }
}

impl PartialEq for KernelCustomCallError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Runtime(left), Self::Runtime(right)) => left == right,
            (Self::Platform(left), Self::Platform(right)) | (Self::Compiler(left), Self::Compiler(right)) => {
                std::ptr::addr_eq(Arc::as_ptr(left), Arc::as_ptr(right))
            }
            (Self::Payload(left), Self::Payload(right)) => Arc::ptr_eq(left, right),
            (Self::Type(left), Self::Type(right)) => left == right,
            (Self::Definition(left), Self::Definition(right)) => left == right,
            (Self::Verification(left), Self::Verification(right)) => left == right,
            (Self::Invalid { message: left }, Self::Invalid { message: right }) => left == right,
            (Self::UnsupportedEffect { effect: left }, Self::UnsupportedEffect { effect: right }) => left == right,
            _ => false,
        }
    }
}

impl Eq for KernelCustomCallError {}

impl Hash for KernelCustomCallError {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Runtime(error) => error.hash(state),
            Self::Platform(error) | Self::Compiler(error) => Arc::as_ptr(error).cast::<()>().hash(state),
            Self::Payload(error) => Arc::as_ptr(error).hash(state),
            Self::Type(error) => error.hash(state),
            Self::Definition(error) => error.hash(state),
            Self::Verification(error) => error.hash(state),
            Self::Invalid { message } => message.hash(state),
            Self::UnsupportedEffect { effect } => effect.hash(state),
        }
    }
}

// TODO(eaplatanios): Review from here onwards.

/// Validates a kernel compiler's typed output and converts it into an XLA custom call.
///
/// Implementations are trusted integration code, so they must validate the output's version, physical argument map,
/// required buffers, target requirements, and serialized payload before returning. The XLA integration supplies the
/// adapter for the compiler's output type, which can stay independent of XLA. Both ready and deferred outputs use
/// this trait, and an adapter for deferred output also validates its native decoder and compiler input schema.
/// Registration and target capability checks must precede native loading or execution.
///
/// [`CompiledKernel`] independently validates the logical signature, operation-local aliases, and effects, adds
/// semantic and compiler identity, and discharges only the reference state that the definition proves local. An adapter
/// must preserve the kernel's logical inputs and outputs and leave reference state discharge to [`CompiledKernel`].
/// An adapter implementing native checked assertions must return precisely [`EffectClass::OrderedAssertion`],
/// preserving their token chain, because the assertions remain observable even when the outputs are unused.
pub trait KernelCustomCallAdapter<Output, Extension: Operation<Type = Type> = NoKernelExtension> {
    /// Returns deterministic bytes covering target names, physical mappings, payload schemas, and plugin ABI facts.
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError>;

    /// Validates the typed output and builds its complete target call, including payload attributes.
    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &Output,
    ) -> Result<CustomCallOperation, KernelCustomCallError>;
}

/// Verified source definition and the canonical custom call built from its compiler output.
///
/// Selection is explicit, and no constructor falls back to another compiler. The retained definition prevents an opaque
/// payload from masquerading as an unverified kernel. Binding emits the selected custom call only after validating
/// the exact logical inputs. Its attributes participate in existing StableHLO-based compilation and persistence keys.
#[derive(Clone, Debug)]
pub struct CompiledKernel<Extension: Operation<Type = Type> = NoKernelExtension> {
    /// Immutable body and boundary verified before compilation and custom call construction.
    definition: KernelDefinition<Extension>,

    /// Canonical array custom call selected for this exact definition and compiler configuration.
    custom_call: CustomCallOperation,
}

impl<Extension> CompiledKernel<Extension>
where
    Extension: PortableKernelExtension,
{
    /// Admits and compiles the verified definition with one explicitly selected compiler, then adapts its typed output.
    /// Compiler configuration is recorded even when it does not alter the emitted native bytes.
    pub fn from_compiler<C, B>(
        kernel: &VerifiedKernel<'_, Extension>,
        compiler: &C,
        target: &C::Target,
        options: &C::Options,
        schedule: &KernelSchedule,
        adapter: &B,
    ) -> Result<Self, KernelCustomCallError>
    where
        C: KernelCompiler<Extension, Error: 'static + Send + Sync>,
        B: KernelCustomCallAdapter<C::Output, Extension>,
    {
        let output = kernel
            .compile(compiler, target, options, schedule)
            .map_err(|error| KernelCustomCallError::Compiler(Arc::new(error)))?;
        let configuration = compiler
            .configuration_key(target, options, schedule)
            .map_err(|error| KernelCustomCallError::Compiler(Arc::new(error)))?;
        Self::from_output(kernel, &configuration, &output, adapter)
    }

    /// Builds a custom call from an available typed output, permitting use with only a runtime when the output format
    /// supports it. `configuration` must be the complete key emitted by the compiler that produced `output`. Before
    /// using this constructor on reloaded output, the caller must validate the persisted adapter, schema, and plugin
    /// compatibility. The resulting custom call identity includes the adapter configuration separately.
    pub fn from_output<Output, B: KernelCustomCallAdapter<Output, Extension>>(
        kernel: &VerifiedKernel<'_, Extension>,
        configuration: &[u8],
        output: &Output,
        adapter: &B,
    ) -> Result<Self, KernelCustomCallError> {
        // The immutable verified definition owns every body reference input and forbids reference constants,
        // captures, consumption, and escaping references. Removing only this local OrderedState is semantic
        // reference discharge at the operation boundary. External effects need a separately supported token ABI.
        // The effects of the verified kernel include the assertions of mappings that may fail, which the custom call
        // must preserve like assertions of the body. They exclude the assertion that keeps a call alive until its
        // static qualification completes, which the verification of `kernel` has discharged.
        let effects = kernel.effects();
        if effects.has_explicit_ordered_state() {
            return Err(KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedState });
        }
        let mut required_effect = None;
        for effect in effects.classes() {
            match effect {
                EffectClass::OrderedState => (),
                EffectClass::OrderedAssertion => required_effect = Some(effect),
                _ => return Err(KernelCustomCallError::UnsupportedEffect { effect }),
            }
        }
        let mut custom_call = adapter.custom_call(kernel, output)?;
        // An assertion is observable even when every array output is unused. A trusted adapter must implement
        // that exact effect with its native handler and preserve the canonical assertion token chain.
        if custom_call.effect_class() != required_effect {
            return Err(KernelCustomCallError::UnsupportedEffect {
                effect: required_effect.or(custom_call.effect_class()).unwrap(),
            });
        }
        let logical = kernel.definition().operation();
        let expected = logical.output_types();
        let actual = custom_call.output_types().iter().cloned().map(Type::Array).collect::<Vec<_>>();
        if actual != expected {
            return Err(KernelCustomCallError::Invalid {
                message: "compiler output types differ from the logical kernel outputs".to_owned(),
            });
        }
        let aliases = custom_call
            .input_output_aliases()
            .iter()
            .map(|alias| (alias.output_index(), alias.input_index()))
            .collect::<Vec<_>>();
        if aliases != logical.aliases() {
            return Err(KernelCustomCallError::Invalid {
                message: "compiler aliases differ from the logical kernel aliases".to_owned(),
            });
        }
        if custom_call.target_name().is_empty() || custom_call.target_name().contains('\0') {
            return Err(KernelCustomCallError::Invalid {
                message: "custom-call target must be nonempty and contain no NUL".to_owned(),
            });
        }
        let mut names = BTreeSet::new();
        for (name, _) in custom_call.attributes() {
            if name.starts_with(KERNEL_ATTRIBUTE_PREFIX) || !names.insert(name) {
                return Err(KernelCustomCallError::Invalid {
                    message: format!("duplicate or reserved custom-call attribute `{name}`"),
                });
            }
        }
        let adapter_configuration = adapter.configuration_key()?;
        custom_call = custom_call
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
            .with_attribute(
                KERNEL_SEMANTIC_ATTRIBUTE,
                hex::encode(Sha256::digest(kernel.definition().semantic_key()?.as_bytes())),
            )
            .with_attribute(
                KERNEL_CONFIGURATION_ATTRIBUTE,
                configuration_digest(configuration, &adapter_configuration),
            );
        let provenance = kernel
            .definition()
            .body()
            .regions()
            .iter()
            .flat_map(|region| region.instructions())
            .filter(|instruction| !instruction.provenance().is_unknown())
            .map(|instruction| instruction.provenance().to_string())
            .filter(|origin| !origin.is_empty())
            .collect::<BTreeSet<_>>();
        if !provenance.is_empty() {
            custom_call = custom_call.with_attribute(KERNEL_PROVENANCE_ATTRIBUTE, serde_json::to_string(&provenance)?);
        }
        let input_types = logical
            .input_types()
            .iter()
            .map(|value| <&ArrayType>::try_from(value).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        custom_call.infer_output_types(&input_types, &[])?;
        Ok(Self { definition: kernel.definition().clone(), custom_call })
    }

    /// Returns the immutable source retained when the custom call was built.
    pub fn definition(&self) -> &KernelDefinition<Extension> {
        &self.definition
    }

    /// Returns the selected canonical custom call, including deterministic semantic and compiler configuration keys.
    pub fn custom_call(&self) -> &CustomCallOperation {
        &self.custom_call
    }

    /// Binds the selected call through ordinary staging or an existing compilation domain after checking the inputs
    /// against the kernel signature. The inputs may be placed, like those of the kernel call that this call replaces
    /// (refer to [`KernelCallOperation`](ryft_kernels::KernelCallOperation)), and the outputs have the types that the
    /// kernel call infers for them. External reference state inputs are absent, and all inputs and outputs are
    /// ordinary array values.
    pub fn bind<C>(&self, context: &C, inputs: &[C::Value]) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = Type, Operation: From<CustomCallOperation>>,
    {
        let actual = inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();
        let custom_call = placed_custom_call(self.definition.operation(), &self.custom_call, &actual)?;
        context.bind(custom_call, Vec::new(), inputs)
    }
}

/// Validates the compiler identity annotations of a custom call against its verified source.
///
/// A raw call may omit all three annotations. A compiled call must carry the current schema and both SHA-256
/// digests. Its semantic digest must identify `kernel`. Supply the original producer and adapter configuration
/// bytes to also compare its configuration digest. For staged calls the producer component includes the execution
/// facts, as it did at compilation. Neither the annotations nor a matching digest authenticates a native image.
///
/// # Errors
///
/// Returns an error for partial, duplicated, malformed, or mismatched identity annotations, and for a raw call
/// when an expected configuration was supplied.
pub fn validate_custom_call_identity<Extension: PortableKernelExtension>(
    operation: &CustomCallOperation,
    kernel: &VerifiedKernel<'_, Extension>,
    expected_configuration: Option<(&[u8], &[u8])>,
) -> Result<(), KernelCustomCallError> {
    let attribute = |name| {
        let mut values = operation.attributes().iter().filter(|(key, _)| key == name).map(|(_, value)| value);
        let value = values.next();
        if values.next().is_some() {
            return Err(KernelCustomCallError::Invalid { message: format!("duplicate kernel annotation `{name}`") });
        }
        Ok(value)
    };
    let schema = attribute(KERNEL_SCHEMA_ATTRIBUTE)?;
    let semantic = attribute(KERNEL_SEMANTIC_ATTRIBUTE)?;
    let configuration = attribute(KERNEL_CONFIGURATION_ATTRIBUTE)?;
    if schema.is_none() && semantic.is_none() && configuration.is_none() && expected_configuration.is_none() {
        return Ok(());
    }
    let (
        Some(CustomCallAttribute::I64(schema)),
        Some(CustomCallAttribute::String(semantic)),
        Some(CustomCallAttribute::String(configuration)),
    ) = (schema, semantic, configuration)
    else {
        return Err(KernelCustomCallError::Invalid {
            message: "incomplete or mistyped kernel identity annotations".into(),
        });
    };
    if *schema != i64::from(KERNEL_KEY_VERSION) {
        return Err(KernelCustomCallError::Invalid {
            message: format!("unsupported kernel identity schema `{schema}`"),
        });
    }
    let is_digest = |value: &str| {
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };
    if !is_digest(semantic) || !is_digest(configuration) {
        return Err(KernelCustomCallError::Invalid { message: "invalid SHA-256 kernel identity annotation".into() });
    }
    if *semantic != hex::encode(Sha256::digest(kernel.definition().semantic_key()?.as_bytes())) {
        return Err(KernelCustomCallError::Invalid {
            message: "kernel semantic digest differs from the verified definition".into(),
        });
    }
    if expected_configuration
        .is_some_and(|(producer, adapter)| configuration_digest(producer, adapter) != *configuration)
    {
        return Err(KernelCustomCallError::Invalid {
            message: "kernel configuration digest differs from the expected binding".into(),
        });
    }
    Ok(())
}

/// Hashes the two length-delimited components of the compiler configuration recorded on the call.
fn configuration_digest(producer: &[u8], adapter: &[u8]) -> String {
    let mut hash = Sha256::new();
    for component in [producer, adapter] {
        hash.update((component.len() as u64).to_le_bytes());
        hash.update(component);
    }
    hex::encode(hash.finalize())
}

/// Returns whether the custom call carries the Ryft kernel schema marker.
pub(crate) fn is_kernel_custom_call(operation: &CustomCallOperation) -> bool {
    operation.attributes().iter().any(|(name, _)| name == KERNEL_SCHEMA_ATTRIBUTE)
}

/// Returns the custom call for `operation` with the physical declaration adapted to the possibly placed `input_types`.
///
/// The output of a read-write parameter is the storage of its input, and a custom call requires an aliased output to
/// have exactly the type of the input that it aliases. A kernel call types that output accordingly, so the returned
/// call declares every aliased output with the type of its input. Every other output keeps its physical declaration,
/// from which a custom call infers the same type as the kernel call. The returned call is checked by inferring its
/// outputs on `input_types` and comparing them with those of the kernel call, so a selected call always has the
/// output types of the call that it replaces.
///
/// # Errors
///
/// Returns the [`TypeError`] of [`KernelCallOperation::output_types_for`](ryft_kernels::KernelCallOperation) for
/// inputs that the kernel call rejects, and a [`TypeError`] when the custom call infers other output types than the
/// kernel call.
pub(crate) fn placed_custom_call(
    operation: &ryft_kernels::KernelCallOperation,
    custom_call: &CustomCallOperation,
    input_types: &[Type],
) -> Result<CustomCallOperation, TypeError> {
    let logical = operation.output_types_for(input_types)?;
    let mut output_types = custom_call.output_types().to_vec();
    for alias in custom_call.input_output_aliases() {
        if let (Some(output), Some(Type::Array(r#type))) =
            (output_types.get_mut(alias.output_index()), logical.get(alias.output_index()))
        {
            // Keep the physical layout declared by the adapter.
            *output = r#type.clone().with_layout(output.layout().cloned());
        }
    }
    let placed = if output_types == custom_call.output_types() {
        custom_call.clone()
    } else {
        let mut placed = CustomCallOperation::new(custom_call.target_name(), output_types)
            .with_input_layouts(custom_call.input_layouts().iter().cloned())
            .with_batching(custom_call.batching());
        for (name, value) in custom_call.attributes() {
            placed = placed.with_attribute(name.clone(), value.clone());
        }
        for alias in custom_call.input_output_aliases() {
            placed = placed.with_input_output_alias(alias.input_index(), alias.output_index())?;
        }
        match custom_call.effect_class() {
            Some(effect_class) => placed.with_effect_class(effect_class),
            None => placed,
        }
    };
    let array_types = |types: &[Type]| {
        types
            .iter()
            .filter_map(|r#type| match r#type {
                Type::Array(r#type) => Some(r#type.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    if Operation::infer_output_types(&placed, &array_types(input_types), &[])? != array_types(&logical) {
        return Err(TypeError::invalid(
            "selected kernel custom call does not have the output types of the kernel call that it replaces",
        ));
    }
    Ok(placed)
}

/// Validates that `inputs` and `outputs` are dense row-major device buffers of static shape, which is what a native
/// kernel that addresses its buffers with strides fixed at compilation requires, and returns their complete row-major
/// operand and result layouts. `owner` names the integration in the error message. An adapter calls this function
/// on the parameter types of its kernel, and binding the custom call then requires every input to have the memory
/// and layout of its parameter.
pub fn dense_memory_layouts(
    inputs: &[ArrayType],
    outputs: &[ArrayType],
    owner: &str,
) -> Result<CustomCallMemoryLayouts, KernelCustomCallError> {
    for r#type in inputs.iter().chain(outputs) {
        if r#type.memory() != Memory::Device
            || r#type.static_shape().is_none()
            || matches!(r#type.data_type(), DataType::Zero | DataType::Token)
        {
            return Err(KernelCustomCallError::Invalid {
                message: format!("{owner} requires static device array buffers"),
            });
        }
        if !r#type.has_contiguous_row_major_layout() {
            return Err(KernelCustomCallError::Invalid {
                message: format!("{owner} requires untiled dense row-major array layouts"),
            });
        }
    }
    Ok(CustomCallMemoryLayouts {
        operands: inputs.iter().map(|r#type| (0..r#type.rank()).rev().collect()).collect(),
        results: outputs.iter().map(|r#type| (0..r#type.rank()).rev().collect()).collect(),
    })
}

/// Registers handler state metadata when requested and otherwise dispatches a typed XLA FFI invocation.
/// The callback selects the stages it handles. XLA takes ownership of any returned native error.
///
/// # Safety
///
/// XLA must own `frame` and keep it valid for the invocation, under the contract of [`FfiCallFrame::from_c_api`].
pub unsafe fn handle_ffi_call(
    frame: *mut XLA_FFI_CallFrame,
    state_type_id: FfiTypeId,
    callback: impl FnOnce(&FfiCallFrame<'_>) -> Result<(), FfiError>,
) -> *mut XLA_FFI_Error {
    // SAFETY: The caller supplies XLA's live frame for this invocation.
    let Ok(frame) = (unsafe { FfiCallFrame::from_c_api(frame) }) else { return std::ptr::null_mut() };
    if frame.register_metadata(state_type_id) {
        return std::ptr::null_mut();
    }
    let Ok(api) = frame.api() else { return std::ptr::null_mut() };
    match callback(&frame) {
        Ok(()) => std::ptr::null_mut(),
        // SAFETY: The frame's API remains live and the caller transfers the returned error to XLA.
        Err(error) => unsafe { error.to_c_api(api) },
    }
}

/// Looks up the invocation context and its session-owned runtime data for a platform kernel handler. The pointer
/// is borrowed from the submitting runtime through the invocation's completion. A consumer may interpret it only
/// as the type its provider registered with `type_id`.
///
/// # Errors
///
/// Returns [`FfiError::InvalidArgument`] if a direct invocation does not supply the runtime required by `owner`.
pub fn kernel_runtime_data<'o>(
    frame: &FfiCallFrame<'o>,
    type_id: FfiTypeId,
    owner: &str,
) -> Result<(FfiExecutionContext<'o>, *mut std::ffi::c_void), FfiError> {
    let missing = || FfiError::invalid_argument(format!("missing session {owner} runtime"));
    let context = frame.context().map_err(|_| missing())?;
    let data = context.user_data(type_id).map_err(|_| missing())?.data;
    if data.is_null() {
        return Err(missing());
    }
    Ok((context, data))
}

/// Checks the element type and dimensions of a live FFI buffer against a compiler's static buffer signature.
///
/// # Errors
///
/// Returns [`FfiError::InvalidArgument`] naming `owner` when the element type or any dimension differs.
pub fn validate_kernel_buffer(
    buffer: &FfiBuffer<'_>,
    element_type: FfiBufferType,
    dimensions: &[usize],
    owner: &str,
) -> Result<(), FfiError> {
    if buffer.element_type() != element_type
        || buffer.rank() != dimensions.len()
        || buffer
            .dimensions()
            .iter()
            .zip(dimensions)
            .any(|(&actual, &expected)| usize::try_from(actual) != Ok(expected))
    {
        return Err(FfiError::invalid_argument(format!(
            "{owner} buffer differs from its declared element type or shape"
        )));
    }
    Ok(())
}

/// Requires the array inputs of a kernel call to be manual shards that are already local, because kernel selection
/// relies on the surrounding program for partitioning and collectives. The parameter types of a kernel are physical,
/// so `inputs` are the types of the values that the call receives. Every diagnostic names the input and what keeps
/// it from being local.
pub(crate) fn validate_kernel_sharding(
    inputs: &[ArrayType],
    bound_axes: &BTreeMap<String, MeshAxis>,
) -> Result<(), KernelCustomCallError> {
    for (index, input) in inputs.iter().enumerate() {
        let Some(sharding) = input.sharding() else { continue };
        if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
            return Err(KernelCustomCallError::Invalid {
                message: format!("kernel input {index} carries a pending reduction, which a kernel cannot complete"),
            });
        }
        let mut axes = sharding.varying_manual_axes().clone();
        for dimension in sharding.dimensions() {
            match dimension {
                ShardingDimension::Replicated => {}
                ShardingDimension::Sharded(names) => axes.extend(names.iter().cloned()),
                ShardingDimension::Unconstrained => {
                    return Err(KernelCustomCallError::Invalid {
                        message: format!(
                            "kernel input {index} has an unconstrained dimension placement, so it is not known to be \
                             a local shard"
                        ),
                    });
                }
            }
        }
        if let Some(axis) = axes.iter().find(|axis| {
            sharding.mesh().axis_type(axis) != Some(MeshAxisType::Manual)
                || sharding.mesh().axis_index(axis).map(|index| &sharding.mesh().axes()[index]) != bound_axes.get(*axis)
        }) {
            return Err(KernelCustomCallError::Invalid { message: unbound_kernel_axis_message(index, axis) });
        }
    }
    Ok(())
}

/// Returns the diagnostic for kernel input `index` that is placed on or varies along the mesh axis `axis`, which no
/// enclosing manual region binds. One device cannot run a kernel on such an input, because it holds only a part of
/// it.
pub(crate) fn unbound_kernel_axis_message(index: usize, axis: &str) -> String {
    format!(
        "kernel input {index} is placed on or varies along mesh axis `{axis}`, which no enclosing `shard_map` binds, \
         so one device holds only a part of it. Replicate the input along `{axis}` before the call, or apply the \
         kernel inside a `shard_map` over `{axis}`"
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use std::convert::Infallible;
    use std::error::Error as StandardError;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Context, DataType, Dimension, DimensionBounds,
        DimensionSubOperation, DimensionType, DimensionValue, EffectClasses, Layout, LogicalMesh, MeshAxis,
        Operation as CoreOperation, Placeholder, ProgramBuilder as CoreProgramBuilder, ProvenanceScope, ReferenceRead,
        ReferenceWrite, Sharding, ShardingError, StridedLayout, TiledLayout, Tracer, TracingContext,
    };
    use ryft_kernels::{
        BlockMapping, BoundaryPolicy, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS, Grid, GridAxis, GridExecution,
        KernelCallOperation, KernelCompilationError, KernelOperation as PortableKernelOperation, KernelParameter,
        KernelParameterAccess, MappingExpression, ParameterWindow, mapped_call,
    };

    use crate::{Constant, LoweringOptions, Operation, ProgramLoweringExtension};

    use super::*;

    /// Typed fixture compiler of any extension family that admits only a caller-selected target and retains exact
    /// option identity.
    pub(super) struct FixtureCompiler;

    impl<Extension: PortableKernelExtension> KernelCompiler<Extension> for FixtureCompiler {
        type Target = FixtureTarget;
        type Options = u32;
        type Output = ();
        type Error = std::io::Error;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<std::io::Error>> {
            let _ = (kernel, options, schedule);
            if target.0 {
                Ok(())
            } else {
                Err(KernelCompilationError::Unavailable { message: "fixture target unavailable".to_owned() })
            }
        }

        fn configuration_key(
            &self,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<std::io::Error>> {
            let _ = schedule;
            let mut key = vec![u8::from(target.0)];
            key.extend_from_slice(&options.to_le_bytes());
            Ok(key)
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<std::io::Error>> {
            let _ = (kernel, target, schedule);
            if *options == u32::MAX {
                return Err(KernelCompilationError::Compiler(std::io::Error::other("fixture compiler failed")));
            }
            Ok(())
        }
    }

    /// Explicit fixture target whose admission checks the actual execution platform first.
    pub(super) struct FixtureTarget(pub(super) bool);

    impl KernelTarget for FixtureTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCustomCallError> {
            if facts.platform_name() != "fixture" {
                return Err(KernelCustomCallError::Invalid {
                    message: "fixture execution platform mismatch".to_owned(),
                });
            }
            Ok(())
        }
    }

    /// Deferred output written by hand, whose identity includes its actual handler selection.
    pub(super) struct FixtureAdapter(pub(super) &'static str);

    impl<Extension: PortableKernelExtension> KernelCustomCallAdapter<(), Extension> for FixtureAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
            Ok(self.0.as_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCustomCallError> {
            let _ = output;
            Ok(CustomCallOperation::new(
                self.0,
                vec![kernel.definition().operation().parameters()[0].r#type().into_owned()],
            )
            .with_input_output_alias(0, 0)?)
        }
    }

    /// Shares an inert compiler identity for option, selection, and persistence tests.
    pub(crate) fn binding(options: u32) -> KernelCompilerBinding {
        KernelCompilerBinding::new(
            FixtureCompiler,
            FixtureTarget(true),
            options,
            KernelSchedule::default(),
            FixtureAdapter("ryft.test.aot"),
            1,
        )
        .unwrap()
    }

    /// A scalar identity with a functional read-write alias and no external reference slot.
    pub(crate) fn definition() -> KernelDefinition {
        let mapping = BlockMapping::new(
            CoreProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
                .build(vec![], vec![], vec![])
                .unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, mapping)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// An in-place copy over two grid points whose window starts at `1 - coordinate`. The coordinate type admits
    /// values up to 3, so the mapping requires a runtime assertion, although no point of the grid fails it.
    pub(crate) fn mapping_assertion_definition() -> KernelDefinition {
        let coordinate = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut mapping = CoreProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = mapping.add_input(coordinate.clone().into());
        let one = DimensionValue::constant(1).unwrap();
        let start = mapping.add_constant(ArrayIrValue::Dimension(one.clone()));
        let operation = DimensionSubOperation::new(&one.r#type(), &coordinate).unwrap();
        let start = mapping.add_instruction(operation, vec![], vec![start, input], None).unwrap()[0];
        let mapping = BlockMapping::new(
            mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::ReadWrite,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// A versioned deferred compiler input owned independently of any XLA representation.
    struct DeferredCopy {
        /// Exact decoder schema version.
        schema: u32,
    }

    /// XLA decoder integration for the fixture's explicit deferred schema.
    struct DeferredAdapter;

    impl KernelCustomCallAdapter<DeferredCopy> for DeferredAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
            Ok(b"ryft.test.deferred_copy.schema1".to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &DeferredCopy,
        ) -> Result<CustomCallOperation, KernelCustomCallError> {
            if output.schema != 1 {
                return Err(KernelCustomCallError::Invalid {
                    message: format!("unsupported deferred copy schema `{}`", output.schema),
                });
            }
            let logical = kernel.definition().operation();
            if logical.parameters().len() != 1 || logical.parameters()[0].access() != KernelParameterAccess::ReadWrite {
                return Err(KernelCustomCallError::Invalid {
                    message: "deferred copy expects one read-write parameter".to_owned(),
                });
            }
            Ok(CustomCallOperation::new("ryft.test.deferred_copy", vec![logical.parameters()[0].r#type().into_owned()])
                .with_attribute("deferred.schema", i64::from(output.schema))
                .with_input_output_alias(0, 0)?)
        }
    }

    /// Compiler that returns a typed deferred payload, exercising ordinary admission and configuration identity.
    struct Compiler;

    impl KernelCompiler for Compiler {
        type Target = bool;
        type Options = u32;
        type Output = DeferredCopy;
        type Error = Infallible;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Infallible>> {
            let _ = (kernel, options, schedule);
            if *target {
                Ok(())
            } else {
                Err(KernelCompilationError::Unavailable { message: "fixture target unavailable".to_owned() })
            }
        }

        fn configuration_key(
            &self,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
            let _ = (target, schedule);
            Ok(options.to_le_bytes().to_vec())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<DeferredCopy, KernelCompilationError<Infallible>> {
            let _ = (kernel, target, options, schedule);
            Ok(DeferredCopy { schema: 1 })
        }
    }

    #[test]
    fn test_error_from_kernel_custom_call_error() {
        let error =
            crate::Error::from(KernelCustomCallError::Compiler(Arc::new(std::io::Error::other("compiler failed"))));
        assert_eq!(error.to_string(), "kernel compilation failed: compiler failed");
        let crate::Error::KernelCall(kernel) = &error else { unreachable!() };
        assert!(matches!(kernel, KernelCustomCallError::Compiler(_)));
        let source = error.source().unwrap();
        assert_eq!(source.to_string(), "kernel compilation failed: compiler failed");
        assert_eq!(source.source().unwrap().to_string(), "compiler failed");
    }

    #[test]
    fn test_compiled_kernel_from_compiler() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let schedule = KernelSchedule::default();
        let first =
            CompiledKernel::from_compiler(&verified, &Compiler, &true, &1, &schedule, &DeferredAdapter).unwrap();
        let second =
            CompiledKernel::from_compiler(&verified, &Compiler, &true, &2, &schedule, &DeferredAdapter).unwrap();
        assert_eq!(first.definition().semantic_key().unwrap(), second.definition().semantic_key().unwrap());
        assert_ne!(first.custom_call().to_string(), second.custom_call().to_string());
        assert_eq!(
            first.definition().body().effects().classes().into_iter().collect::<Vec<_>>(),
            vec![EffectClass::OrderedState]
        );
        assert!(first.custom_call().effects().classes().is_empty());
        assert!(matches!(
            CompiledKernel::from_compiler(&verified, &Compiler, &false, &1, &schedule, &DeferredAdapter),
            Err(KernelCustomCallError::Compiler(error))
                if error.to_string() == "kernel compiler is unavailable: fixture target unavailable",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output() {
        /// Changes only the adapter ABI identity, preserving the emitted payload and logical call.
        struct Adapter(&'static [u8]);

        impl KernelCustomCallAdapter<DeferredCopy> for Adapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
                Ok(self.0.to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &DeferredCopy,
            ) -> Result<CustomCallOperation, KernelCustomCallError> {
                DeferredAdapter.custom_call(kernel, output)
            }
        }

        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let output = DeferredCopy { schema: 1 };
        let first = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let repeated = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let changed = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bd")).unwrap();
        let repartitioned = CompiledKernel::from_output(&verified, b"ab", &output, &Adapter(b"c")).unwrap();
        assert_eq!(first.custom_call().to_string(), repeated.custom_call().to_string());
        assert_ne!(first.custom_call().to_string(), changed.custom_call().to_string());
        assert_ne!(first.custom_call().to_string(), repartitioned.custom_call().to_string());
        let compiled =
            CompiledKernel::from_compiler(&verified, &Compiler, &true, &1, &KernelSchedule::default(), &Adapter(b"bc"))
                .unwrap();
        let adapted = CompiledKernel::from_output(&verified, &1u32.to_le_bytes(), &output, &Adapter(b"bc")).unwrap();
        assert_eq!(compiled.custom_call().to_string(), adapted.custom_call().to_string());
    }

    #[test]
    fn test_compiled_kernel_from_output_provenance() {
        let operation = definition().operation().clone();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].context().invoke_with_provenance_scope(ProvenanceScope::new("copy_output"), || {
                references[0].write(&references[0].read()?)
            })
        })
        .unwrap();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiled =
            CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        assert_eq!(
            compiled.custom_call().to_string(),
            indoc! {r#"
                custom_call [
                    target=ryft.test.deferred_copy,
                    deferred.schema=1,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic="df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d",
                    ryft.kernel.configuration="9b504f8715e50a1265774108552c85c4822b04e39355818c680592419a1e0f7d",
                    ryft.kernel.provenance="[\"copy_output\"]",
                    input_output_alias=0->0,
                ]
            "#}
            .trim_end(),
        );
        let unknown = super::tests::definition();
        let unknown = VerifiedKernel::new(&unknown, 1).unwrap();
        let compiled =
            CompiledKernel::from_output(&unknown, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        assert_eq!(
            compiled.custom_call().to_string(),
            indoc! {r#"
                custom_call [
                    target=ryft.test.deferred_copy,
                    deferred.schema=1,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic="df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d",
                    ryft.kernel.configuration="9b504f8715e50a1265774108552c85c4822b04e39355818c680592419a1e0f7d",
                    input_output_alias=0->0,
                ]
            "#}
            .trim_end(),
        );
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_deferred_schema() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 2 }, &DeferredAdapter),
            Err(KernelCustomCallError::Invalid { message }) if message == "unsupported deferred copy schema `2`",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_changed_aliases_and_effects() {
        /// Supplies an intentionally mismatched adapter to test the independent logical checks.
        struct ChangedAdapter(bool);

        impl KernelCustomCallAdapter<()> for ChangedAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
                Ok(b"ryft.test.changed.schema1".to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &(),
            ) -> Result<CustomCallOperation, KernelCustomCallError> {
                let _ = (kernel, output);
                let operation = CustomCallOperation::new("test.changed", vec![ArrayType::scalar(DataType::I32)]);
                if self.0 {
                    Ok(operation.with_input_output_alias(0, 0)?.with_effect_class(EffectClass::OrderedIo))
                } else {
                    Ok(operation)
                }
            }
        }
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &ChangedAdapter(false)),
            Err(KernelCustomCallError::Invalid { message })
                if message == "compiler aliases differ from the logical kernel aliases",
        ));
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &ChangedAdapter(true)),
            Err(KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedIo })
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_external_body_effects() {
        for effect in [EffectClass::OrderedIo, EffectClass::OrderedState, EffectClass::OrderedAssertion] {
            let logical = definition().operation().clone();
            let mut builder = CoreProgramBuilder::<ArrayIrValue<Array>, PortableKernelOperation>::new();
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
            let verified = VerifiedKernel::new(&definition, 1).unwrap();
            assert!(matches!(
                CompiledKernel::from_output(&verified, b"config", &DeferredCopy { schema: 1 }, &DeferredAdapter),
                Err(KernelCustomCallError::UnsupportedEffect { effect: actual }) if actual == effect,
            ));
        }
    }

    #[test]
    fn test_compiled_kernel_from_output_mapping_assertions() {
        /// Implements the assertion of the mapping with a native handler and the canonical assertion token chain.
        struct AssertingAdapter;

        impl KernelCustomCallAdapter<DeferredCopy> for AssertingAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
                Ok(b"ryft.test.asserting_copy.schema1".to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &DeferredCopy,
            ) -> Result<CustomCallOperation, KernelCustomCallError> {
                Ok(DeferredAdapter.custom_call(kernel, output)?.with_effect_class(EffectClass::OrderedAssertion))
            }
        }

        let definition = mapping_assertion_definition();
        assert_eq!(definition.body().effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        assert_eq!(definition.effects().classes(), assertion.union(EffectClasses::single(EffectClass::OrderedState)));
        let verified = VerifiedKernel::new(&definition, 2).unwrap();
        let output = DeferredCopy { schema: 1 };

        // An adapter without the assertion would discard an observable failure of the mapping.
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"configuration", &output, &DeferredAdapter),
            Err(KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        let compiled = CompiledKernel::from_output(&verified, b"configuration", &output, &AssertingAdapter).unwrap();
        assert_eq!(compiled.custom_call().effects().classes(), assertion);

        // The emitted custom call is ordered through the assertion token chain.
        let vector = ArrayType::new_static(DataType::I32, vec![2]);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector.clone().into());
        builder.add_instruction(compiled.custom_call().clone(), vec![], vec![input], None).unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(program.clone().into_simplified().unwrap().to_string(), program.to_string());
        let lowered = program
            .to_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&vec![vector.clone()])
                    .with_output_types(&vec![vector])
                    .without_boundary_shardings(),
            )
            .unwrap();
        let (module, boundary_mapping, _requirements) = lowered.into_parts();
        assert!(boundary_mapping.requires_assertion_handler());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = "e0d25cb2744279b74773008d0f4c001169484be52de590f2f2ce90c699015e4a";
        assert_eq!(
            module,
            formatdoc! {r#"
            module {{
              func.func @main(%arg0: tensor<2xi32>) -> tensor<2xi32> {{
                %0 = stablehlo.after_all  : !stablehlo.token
                %1:2 = stablehlo.custom_call @ryft.test.deferred_copy(%arg0, %0) {{api_version = 4 : i32, backend_config = {{deferred.schema = 1 : i64, ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = 1 : i64, ryft.kernel.semantic = "{semantic}"}}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>]}} : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
                return %arg0 : tensor<2xi32>
              }}
            }}
        "#}
        );
    }

    #[test]
    fn test_compiled_kernel_from_output_qualification_assertion() {
        // An in-place copy whose windows visit the elements in reverse order has no affine proof, so qualification
        // enumerates its grid. Beyond the staging budget its call declares an assertion that keeps it until it is
        // verified, which a pure custom call for the verified kernel need not implement.
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        for programs in [maximum, maximum + 1] {
            let call = mapped_call(
                Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::U8, vec![programs]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                references[0].write(&references[0].read()?)?;
                Ok(())
            })
            .unwrap();
            assert_eq!(definition.effects().classes().contains(EffectClass::OrderedAssertion), programs > maximum);
            let verified = VerifiedKernel::new(&definition, programs).unwrap();
            assert!(!verified.effects().classes().contains(EffectClass::OrderedAssertion));
            let adapter = FixtureAdapter("ryft.test.aot");
            let compiled = CompiledKernel::from_output(&verified, b"configuration", &(), &adapter).unwrap();
            assert!(compiled.custom_call().effects().classes().is_empty());
        }

        // The assertion of a mapping that may fail at a launch is not discharged by verification.
        let definition = mapping_assertion_definition();
        let verified = VerifiedKernel::new(&definition, 2).unwrap();
        assert_eq!(verified.effects(), definition.effects());
        assert!(verified.effects().classes().contains(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_invalid_custom_calls() {
        /// Returns a fixed custom call so that each test case isolates one boundary check.
        struct FixedAdapter(CustomCallOperation);

        impl KernelCustomCallAdapter<()> for FixedAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
                Ok(b"ryft.test.fixed.schema1".to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &(),
            ) -> Result<CustomCallOperation, KernelCustomCallError> {
                let _ = (kernel, output);
                Ok(self.0.clone())
            }
        }

        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let changed_output = CustomCallOperation::new("test.fixed", vec![ArrayType::scalar(DataType::F32)]);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(changed_output)),
            Err(KernelCustomCallError::Invalid { message })
                if message == "compiler output types differ from the logical kernel outputs",
        ));
        let empty_target = CustomCallOperation::new("", vec![scalar.clone()]).with_input_output_alias(0, 0).unwrap();
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(empty_target)),
            Err(KernelCustomCallError::Invalid { message })
                if message == "custom-call target must be nonempty and contain no NUL",
        ));
        let reserved_attribute = CustomCallOperation::new("test.fixed", vec![scalar])
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(reserved_attribute)),
            Err(KernelCustomCallError::Invalid { message })
                if message == "duplicate or reserved custom-call attribute `ryft.kernel.schema`",
        ));
    }

    #[test]
    fn test_compiled_kernel_bind() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiled =
            CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
            vec![Type::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:i32[] .
                let %1:i32[] = custom_call [
                    target=ryft.test.deferred_copy,
                    deferred.schema=1,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic="df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d",
                    ryft.kernel.configuration="9b504f8715e50a1265774108552c85c4822b04e39355818c680592419a1e0f7d",
                    input_output_alias=0->0,
                ] %0
                in (%1)
            "#}
            .trim_end(),
        );
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
            vec![Type::Array(ArrayType::scalar(DataType::F32))],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid("`kernel_call` input types do not match its logical signature")),
        );

        // The buffers that a kernel receives are those of its signature, which its adapter validated when it built
        // the call, so an input in other memory or with another layout is rejected here and never reaches lowering.
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
            vec![Type::Array(ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true }))],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid("`kernel_call` input types do not match its logical signature")),
        );

        // A placed input binds too. The output aliases the input, so the custom call declares it with the type of the
        // input, whether that is replicated on a mesh or a local shard that varies along a manual axis, and the
        // traced program is well typed only if the call accepts its own alias.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh, 0);
        for sharding in [replicated.clone(), replicated.with_varying_manual_axes(["device"]).unwrap()] {
            let placed = Type::Array(ArrayType::scalar(DataType::I32).with_sharding(sharding).unwrap());
            let (output_types, program) = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
                vec![placed.clone()],
            )
            .unwrap();
            assert_eq!(output_types, vec![placed.clone()]);
            let Operation::CustomCall(custom_call) = program.instructions()[0].operation() else {
                panic!("expected a custom call");
            };
            let Type::Array(placed) = placed else { unreachable!() };
            assert_eq!(custom_call.output_types(), std::slice::from_ref(&placed));
            assert_eq!(
                CoreOperation::infer_output_types(custom_call, std::slice::from_ref(&placed), &[]),
                Ok(vec![placed]),
            );
        }
    }

    #[test]
    fn test_compiled_kernel_custom_call_stable_hlo() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiled = CompiledKernel::from_output(
            &verified,
            b"fixture configuration",
            &DeferredCopy { schema: 1 },
            &DeferredAdapter,
        )
        .unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar.clone().into());
        let output = builder.add_instruction(compiled.custom_call().clone(), vec![], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(program.reference_analysis(0).unwrap().roots().next().is_none());
        let lowered = program
            .to_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&vec![scalar.clone()])
                    .with_output_types(&vec![scalar])
                    .without_boundary_shardings(),
            )
            .unwrap();
        let (module, boundary_mapping, _requirements) = lowered.into_parts();
        assert!(!boundary_mapping.requires_assertion_handler());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = "6dea220b6278c1cf02bdf72bf1a7969892b830605f8a1a1baea5af53bfcad12e";
        assert_eq!(
            module,
            formatdoc! {r#"
            module {{
              func.func @main(%arg0: tensor<i32>) -> tensor<i32> {{
                %0 = stablehlo.custom_call @ryft.test.deferred_copy(%arg0) {{api_version = 4 : i32, backend_config = {{deferred.schema = 1 : i64, ryft.kernel.configuration = "{configuration}", ryft.kernel.schema = 1 : i64, ryft.kernel.semantic = "{semantic}"}}, operand_layouts = [dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<> : tensor<0xindex>]}} : (tensor<i32>) -> tensor<i32>
                return %0 : tensor<i32>
              }}
            }}
        "#}
        );
    }

    #[test]
    fn test_validate_custom_call_identity() {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let adapter_key = DeferredAdapter.configuration_key().unwrap();

        // Raw calls without annotations pass when no configuration is expected and fail when one is required.
        let raw = CustomCallOperation::new("ryft.test.raw", vec![]);
        assert_eq!(validate_custom_call_identity(&raw, &verified, None), Ok(()));
        assert!(matches!(
            validate_custom_call_identity(&raw, &verified, Some((b"producer", &adapter_key))),
            Err(KernelCustomCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        // Compiled calls pass both without and with the matching producer and adapter configuration bytes.
        let compiled =
            CompiledKernel::from_output(&verified, b"producer", &DeferredCopy { schema: 1 }, &DeferredAdapter).unwrap();
        let call = compiled.custom_call();
        assert_eq!(validate_custom_call_identity(call, &verified, None), Ok(()));
        assert_eq!(validate_custom_call_identity(call, &verified, Some((b"producer", &adapter_key))), Ok(()));

        // Duplicate, incomplete, mistyped, unsupported-schema, malformed-hex, and mismatched annotations are rejected.
        let duplicate = call.clone().with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            validate_custom_call_identity(&duplicate, &verified, None),
            Err(KernelCustomCallError::Invalid { message })
                if message == "duplicate kernel annotation `ryft.kernel.schema`",
        ));

        let incomplete = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            validate_custom_call_identity(&incomplete, &verified, None),
            Err(KernelCustomCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = configuration_digest(b"producer", &adapter_key);
        let mistyped = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, "1")
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, semantic.clone())
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
        assert!(matches!(
            validate_custom_call_identity(&mistyped, &verified, None),
            Err(KernelCustomCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let bad_schema = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION) + 1)
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, semantic.clone())
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
        assert!(matches!(
            validate_custom_call_identity(&bad_schema, &verified, None),
            Err(KernelCustomCallError::Invalid { message })
                if message == format!("unsupported kernel identity schema `{}`", i64::from(KERNEL_KEY_VERSION) + 1),
        ));

        for malformed in ["abcd".to_owned(), "A".repeat(64), "g".repeat(64)] {
            let bad_hex = CustomCallOperation::new("ryft.test.raw", vec![])
                .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
                .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, malformed)
                .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
            assert!(matches!(
                validate_custom_call_identity(&bad_hex, &verified, None),
                Err(KernelCustomCallError::Invalid { message })
                    if message == "invalid SHA-256 kernel identity annotation",
            ));
        }

        let semantic_mismatch = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, "0".repeat(64))
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration);
        assert!(matches!(
            validate_custom_call_identity(&semantic_mismatch, &verified, None),
            Err(KernelCustomCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));

        assert!(matches!(
            validate_custom_call_identity(call, &verified, Some((b"other", &adapter_key))),
            Err(KernelCustomCallError::Invalid { message })
                if message == "kernel configuration digest differs from the expected binding",
        ));
    }

    #[test]
    fn test_dense_memory_layouts() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let scalar = ArrayType::new_static(DataType::F32, []);
        let layouts =
            dense_memory_layouts(&[matrix.clone(), scalar.clone()], std::slice::from_ref(&matrix), "fixture kernel")
                .unwrap();
        assert_eq!(layouts.operands, vec![vec![1, 0], vec![]]);
        assert_eq!(layouts.results, vec![vec![1, 0]]);
        let explicit = matrix.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        assert_eq!(dense_memory_layouts(&[explicit], &[], "fixture kernel").unwrap().operands, vec![vec![1, 0]]);
        for layout in [
            Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])),
            Layout::Strided(StridedLayout::new(vec![12, 4])),
            Layout::Strided(StridedLayout::new(vec![16, 4])),
        ] {
            assert!(matches!(
                dense_memory_layouts(&[matrix.clone().with_layout(layout)], &[], "fixture kernel"),
                Err(KernelCustomCallError::Invalid { message })
                    if message == "fixture kernel requires untiled dense row-major array layouts",
            ));
        }
        assert!(matches!(
            dense_memory_layouts(&[scalar.with_memory(Memory::Host { pinned: false })], &[], "fixture kernel"),
            Err(KernelCustomCallError::Invalid { message })
                if message == "fixture kernel requires static device array buffers",
        ));
    }

    /// An empty CPU call frame with the linked runtime's error API and no PJRT execution context.
    fn empty_ffi_frame() -> XLA_FFI_CallFrame {
        // SAFETY: All fields are integer or pointer values. XLA is never asked to dereference an operand or context.
        let mut frame: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        frame.struct_size = size_of::<XLA_FFI_CallFrame>();
        frame.api = unsafe { ryft_xla_sys::bindings::XLA_FFI_GetApi().cast() };
        frame
    }

    #[test]
    fn test_handle_ffi_call() {
        let mut frame = empty_ffi_frame();
        // SAFETY: The frame and API remain live and the callback only returns an error.
        let error =
            unsafe { handle_ffi_call(&mut frame, FfiTypeId::UNKNOWN, |_| Err(FfiError::invalid_argument("fixture"))) };
        let api = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap().api().unwrap();
        assert!(matches!(unsafe { FfiError::from_c_api(error, api) },
            Ok(Some(FfiError::InvalidArgument { message, .. })) if message == "fixture"));
    }

    #[test]
    fn test_kernel_runtime_data() {
        let mut frame = empty_ffi_frame();
        let frame = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap();
        assert!(matches!(kernel_runtime_data(&frame, FfiTypeId::UNKNOWN, "test"),
            Err(FfiError::InvalidArgument { message, .. }) if message == "missing session test runtime"));
    }

    #[test]
    fn test_validate_kernel_buffer() {
        let descriptor = crate::tests::ffi_buffer(FfiBufferType::I32, &[0; 24], &[2, 3]);
        let buffer = unsafe { FfiBuffer::from_c_api(&descriptor) }.unwrap();
        assert_eq!(validate_kernel_buffer(&buffer, FfiBufferType::I32, &[2, 3], "test"), Ok(()));
        for (element_type, shape) in
            [(FfiBufferType::F32, &[2, 3][..]), (FfiBufferType::I32, &[3, 2]), (FfiBufferType::I32, &[2])]
        {
            assert!(matches!(validate_kernel_buffer(&buffer, element_type, shape, "test"),
                Err(FfiError::InvalidArgument { message, .. }) if message == "test buffer differs from its declared element type or shape"));
        }
    }

    #[test]
    fn test_validate_kernel_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])])
            .unwrap()
            .with_varying_manual_axes(["device"])
            .unwrap();
        let local = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let bound = BTreeMap::from([("device".to_owned(), mesh.axes()[0].clone())]);
        validate_kernel_sharding(std::slice::from_ref(&local), &bound).unwrap();
        assert!(matches!(
            validate_kernel_sharding(std::slice::from_ref(&local), &BTreeMap::new()),
            Err(KernelCustomCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));
        let mismatched =
            BTreeMap::from([("device".to_owned(), MeshAxis::new("device", 4, MeshAxisType::Manual).unwrap())]);
        assert!(matches!(
            validate_kernel_sharding(&[local], &mismatched),
            Err(KernelCustomCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));
        let replicated = ArrayType::new_static(DataType::F32, [8])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        validate_kernel_sharding(&[replicated], &BTreeMap::new()).unwrap();
        let unconstrained = ArrayType::new_static(DataType::F32, [8])
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::Unconstrained]).unwrap())
            .unwrap();
        assert!(matches!(
            validate_kernel_sharding(&[unconstrained], &bound),
            Err(KernelCustomCallError::Invalid { message })
                if message == "kernel input 0 has an unconstrained dimension placement, so it is not known to be a \
                               local shard",
        ));
        let pending = ArrayType::new_static(DataType::F32, [8])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["device"]).unwrap())
            .unwrap();
        assert!(matches!(
            validate_kernel_sharding(&[pending], &bound),
            Err(KernelCustomCallError::Invalid { message })
                if message == "kernel input 0 carries a pending reduction, which a kernel cannot complete",
        ));
        assert_eq!(
            unbound_kernel_axis_message(0, "device"),
            "kernel input 0 is placed on or varies along mesh axis `device`, which no enclosing `shard_map` binds, so \
             one device holds only a part of it. Replicate the input along `device` before the call, or apply the \
             kernel inside a `shard_map` over `device`",
        );
        // Types cannot record placement over auto mesh axes, so no kernel parameter is partitioned over one.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let automatic = Sharding::new(mesh, vec![ShardingDimension::Sharded(vec!["device".to_owned()])]).unwrap();
        assert!(matches!(
            ArrayType::new_static(DataType::F32, [8]).with_sharding(automatic),
            Err(ShardingError::AutoAxisInArrayType { .. }),
        ));
    }
}
