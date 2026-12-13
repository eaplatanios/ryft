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
//! that an input is sharded over or varies along must be manual and bound by an enclosing shard map with the same
//! mesh topology. Kernel selection relies on the surrounding program to perform any necessary partitioning and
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
//! environment before loading the executable. This path returns a [`LoadedKernel`] for synchronous or asynchronous
//! execution without invoking the compiler. Callers can explicitly recompile the retained source if compatibility
//! changes. Load bundles from trusted sources because their checksums detect corruption and provide no producer
//! authentication.
//!
//! # Distributed Execution
//!
//! Native kernel calls require a fixed device mesh whose devices are all addressable by the submitting process.
//! XLA checks the mesh before resharding inputs, donating buffers, or submitting work, including for restored
//! executables and stateful calls. The PJRT [`ExecutionFence`](ryft_pjrt::ExecutionFence) joins completion and
//! asynchronous failures across all participating local devices.
//!
//! The [`DistributedRuntime`](crate::DistributedRuntime) owns compilation agreement. Its
//! [artifact exchange](crate::DistributedRuntime::new_compilation_artifact_exchange) addresses every checksummed
//! artifact by its exact persistent compilation key within one launch, so processes may compile programs in different
//! orders. Before receiving an artifact, the follower's [`CompilationCache`](ryft_core::CompilationCache) checks
//! that the leader announced the same key and process count. Callers using the exchange directly can request this
//! check with [`validate_compatibility`](ryft_core::CompilationArtifactExchange::validate_compatibility). The keys
//! include kernel compiler, target, plugin, and topology identities. Native launch still requires a fully addressable
//! local mesh even when processes agree on the artifact.
//!
//! [`DistributedKernel`] provides experimental coordination of local invocations across processes through explicit
//! host transfers. Each participant uses one local device and executes the same kernel with the same compiler
//! configuration in the same order. For each input, the participant identifies the process supplying its value.
//! Transfers use local PJRT downloads and uploads and bounded chunks in the runtime's key-value store, including on
//! CPU. This route supports functional inputs and outputs and rejects external references and observable I/O.
//!
//! [`DistributedKernel::execute_async`] blocks for preflight and host transfers before submission, then returns an
//! execution handle that retains the runtime and native fence. Awaiting the handle drives the distributed readiness
//! barrier. Readiness queries report cached terminal results. [`DistributedKernel::execute`] submits and awaits the
//! same path. Awaiting returns the outputs only after all participants advertise successful native completion, while
//! taking them from the handle without awaiting does not report the failure of another participant. A network failure
//! after readiness can still prevent a participant from receiving its outputs.
//!
//! Use a trusted runtime service and cooperative participants. The key-value store allocates returned values before
//! receivers can check their size, and the service retains records for the lifetime of the runtime launch.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use ryft_core::{
    ArrayType, Context, CustomCallAttribute, CustomCallOperation, DataType, EffectClass, EffectsSummary, LogicalMesh,
    Memory, MeshAxisType, Operation, ProgramError, Sharding, ShardingDimension, TypeError, Typed,
};
use ryft_kernels::{
    KERNEL_KEY_VERSION, KernelCallOperation, KernelCompiler, KernelDefinition, KernelError,
    KernelExtension as PortableKernelExtension, KernelInitializationError, KernelSchedule, NoKernelExtension,
    VerifiedKernel,
};
use ryft_mlir::dialects::stable_hlo::CustomCallMemoryLayouts;
use ryft_pjrt::Error as PjrtError;
use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error,
};

use crate::{CompilationOptions, Type};

pub mod aot;
pub mod distributed;
pub mod staging;
pub mod tuning;

pub use aot::{KernelAotBundle, KernelAotError, KernelCompilationReport, LoadedKernel};
pub use distributed::{
    DistributedKernel, DistributedKernelError, DistributedKernelOptions, validate_kernel_participants,
};
pub use staging::{
    KernelCompilerBinding, KernelDeviceFacts, KernelExecutionFacts, KernelExtension, KernelOperation, KernelTarget,
    stage_kernel, stage_kernel_with_fallback, stage_kernel_with_jvp, stage_kernel_with_rules, stage_kernel_with_vjp,
};
pub use tuning::{
    KernelTuner, KernelTuningBudget, KernelTuningError, KernelTuningRequest, KernelTuningResult, KernelTuningRunner,
    SessionKernelTuningRunner,
};

/// Represents errors produced while compiling a kernel or converting it to an XLA custom call
/// through [`CompiledKernel`]. Converting to [`Error`](crate::Error) preserves the concrete error in
/// [`Error::KernelCall`](crate::Error::KernelCall). Compiler, platform, and JSON sources compare by
/// identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum KernelCallError {
    #[error(transparent)]
    Runtime(#[from] PjrtError),

    #[error(transparent)]
    Platform(Arc<dyn std::error::Error + Send + Sync>),

    #[error(transparent)]
    Payload(Arc<JsonError>),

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

impl From<JsonError> for KernelCallError {
    fn from(error: JsonError) -> Self {
        Self::Payload(Arc::new(error))
    }
}

impl From<KernelError> for KernelCallError {
    fn from(error: KernelError) -> Self {
        Self::Definition(Box::new(error))
    }
}

impl From<KernelInitializationError> for KernelCallError {
    fn from(error: KernelInitializationError) -> Self {
        Self::Verification(Box::new(error))
    }
}

impl PartialEq for KernelCallError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Runtime(left), Self::Runtime(right)) => left == right,
            (Self::Platform(left), Self::Platform(right)) => std::ptr::addr_eq(Arc::as_ptr(left), Arc::as_ptr(right)),
            (Self::Payload(left), Self::Payload(right)) => Arc::ptr_eq(left, right),
            (Self::Compiler(left), Self::Compiler(right)) => std::ptr::addr_eq(Arc::as_ptr(left), Arc::as_ptr(right)),
            (Self::Type(left), Self::Type(right)) => left == right,
            (Self::Definition(left), Self::Definition(right)) => left == right,
            (Self::Verification(left), Self::Verification(right)) => left == right,
            (Self::Invalid { message: left }, Self::Invalid { message: right }) => left == right,
            (Self::UnsupportedEffect { effect: left }, Self::UnsupportedEffect { effect: right }) => left == right,
            _ => false,
        }
    }
}

impl Eq for KernelCallError {}

impl Hash for KernelCallError {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Runtime(error) => error.hash(state),
            Self::Platform(error) => Arc::as_ptr(error).cast::<()>().hash(state),
            Self::Payload(error) => Arc::as_ptr(error).hash(state),
            Self::Compiler(error) => Arc::as_ptr(error).cast::<()>().hash(state),
            Self::Type(error) => error.hash(state),
            Self::Definition(error) => error.hash(state),
            Self::Verification(error) => error.hash(state),
            Self::Invalid { message } => message.hash(state),
            Self::UnsupportedEffect { effect } => effect.hash(state),
        }
    }
}

/// Reserved prefix for Ryft kernel custom call attributes.
const KERNEL_ATTRIBUTE_PREFIX: &str = "ryft.kernel.";

/// Custom call attribute recording the schema version of a Ryft kernel call.
const KERNEL_SCHEMA_ATTRIBUTE: &str = "ryft.kernel.schema";

/// Custom call attribute recording the semantic digest of a Ryft kernel.
const KERNEL_SEMANTIC_ATTRIBUTE: &str = "ryft.kernel.semantic";

/// Custom call attribute recording the digest of the compiler and adapter configurations.
const KERNEL_CONFIGURATION_ATTRIBUTE: &str = "ryft.kernel.configuration";

/// Custom call attribute recording the serialized provenance of a Ryft kernel.
const KERNEL_PROVENANCE_ATTRIBUTE: &str = "ryft.kernel.provenance";

/// Validates a kernel compiler's typed output and converts it into an XLA custom call.
///
/// Implementations are trusted integration code, so they must validate the output's version, buffer argument map,
/// required buffers, target requirements, and serialized payload before returning. The XLA integration supplies the
/// adapter for the compiler's output type, which can stay independent of XLA. Both ready and deferred outputs use
/// this trait, and an adapter for deferred output also validates its native decoder and compiler input schema.
/// Registration and target capability checks must precede native loading or execution.
///
/// [`CompiledKernel`] independently validates the logical signature, aliases local to the operation, and effects, adds
/// semantic and compiler identity, and discharges only the reference state that the definition proves local. An adapter
/// must preserve the kernel's logical inputs and outputs and leave reference state discharge to [`CompiledKernel`].
/// An adapter implementing native checked assertions must return precisely [`EffectClass::OrderedAssertion`],
/// preserving their token chain, because the assertions remain observable even when the outputs are unused.
pub trait KernelCustomCallAdapter<Output, Extension: Operation<Type = Type> = NoKernelExtension> {
    /// Returns deterministic bytes covering target names, buffer mappings, payload schemas, and plugin ABI facts.
    /// The key must remain stable while [`Self::custom_call`] translates a compiler output.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCallError`] if the adapter cannot determine its configuration.
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError>;

    /// Validates the typed output and builds the complete [`CustomCallOperation`] for the provided [`VerifiedKernel`].
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCallError`] when the adapter cannot validate or translate `output` for `kernel`.
    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &Output,
    ) -> Result<CustomCallOperation, KernelCallError>;
}

impl<Output, Extension, A> KernelCustomCallAdapter<Output, Extension> for Arc<A>
where
    Extension: Operation<Type = Type>,
    A: KernelCustomCallAdapter<Output, Extension>,
{
    #[inline]
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        self.as_ref().configuration_key()
    }

    #[inline]
    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &Output,
    ) -> Result<CustomCallOperation, KernelCallError> {
        self.as_ref().custom_call(kernel, output)
    }
}

/// Verified source definition and the canonical custom call built from its compiler output. Selection is explicit, and
/// no constructor falls back to another compiler. The retained definition prevents an opaque payload from masquerading
/// as an unverified kernel. Binding emits the selected custom call only after validating the exact logical inputs. Its
/// attributes participate in existing compilation and persistence keys based on StableHLO.
#[derive(Clone, Debug)]
pub struct CompiledKernel<Extension: Operation<Type = Type> = NoKernelExtension> {
    /// Immutable body and boundary verified before compilation and custom call construction.
    definition: KernelDefinition<Extension>,

    /// Canonical array custom call selected for this exact definition and compiler configuration.
    custom_call: CustomCallOperation,
}

impl<Extension: PortableKernelExtension> CompiledKernel<Extension> {
    /// Admits and compiles the verified definition with one explicitly selected compiler, then adapts its typed output.
    /// Compiler configuration is recorded even when it does not alter the emitted native bytes.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Compiler`] if compilation or configuration key retrieval fails,
    /// [`KernelCallError::Invalid`] if the compiler configuration changes during compilation, or any
    /// error returned by [`Self::from_output`].
    pub fn from_compiler<C, A>(
        kernel: &VerifiedKernel<'_, Extension>,
        compiler: &C,
        target: &C::Target,
        options: &C::Options,
        schedule: &KernelSchedule,
        adapter: &A,
    ) -> Result<Self, KernelCallError>
    where
        C: KernelCompiler<Extension, Error: 'static + Send + Sync>,
        A: KernelCustomCallAdapter<C::Output, Extension>,
    {
        let configuration = compiler
            .configuration_key(target, options, schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        let output = Self::compile_with_configuration(kernel, compiler, target, options, schedule, &configuration)?;
        Self::from_output(kernel, &configuration, &output, adapter)
    }

    // TODO(eaplatanios): Should this be moved (and renamed) to be a function on `VerifiedKernel` instead?
    /// Builds a custom call from an available typed output, permitting use with only a runtime when the output format
    /// supports it. `configuration` must be the complete key emitted by the compiler that produced `output`. Before
    /// using this constructor on reloaded output, the caller must validate the persisted adapter, schema, and plugin
    /// compatibility. The resulting custom call identity includes the adapter configuration separately.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::UnsupportedEffect`] if the kernel or adapter declares unsupported effects or
    /// disagrees on [`EffectClass::OrderedAssertion`], [`KernelCallError::Invalid`] if the adapter configuration
    /// changes or the call violates signature, alias, target name, or attribute invariants, [`KernelCallError::Type`]
    /// if computing the semantic key or inferring output types fails, or any error returned by `adapter`.
    pub fn from_output<Output, A: KernelCustomCallAdapter<Output, Extension>>(
        kernel: &VerifiedKernel<'_, Extension>,
        configuration: &[u8],
        output: &Output,
        adapter: &A,
    ) -> Result<Self, KernelCallError> {
        let adapter_configuration = adapter.configuration_key()?;
        Self::from_output_with_configuration(kernel, configuration, output, adapter, &adapter_configuration)
    }

    // TODO(eaplatanios): Should this be moved (and renamed) to be a function on `VerifiedKernel` instead?
    /// Compiles against a configuration captured by the caller. A compiler can discover a different tool version during
    /// compilation, in which case the output cannot be cached under the original key.
    fn compile_with_configuration<C: KernelCompiler<Extension, Error: 'static + Send + Sync>>(
        kernel: &VerifiedKernel<'_, Extension>,
        compiler: &C,
        target: &C::Target,
        options: &C::Options,
        schedule: &KernelSchedule,
        configuration: &[u8],
    ) -> Result<C::Output, KernelCallError> {
        let output = kernel
            .compile(compiler, target, options, schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        let current = compiler
            .configuration_key(target, options, schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        if current != configuration {
            return Err(KernelCallError::Invalid {
                message: "kernel compiler configuration changed during compilation".to_owned(),
            });
        }
        Ok(output)
    }

    // TODO(eaplatanios): Should this be moved (and renamed) to be a function on `VerifiedKernel` instead?
    /// Adapts `output` under the identity captured by the direct caller or by the [`KernelCompilerBinding`].
    fn from_output_with_configuration<Output, A: KernelCustomCallAdapter<Output, Extension>>(
        kernel: &VerifiedKernel<'_, Extension>,
        configuration: &[u8],
        output: &Output,
        adapter: &A,
        adapter_configuration: &[u8],
    ) -> Result<Self, KernelCallError> {
        let required_effect = validate_kernel_effects(&kernel.effects())?;

        let mut custom_call = adapter.custom_call(kernel, output)?;

        // An assertion is observable even when every array output is unused. A trusted adapter must implement
        // that exact effect with its native handler and preserve the canonical assertion token chain.
        match (required_effect, custom_call.effect_class()) {
            (None, None) => {}
            (Some(required), Some(actual)) if required == actual => {}
            (Some(required), None) => return Err(KernelCallError::UnsupportedEffect { effect: required }),
            (_, Some(actual)) => return Err(KernelCallError::UnsupportedEffect { effect: actual }),
        }

        let logical = kernel.definition().operation();

        if custom_call.output_types().iter().ne(logical.parameter_output_types()) {
            return Err(KernelCallError::Invalid {
                message: "compiler output types differ from the logical kernel outputs".to_owned(),
            });
        }

        let custom_call_aliases = custom_call
            .input_output_aliases()
            .iter()
            .map(|alias| (alias.output_index(), alias.input_index()))
            .collect::<BTreeSet<_>>();

        if custom_call.input_output_aliases().len() != custom_call_aliases.len()
            || custom_call_aliases != logical.aliases().into_iter().collect()
        {
            return Err(KernelCallError::Invalid {
                message: "compiler aliases differ from the logical kernel aliases".to_owned(),
            });
        }

        if custom_call.target_name().is_empty() || custom_call.target_name().contains('\0') {
            return Err(KernelCallError::Invalid {
                message: "custom call target must be non-empty and contain no NUL".to_owned(),
            });
        }

        let mut names = BTreeSet::new();
        for (name, _) in custom_call.attributes() {
            if name.starts_with(KERNEL_ATTRIBUTE_PREFIX) || !names.insert(name) {
                return Err(KernelCallError::Invalid {
                    message: format!("duplicate or reserved custom call attribute `{name}`"),
                });
            }
        }

        if adapter.configuration_key()? != adapter_configuration {
            return Err(KernelCallError::Invalid {
                message: "kernel custom call adapter configuration changed during compilation".to_owned(),
            });
        }

        custom_call = custom_call
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
            .with_attribute(
                KERNEL_SEMANTIC_ATTRIBUTE,
                hex::encode(Sha256::digest(kernel.definition().semantic_key()?.as_bytes())),
            )
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration_digest(configuration, adapter_configuration));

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

        let input_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        custom_call.infer_output_types(&input_types, &[])?;

        Ok(Self { definition: kernel.definition().clone(), custom_call })
    }
}

impl<Extension: Operation<Type = Type>> CompiledKernel<Extension> {
    /// Returns the immutable source retained when the custom call was built.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition<Extension> {
        &self.definition
    }

    /// Returns the selected canonical custom call, including deterministic semantic and compiler configuration keys.
    #[inline]
    pub fn custom_call(&self) -> &CustomCallOperation {
        &self.custom_call
    }

    /// Binds the selected call through ordinary staging or an existing compilation domain after checking the inputs
    /// against the kernel signature. The inputs may be placed, like those of the kernel call that this call replaces,
    /// and the outputs have the types that the kernel call infers for them. External reference state inputs are absent,
    /// and all inputs and outputs are ordinary array values.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `inputs` do not match the kernel signature, if adapting the custom call to placed
    /// inputs fails, or if binding into `context` fails.
    pub fn bind<C>(&self, context: &C, inputs: &[C::Value]) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = Type, Operation: From<CustomCallOperation>>,
    {
        let actual = inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();
        let custom_call = placed_custom_call(self.definition.operation(), &self.custom_call, &actual)?;
        context.bind(custom_call, Vec::new(), inputs)
    }

    /// Consumes this [`CompiledKernel`] and returns its selected canonical [`CustomCallOperation`].
    #[inline]
    pub fn into_custom_call(self) -> CustomCallOperation {
        self.custom_call
    }

    /// Consumes this [`CompiledKernel`] and returns its retained [`KernelDefinition`] and [`CustomCallOperation`].
    #[inline]
    pub fn into_parts(self) -> (KernelDefinition<Extension>, CustomCallOperation) {
        (self.definition, self.custom_call)
    }
}

// TODO(eaplatanios): Should this be moved (and renamed) to be a function on `VerifiedKernel` instead?
/// Validates the compiler identity annotations of a custom call against its verified source.
///
/// A raw call may omit all three annotations. A compiled call must carry the current schema and both SHA-256 digests.
/// Its semantic digest must identify `kernel`. Supply the original producer and adapter configuration bytes to also
/// compare its configuration digest. For staged calls the producer component includes the execution facts, as it did
/// at compilation. Neither the annotations nor a matching digest authenticates a native image.
///
/// # Errors
///
/// Returns an error for partial, duplicated, malformed, or mismatched identity annotations, and for a raw call when an
/// expected configuration was supplied.
pub fn validate_custom_call_identity<Extension: PortableKernelExtension>(
    operation: &CustomCallOperation,
    kernel: &VerifiedKernel<'_, Extension>,
    expected_configuration: Option<(&[u8], &[u8])>,
) -> Result<(), KernelCallError> {
    let attribute = |name| {
        let mut values = operation.attributes().iter().filter(|(key, _)| key == name).map(|(_, value)| value);
        let value = values.next();
        if values.next().is_some() {
            return Err(KernelCallError::Invalid { message: format!("duplicate kernel annotation `{name}`") });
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
        return Err(KernelCallError::Invalid { message: "incomplete or mistyped kernel identity annotations".into() });
    };

    if *schema != i64::from(KERNEL_KEY_VERSION) {
        return Err(KernelCallError::Invalid { message: format!("unsupported kernel identity schema `{schema}`") });
    }

    let is_digest = |value: &str| {
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };

    if !is_digest(semantic) || !is_digest(configuration) {
        return Err(KernelCallError::Invalid { message: "invalid SHA-256 kernel identity annotation".into() });
    }

    if *semantic != hex::encode(Sha256::digest(kernel.definition().semantic_key()?.as_bytes())) {
        return Err(KernelCallError::Invalid {
            message: "kernel semantic digest differs from the verified definition".into(),
        });
    }

    if expected_configuration
        .is_some_and(|(producer, adapter)| configuration_digest(producer, adapter) != *configuration)
    {
        return Err(KernelCallError::Invalid {
            message: "kernel configuration digest differs from the expected binding".into(),
        });
    }

    Ok(())
}

// TODO(eaplatanios): Should this be moved (and renamed) to `ryft_core::operations::custom_call` and perhaps even be
//  defined in the `CustomCallOperation` impl block instead of being a global function?
/// Validates that `inputs` and `outputs` are dense row-major device buffers of static shape, which is what a native
/// kernel that addresses its buffers with strides fixed at compilation requires, and returns their complete row-major
/// operand and result layouts. `owner` names the integration in the error message. An adapter calls this function
/// on the parameter types of its kernel, and binding the custom call then requires every input to have the memory
/// and layout of its parameter.
///
/// # Errors
///
/// Returns [`KernelCallError::Invalid`] if any input or output is not a statically shaped non-zero, non-token device
/// array with an untiled dense row-major layout.
pub fn dense_memory_layouts(
    inputs: &[ArrayType],
    outputs: &[ArrayType],
    owner: &str,
) -> Result<CustomCallMemoryLayouts, KernelCallError> {
    for r#type in inputs.iter().chain(outputs) {
        if r#type.memory() != Memory::Device
            || r#type.static_shape().is_none()
            || matches!(r#type.data_type(), DataType::Zero | DataType::Token)
        {
            return Err(KernelCallError::Invalid { message: format!("{owner} requires static device array buffers") });
        }

        if !r#type.has_contiguous_row_major_layout() {
            return Err(KernelCallError::Invalid {
                message: format!("{owner} requires untiled dense row-major array layouts"),
            });
        }
    }

    Ok(CustomCallMemoryLayouts {
        operands: inputs.iter().map(|r#type| (0..r#type.rank()).rev().collect()).collect(),
        results: outputs.iter().map(|r#type| (0..r#type.rank()).rev().collect()).collect(),
    })
}

// TODO(eaplatanios): Should we be moved (and renamed) to `ryft_pjrt` somewhere?
/// Registers handler state metadata when requested and otherwise dispatches a typed XLA FFI invocation. The callback
/// selects the execution stages it handles. Panics inside `callback` are caught at the FFI boundary and translated into
/// [`FfiError::Internal`] rather than unwinding across `extern "C"`. XLA takes ownership of any returned native error.
/// If `frame` is null or exposes no [`FfiApi`](ryft_pjrt::extensions::ffi::FfiApi), no native error object can be
/// constructed and this function returns a null pointer.
///
/// # Safety
///
/// `frame` exposes the raw [`XLA_FFI_CallFrame`] pointer passed by XLA to an `extern "C"` FFI handler. Dereferencing
/// it is unsafe because Rust cannot verify that the pointer is valid, aligned, or backed by a live XLA invocation
/// frame. XLA must own `frame` and keep it valid for the invocation under the contract of [`FfiCallFrame::from_c_api`].
/// This function is exposed so platform crates (e.g., `ryft-cuda` and `ryft-rocm`) can implement `extern "C"` XLA FFI
/// handlers without duplicating metadata registration, error conversion, and unwind containment.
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
    let outcome = catch_unwind(AssertUnwindSafe(|| callback(&frame))).unwrap_or_else(|payload| {
        let message = catch_unwind(AssertUnwindSafe(move || {
            let message = if let Some(message) = payload.downcast_ref::<&str>() {
                format!("kernel FFI handler panicked: {message}")
            } else if let Some(message) = payload.downcast_ref::<String>() {
                format!("kernel FFI handler panicked: {message}")
            } else {
                "kernel FFI handler panicked".to_owned()
            };
            drop(payload);
            message
        }))
        .unwrap_or_else(|nested_payload| {
            std::mem::forget(nested_payload);
            "kernel FFI handler panicked while dropping panic payload".to_owned()
        });
        Err(FfiError::internal(message))
    });

    match outcome {
        Ok(()) => std::ptr::null_mut(),
        Err(error) => unsafe {
            // SAFETY: The frame's API remains live and the caller transfers the returned error to XLA.
            error.to_c_api(api)
        },
    }
}

// TODO(eaplatanios): Review from here onwards.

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
) -> Result<(FfiExecutionContext<'o>, *mut c_void), FfiError> {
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
            "{owner} buffer differs from its declared element type or shape",
        )));
    }
    Ok(())
}

/// Returns whether the custom call carries the Ryft kernel schema marker.
pub(crate) fn is_kernel_custom_call(operation: &CustomCallOperation) -> bool {
    operation.attributes().iter().any(|(name, _)| name == KERNEL_SCHEMA_ATTRIBUTE)
}

/// Returns the custom call for `operation` adapted to the placement of `input_types`.
///
/// The output of a read-write parameter is the storage of its input, and a custom call requires an aliased output to
/// have exactly the type of the input that it aliases. A kernel call types that output accordingly, so the returned
/// call declares every aliased output with the type of its input. Every other output keeps its original declaration,
/// from which a custom call infers the same type as the kernel call. The returned call is checked by inferring its
/// outputs on `input_types` and comparing them with those of the kernel call, so a selected call always has the
/// output types of the call that it replaces.
///
/// # Errors
///
/// Returns the [`TypeError`] of [`KernelCallOperation::output_types_for`] for inputs that the kernel call rejects, and
/// a [`TypeError`] when the custom call infers other output types than the kernel call.
fn placed_custom_call(
    operation: &KernelCallOperation,
    custom_call: &CustomCallOperation,
    input_types: &[Type],
) -> Result<CustomCallOperation, TypeError> {
    let logical = operation.output_types_for(input_types)?;
    let mut output_types = custom_call.output_types().to_vec();
    for alias in custom_call.input_output_aliases() {
        if let (Some(output), Some(Type::Array(r#type))) =
            (output_types.get_mut(alias.output_index()), logical.get(alias.output_index()))
        {
            // Keep the physical layout declared by the adapter. Inference below rejects any layout mismatch against
            // the aliased input type.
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
    if placed.infer_output_types(&array_types(input_types), &[])? != array_types(&logical) {
        return Err(TypeError::invalid(
            "selected kernel custom call does not have the output types of the kernel call that it replaces",
        ));
    }
    Ok(placed)
}

/// Validates that the effects of a verified kernel consist only of its confined local reference state and optional
/// ordered assertions, returning the single external effect class that a compiled custom call must preserve (if any).
fn validate_kernel_effects(effects: &EffectsSummary) -> Result<Option<EffectClass>, KernelCallError> {
    // The immutable verified definition owns every body reference input and forbids reference constants, captures,
    // consumption, and escaping references. Removing only this local `OrderedState` is semantic reference discharge
    // at the operation boundary. External effects need a separately supported token ABI. The effects of a verified
    // kernel include the assertions of mappings that may fail, which the custom call must preserve like assertions
    // of the body, and exclude the assertion that keeps a call alive until static qualification completes.
    if effects.has_explicit_ordered_state() {
        return Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedState });
    }
    let mut required_effect = None;
    for effect in effects.classes() {
        match effect {
            EffectClass::OrderedState => (),
            EffectClass::OrderedAssertion => required_effect = Some(effect),
            _ => return Err(KernelCallError::UnsupportedEffect { effect }),
        }
    }
    Ok(required_effect)
}

/// Validates that one kernel input's `sharding` is already local to a single device given `bound_axes`, which maps
/// each mesh axis name bound by an enclosing manual region to the [`LogicalMesh`] of that region.
fn validate_kernel_input_sharding(
    index: usize,
    sharding: &Sharding,
    bound_axes: &BTreeMap<String, LogicalMesh>,
) -> Result<(), KernelCallError> {
    if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
        return Err(KernelCallError::Invalid {
            message: format!("kernel input {index} carries a pending reduction, which a kernel cannot complete"),
        });
    }
    let mut axes = sharding.varying_manual_axes().clone();
    for dimension in sharding.dimensions() {
        match dimension {
            ShardingDimension::Replicated => {}
            ShardingDimension::Sharded(names) => axes.extend(names.iter().cloned()),
            ShardingDimension::Unconstrained => {
                return Err(KernelCallError::Invalid {
                    message: format!(
                        "kernel input {index} has an unconstrained dimension placement, so it is not known to be \
                         a local shard",
                    ),
                });
            }
        }
    }
    if let Some(axis) = axes.iter().find(|axis| {
        sharding.mesh().axis_type(axis) != Some(MeshAxisType::Manual)
            || !bound_axes.get(*axis).is_some_and(|bound_mesh| bound_mesh.has_same_topology(sharding.mesh()))
    }) {
        return Err(KernelCallError::Invalid { message: unbound_kernel_axis_message(index, axis) });
    }
    Ok(())
}

/// Requires the array inputs of a kernel call to be manual shards that are already local, because kernel selection
/// relies on the surrounding program for partitioning and collectives. The declared parameter types omit placement,
/// so `inputs` are the types of the values that the call receives. Every diagnostic names the input and what keeps
/// it from being local.
fn validate_kernel_sharding(
    inputs: &[ArrayType],
    bound_axes: &BTreeMap<String, LogicalMesh>,
) -> Result<(), KernelCallError> {
    for (index, input) in inputs.iter().enumerate() {
        let Some(sharding) = input.sharding() else { continue };
        validate_kernel_input_sharding(index, sharding, bound_axes)?;
    }
    Ok(())
}

/// Validates standalone kernel inputs before AOT compilation or tuning. The input types omit splits along auto
/// mesh axes, so also check the original placement requests. Lowering gives explicit shardings precedence over
/// the placements recorded when specializing the executable.
fn validate_kernel_input_placements(inputs: &[ArrayType], options: &CompilationOptions) -> Result<(), KernelCallError> {
    let bound_axes = BTreeMap::new();
    validate_kernel_sharding(inputs, &bound_axes)?;
    if let Some(shardings) = options.input_shardings() {
        for (index, sharding) in shardings.iter().enumerate() {
            validate_kernel_input_sharding(index, sharding, &bound_axes)?;
        }
    } else if let Some(placements) = options.input_placements() {
        for (index, placement) in placements.iter().enumerate() {
            if let Some(sharding) = placement {
                validate_kernel_input_sharding(index, sharding, &bound_axes)?;
            }
        }
    }
    Ok(())
}

/// Returns the diagnostic for kernel input `index` that is placed on or varies along the mesh axis `axis`, which no
/// enclosing manual region binds. One device cannot run a kernel on such an input, because it holds only a part of
/// it.
fn unbound_kernel_axis_message(index: usize, axis: &str) -> String {
    format!(
        "kernel input {index} is placed on or varies along mesh axis `{axis}`, which no enclosing `shard_map` binds, \
         so one device holds only a part of it; replicate the input along `{axis}` before the call, or apply the \
         kernel inside a `shard_map` over `{axis}`",
    )
}

/// Encodes a pair of binary key components with little-endian 64-bit length prefixes so distinct partitions never
/// collide.
fn encode_length_prefixed_pair(first: &[u8], second: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 * size_of::<u64>() + first.len() + second.len());
    for component in [first, second] {
        bytes.extend_from_slice(&(component.len() as u64).to_le_bytes());
        bytes.extend_from_slice(component);
    }
    bytes
}

/// Hashes the two length-delimited components of the compiler configuration recorded on a custom call.
fn configuration_digest(producer: &[u8], adapter: &[u8]) -> String {
    let mut hash = Sha256::new();
    for component in [producer, adapter] {
        hash.update((component.len() as u64).to_le_bytes());
        hash.update(component);
    }
    hex::encode(hash.finalize())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as StandardError;
    use std::io;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, CustomCallBatching, CustomCallUnrolling, Dimension,
        DimensionBounds, DimensionSubOperation, DimensionType, DimensionValue, DimensionVariable, EffectClasses,
        Layout, MeshAxis, Operation as CoreOperation, Placeholder, ProgramBuilder as CoreProgramBuilder,
        ProvenanceScope, ReferenceRead, ReferenceWrite, Shape, ShardingError, StridedLayout, TiledLayout, Tracer,
        TracingContext,
    };
    use ryft_kernels::{
        BlockMapping, BoundaryPolicy, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, Grid, GridAxis,
        KERNEL_CALL_OPERATION_NAME, KernelCompilationError, KernelOperation as PortableKernelOperation,
        KernelParameter, KernelParameterAccess, MappingExpression, ParameterWindow,
    };
    use ryft_pjrt::extensions::ffi::{
        FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiUserData, XLA_FFI_Handler, XLA_FFI_InternalExtension,
        XLA_FFI_InternalExtension_Type_Metadata, XLA_FFI_Metadata, XLA_FFI_Metadata_Extension,
    };
    use ryft_pjrt::{ExecutionDeviceInputs, Program as PjrtProgram};
    use ryft_xla_sys::bindings::XLA_FFI_GetApi;

    use crate::sessions::runtimes::execution_context_options;
    use crate::tests::{cpu_client, ffi_buffer, hash_of, test_compilation_options};
    use crate::{Constant, Error, LoweringOptions, Operation, ProgramLoweringExtension};

    use super::*;

    /// Typed fixture compiler of any extension family that admits only a caller-selected target and retains exact
    /// option identity.
    pub(super) struct FixtureCompiler;

    impl<Extension: PortableKernelExtension> KernelCompiler<Extension> for FixtureCompiler {
        type Target = FixtureTarget;
        type Options = u32;
        type Output = ();
        type Error = io::Error;

        fn configuration_key(
            &self,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<io::Error>> {
            let _ = schedule;
            let mut key = vec![u8::from(matches!(target, FixtureTarget::Available))];
            key.extend_from_slice(&options.to_le_bytes());
            Ok(key)
        }

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            let _ = (kernel, options, schedule);
            if matches!(target, FixtureTarget::Available) {
                Ok(())
            } else {
                Err(KernelCompilationError::Unavailable { message: "fixture target unavailable".to_owned() })
            }
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            self.admit(kernel, target, options, schedule)?;
            if *options == u32::MAX {
                return Err(KernelCompilationError::Compiler(io::Error::other("fixture compiler failed")));
            }
            Ok(())
        }
    }

    /// Explicit fixture target whose admission checks the actual execution platform first.
    pub(super) enum FixtureTarget {
        Available,
        Unavailable,
    }

    impl KernelTarget for FixtureTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            if facts.platform_name() != "fixture" {
                return Err(KernelCallError::Invalid { message: "fixture execution platform mismatch".to_owned() });
            }
            Ok(())
        }
    }

    /// Emits the logical kernel boundary for a test handler whose name also identifies the adapter.
    pub(super) struct FixtureAdapter(&'static str);

    impl FixtureAdapter {
        /// Selects the custom call handler named by `target`.
        pub(super) fn new(target: &'static str) -> Self {
            Self(target)
        }
    }

    impl<Extension: PortableKernelExtension> KernelCustomCallAdapter<(), Extension> for FixtureAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(self.0.as_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = output;
            let operation = kernel.definition().operation();
            let mut call = CustomCallOperation::new(self.0, operation.parameter_output_types().cloned().collect());
            for (output, input) in operation.aliases() {
                call = call.with_input_output_alias(input, output)?;
            }
            Ok(call)
        }
    }

    /// A native CPU handler implements the kernel, so the compiler only supplies a configuration key.
    struct CpuCompiler;

    impl KernelCompiler for CpuCompiler {
        type Target = CpuTarget;
        type Options = Vec<u8>;
        type Output = ();
        type Error = Infallible;

        fn configuration_key(
            &self,
            target: &CpuTarget,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
            let _ = (target, schedule);
            Ok(options.clone())
        }

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &CpuTarget,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Infallible>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &CpuTarget,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Infallible>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }
    }

    /// Admits the execution facts of any CPU client used by the tests.
    struct CpuTarget;

    impl KernelTarget for CpuTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            let _ = facts;
            Ok(())
        }
    }

    /// Binds a registered CPU FFI handler for staging, AOT compilation, or distributed execution.
    pub(super) fn cpu_binding(
        compiler_key: &[u8],
        target: &'static str,
        maximum_programs: usize,
    ) -> KernelCompilerBinding {
        KernelCompilerBinding::new(
            CpuCompiler,
            CpuTarget,
            compiler_key.to_vec(),
            KernelSchedule::default(),
            FixtureAdapter::new(target),
            maximum_programs,
        )
        .unwrap()
    }

    /// Shares an inert compiler identity for option, selection, and persistence tests.
    pub(crate) fn binding(options: u32) -> KernelCompilerBinding {
        KernelCompilerBinding::new(
            FixtureCompiler,
            FixtureTarget::Available,
            options,
            KernelSchedule::default(),
            FixtureAdapter::new("ryft.test.aot"),
            1,
        )
        .unwrap()
    }

    /// A scalar identity with a functional read-write alias and no external reference slot.
    pub(super) fn definition() -> KernelDefinition {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// An in-place copy over two grid points whose window starts at `1 - coordinate`. The coordinate type admits
    /// values up to 3, so the mapping requires a runtime assertion, although no point of the grid fails it.
    pub(super) fn mapping_assertion_definition() -> KernelDefinition {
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
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadWrite,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// Builds an empty CPU call frame with the linked runtime's error API and no PJRT execution context.
    fn empty_ffi_frame() -> XLA_FFI_CallFrame {
        // SAFETY: All fields are integer or pointer values. XLA is never asked to dereference an operand or context.
        let mut frame: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        frame.struct_size = size_of::<XLA_FFI_CallFrame>();
        // SAFETY: The linked runtime owns this static API table.
        frame.api = unsafe { XLA_FFI_GetApi().cast() };
        frame
    }

    /// Returns a fixed custom call so that each test case isolates one boundary check.
    struct FixedAdapter(CustomCallOperation);

    impl KernelCustomCallAdapter<()> for FixedAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(b"ryft.test.fixed.schema1".to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = (kernel, output);
            Ok(self.0.clone())
        }
    }

    /// A versioned deferred compiler input owned independently of any XLA representation.
    struct DeferredCopy {
        /// Exact decoder schema version.
        schema: u32,
    }

    /// XLA decoder integration for the fixture's explicit deferred schema.
    struct DeferredAdapter;

    impl KernelCustomCallAdapter<DeferredCopy> for DeferredAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(b"ryft.test.deferred_copy.schema1".to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &DeferredCopy,
        ) -> Result<CustomCallOperation, KernelCallError> {
            if output.schema != 1 {
                return Err(KernelCallError::Invalid {
                    message: format!("unsupported deferred copy schema `{}`", output.schema),
                });
            }
            let logical = kernel.definition().operation();
            if logical.parameters().len() != 1 || logical.parameters()[0].access() != KernelParameterAccess::ReadWrite {
                return Err(KernelCallError::Invalid {
                    message: "deferred copy expects one read-write parameter".to_owned(),
                });
            }
            Ok(CustomCallOperation::new("ryft.test.deferred_copy", vec![logical.parameters()[0].r#type().into_owned()])
                .with_attribute("deferred.schema", i64::from(output.schema))
                .with_input_output_alias(0, 0)?)
        }
    }

    /// Compiler that returns a typed deferred payload, exercising ordinary admission and configuration identity.
    #[derive(Default)]
    struct DeferredCompiler {
        /// The tool version can change while the compiler produces the deferred payload.
        version: Cell<u32>,

        /// A simulated upgrade to apply during compilation.
        upgrade: Option<u32>,
    }

    impl KernelCompiler for DeferredCompiler {
        type Target = bool;
        type Options = u32;
        type Output = DeferredCopy;
        type Error = Infallible;

        fn configuration_key(
            &self,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
            let _ = (target, schedule);
            Ok([self.version.get().to_le_bytes(), options.to_le_bytes()].concat())
        }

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

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<DeferredCopy, KernelCompilationError<Infallible>> {
            self.admit(kernel, target, options, schedule)?;
            if let Some(version) = self.upgrade {
                self.version.set(version);
            }
            Ok(DeferredCopy { schema: 1 })
        }
    }

    /// Adapts a deferred copy for tests that consume the selected call or its retained definition.
    fn compiled_copy() -> CompiledKernel {
        let definition = definition();
        let verified = definition.verify().unwrap();
        CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter).unwrap()
    }

    #[test]
    fn test_kernel_call_error() {
        let runtime = KernelCallError::from(PjrtError::invalid_argument("runtime error"));
        assert_eq!(runtime.to_string(), "runtime error");
        assert_eq!(runtime, KernelCallError::from(PjrtError::invalid_argument("runtime error")));
        assert_eq!(hash_of(&runtime), hash_of(&KernelCallError::from(PjrtError::invalid_argument("runtime error"))));

        let platform = KernelCallError::Platform(Arc::new(io::Error::other("platform error")));
        assert_eq!(platform.to_string(), "platform error");
        assert_eq!(platform, platform.clone());
        assert_eq!(hash_of(&platform), hash_of(&platform.clone()));
        assert_ne!(platform, KernelCallError::Platform(Arc::new(io::Error::other("platform error"))));

        let payload = KernelCallError::from(serde_json::from_str::<u8>("x").unwrap_err());
        assert_eq!(payload, payload.clone());
        assert_eq!(hash_of(&payload), hash_of(&payload.clone()));
        assert_ne!(payload, KernelCallError::from(serde_json::from_str::<u8>("x").unwrap_err()));

        let compiler = KernelCallError::Compiler(Arc::new(io::Error::other("compiler failed")));
        assert_eq!(compiler.to_string(), "kernel compilation failed: compiler failed");
        assert_eq!(compiler.source().unwrap().to_string(), "compiler failed");
        assert_eq!(compiler, compiler.clone());
        assert_eq!(hash_of(&compiler), hash_of(&compiler.clone()));
        assert_ne!(compiler, KernelCallError::Compiler(Arc::new(io::Error::other("compiler failed"))));

        let r#type = KernelCallError::from(TypeError::invalid("bad type"));
        assert_eq!(r#type.to_string(), "bad type");
        assert_eq!(r#type, KernelCallError::from(TypeError::invalid("bad type")));

        let definition = KernelCallError::from(KernelError::Type(TypeError::invalid("bad kernel")));
        assert_eq!(definition.to_string(), "invalid kernel custom call: bad kernel");
        assert_eq!(definition, KernelCallError::from(KernelError::Type(TypeError::invalid("bad kernel"))));

        let verification =
            KernelCallError::from(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 });
        assert_eq!(
            verification.to_string(),
            "invalid kernel custom call: kernel qualification requires 2 programs, exceeding the limit 1",
        );

        let invalid = KernelCallError::Invalid { message: "bad call".into() };
        assert_eq!(invalid.to_string(), "invalid kernel custom call: bad call");

        let unsupported = KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo };
        assert_eq!(unsupported.to_string(), "kernel custom call does not support external effect `ordered_io`");

        let map = HashMap::from([(invalid.clone(), 1usize), (unsupported.clone(), 2usize)]);
        assert_eq!(map.get(&invalid), Some(&1));
        assert_eq!(map.get(&unsupported), Some(&2));
        assert_eq!(map.get(&runtime), None);
    }

    #[test]
    fn test_error_from_kernel_call_error() {
        let compiler = KernelCallError::Compiler(Arc::new(io::Error::other("compiler failed")));
        let error = Error::from(compiler.clone());
        assert_eq!(error.to_string(), "kernel compilation failed: compiler failed");
        assert_eq!(error, Error::KernelCall(compiler));
        assert_eq!(error.source().unwrap().to_string(), "compiler failed");
    }

    #[test]
    fn test_compiled_kernel_from_compiler() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let schedule = KernelSchedule::default();
        let compiler = DeferredCompiler::default();
        let first =
            CompiledKernel::from_compiler(&verified, &compiler, &true, &1, &schedule, &DeferredAdapter).unwrap();
        let second =
            CompiledKernel::from_compiler(&verified, &compiler, &true, &2, &schedule, &DeferredAdapter).unwrap();
        assert_eq!(first.definition().semantic_key().unwrap(), second.definition().semantic_key().unwrap());
        assert_ne!(first.custom_call(), second.custom_call());

        let configuration = compiler.configuration_key(&true, &1, &schedule).unwrap();
        let output = DeferredCopy { schema: 1 };
        let adapted = CompiledKernel::from_output(&verified, &configuration, &output, &DeferredAdapter).unwrap();
        assert_eq!(first.custom_call(), adapted.custom_call());
        assert_eq!(
            first.definition().body().effects().classes().into_iter().collect::<Vec<_>>(),
            vec![EffectClass::OrderedState],
        );
        assert!(first.custom_call().effects().classes().is_empty());
        assert!(matches!(
            CompiledKernel::from_compiler(&verified, &compiler, &false, &1, &schedule, &DeferredAdapter),
            Err(KernelCallError::Compiler(error))
                if error.to_string() == "kernel compiler is unavailable: fixture target unavailable",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_compiler_configuration_change() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let compiler = DeferredCompiler { version: Cell::new(1), upgrade: Some(2) };
        let schedule = KernelSchedule::default();
        assert!(matches!(
            CompiledKernel::from_compiler(&verified, &compiler, &true, &1, &schedule, &DeferredAdapter),
            Err(KernelCallError::Invalid { message })
                if message == "kernel compiler configuration changed during compilation",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output() {
        /// Changes only the adapter ABI identity, preserving the emitted payload and logical call.
        struct Adapter(&'static [u8]);

        impl KernelCustomCallAdapter<DeferredCopy> for Adapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
                Ok(self.0.to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &DeferredCopy,
            ) -> Result<CustomCallOperation, KernelCallError> {
                DeferredAdapter.custom_call(kernel, output)
            }
        }

        let definition = definition();
        let verified = definition.verify().unwrap();
        let output = DeferredCopy { schema: 1 };
        let first = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let repeated = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let changed = CompiledKernel::from_output(&verified, b"a", &output, &Adapter(b"bd")).unwrap();
        let repartitioned = CompiledKernel::from_output(&verified, b"ab", &output, &Adapter(b"c")).unwrap();
        assert_eq!(first.custom_call(), repeated.custom_call());
        assert_ne!(first.custom_call(), changed.custom_call());
        assert_ne!(first.custom_call(), repartitioned.custom_call());

        // `Arc<A>` forwards `KernelCustomCallAdapter` without a wrapper type.
        let shared = CompiledKernel::from_output(&verified, b"a", &output, &Arc::new(Adapter(b"bc"))).unwrap();
        assert_eq!(shared.custom_call(), first.custom_call());
    }

    #[test]
    fn test_compiled_kernel_from_output_configuration_change() {
        /// Simulates an adapter switching handler versions as it translates a deferred output.
        struct ChangingAdapter(Cell<u8>);

        impl KernelCustomCallAdapter<DeferredCopy> for ChangingAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
                Ok(vec![self.0.get()])
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &DeferredCopy,
            ) -> Result<CustomCallOperation, KernelCallError> {
                self.0.set(2);
                DeferredAdapter.custom_call(kernel, output)
            }
        }

        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter = ChangingAdapter(Cell::new(1));
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &adapter),
            Err(KernelCallError::Invalid { message })
                if message == "kernel custom call adapter configuration changed during compilation",
        ));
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
        let verified = definition.verify().unwrap();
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
        let unknown = self::definition();
        let unknown = unknown.verify().unwrap();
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
        let verified = definition.verify().unwrap();
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"configuration", &DeferredCopy { schema: 2 }, &DeferredAdapter),
            Err(KernelCallError::Invalid { message }) if message == "unsupported deferred copy schema `2`",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output_accepts_reordered_aliases() {
        let scalar = ArrayType::scalar(DataType::I32);
        let parameter = KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter; 2]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            references[1].write(&references[1].read()?)
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let reversed = CustomCallOperation::new("test.reversed", vec![scalar; 2])
            .with_input_output_alias(1, 1)
            .unwrap()
            .with_input_output_alias(0, 0)
            .unwrap();
        let compiled = CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(reversed.clone())).unwrap();
        assert_eq!(compiled.custom_call().input_output_aliases(), reversed.input_output_aliases());
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_changed_aliases() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let call = CustomCallOperation::new("test.changed", vec![ArrayType::scalar(DataType::I32)]);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(call)),
            Err(KernelCallError::Invalid { message })
                if message == "compiler aliases differ from the logical kernel aliases",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_added_effects() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let call = DeferredAdapter.custom_call(&verified, &DeferredCopy { schema: 1 }).unwrap();
        let adapter = FixedAdapter(call.with_effect_class(EffectClass::OrderedIo));
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &adapter),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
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
            let verified = definition.verify().unwrap();
            assert!(matches!(
                CompiledKernel::from_output(&verified, b"config", &DeferredCopy { schema: 1 }, &DeferredAdapter),
                Err(KernelCallError::UnsupportedEffect { effect: actual }) if actual == effect,
            ));
        }
    }

    #[test]
    fn test_compiled_kernel_from_output_mapping_assertions() {
        let definition = mapping_assertion_definition();
        assert_eq!(definition.body().effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        assert_eq!(definition.effects().classes(), assertion.union(EffectClasses::single(EffectClass::OrderedState)));
        let verified = definition.verify().unwrap();
        let output = DeferredCopy { schema: 1 };
        let call = DeferredAdapter.custom_call(&verified, &output).unwrap();

        // An adapter without the assertion would discard an observable failure of the mapping, and an adapter
        // declaring an unrelated effect class reports that unsupported effect.
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"configuration", &output, &DeferredAdapter),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        assert!(matches!(
            CompiledKernel::from_output(
                &verified,
                b"configuration",
                &(),
                &FixedAdapter(call.clone().with_effect_class(EffectClass::OrderedIo)),
            ),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
        ));
        let compiled = CompiledKernel::from_output(
            &verified,
            b"configuration",
            &(),
            &FixedAdapter(call.with_effect_class(EffectClass::OrderedAssertion)),
        )
        .unwrap();
        assert_eq!(compiled.custom_call().effects().classes(), assertion);

        // The emitted custom call is ordered through the assertion token chain.
        let vector = ArrayType::new_static(DataType::I32, [2]);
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
        let configuration = configuration_digest(b"configuration", b"ryft.test.fixed.schema1");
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
            "#},
        );
    }

    #[test]
    fn test_compiled_kernel_from_output_qualification_assertion() {
        // An in-place copy whose windows visit the elements in reverse order has no affine proof, so qualification
        // enumerates its grid. Beyond the staging budget its call declares an assertion that keeps it until it is
        // verified, which a pure custom call for the verified kernel need not implement.
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        for programs in [maximum, maximum + 1] {
            let call = KernelCallOperation::from_windows(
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
            let verified = definition.verify_with_limit(programs).unwrap();
            assert!(!verified.effects().classes().contains(EffectClass::OrderedAssertion));
            let adapter = FixtureAdapter::new("ryft.test.aot");
            let compiled = CompiledKernel::from_output(&verified, b"configuration", &(), &adapter).unwrap();
            assert!(compiled.custom_call().effects().classes().is_empty());
        }

        // The assertion of a mapping that may fail at a launch is not discharged by verification.
        let definition = mapping_assertion_definition();
        let verified = definition.verify().unwrap();
        assert_eq!(verified.effects(), definition.effects());
        assert!(verified.effects().classes().contains(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_compiled_kernel_from_output_rejects_invalid_custom_calls() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let changed_output = CustomCallOperation::new("test.fixed", vec![ArrayType::scalar(DataType::F32)])
            .with_input_output_alias(0, 0)
            .unwrap();
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(changed_output)),
            Err(KernelCallError::Invalid { message })
                if message == "compiler output types differ from the logical kernel outputs",
        ));
        for target in ["", "test\0fixed"] {
            let invalid_target =
                CustomCallOperation::new(target, vec![scalar.clone()]).with_input_output_alias(0, 0).unwrap();
            assert!(matches!(
                CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(invalid_target)),
                Err(KernelCallError::Invalid { message })
                    if message == "custom call target must be non-empty and contain no NUL",
            ));
        }
        let reserved_attribute = CustomCallOperation::new("test.fixed", vec![scalar.clone()])
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(reserved_attribute)),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate or reserved custom call attribute `ryft.kernel.schema`",
        ));
        let duplicate_attribute = CustomCallOperation::new("test.fixed", vec![scalar])
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute("custom.key", 1i64)
            .with_attribute("custom.key", 2i64);
        assert!(matches!(
            CompiledKernel::from_output(&verified, b"config", &(), &FixedAdapter(duplicate_attribute)),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate or reserved custom call attribute `custom.key`",
        ));
    }

    #[test]
    fn test_compiled_kernel_definition() {
        let compiled = compiled_copy();
        assert_eq!(compiled.definition().to_source(), Ok(definition().to_source().unwrap()));
    }

    #[test]
    fn test_compiled_kernel_custom_call() {
        let definition = definition();
        let verified = definition.verify().unwrap();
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
            "#},
        );
    }

    #[test]
    fn test_compiled_kernel_bind() {
        let compiled = compiled_copy();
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
    }

    #[test]
    fn test_compiled_kernel_bind_invalid_signature() {
        let compiled = compiled_copy();
        let scalar = ArrayType::scalar(DataType::I32);
        for input in [
            ArrayType::scalar(DataType::F32),
            ArrayType::new_static(DataType::I32, [1]),
            scalar.clone().with_memory(Memory::Host { pinned: true }),
            scalar.with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![]))),
        ] {
            let error = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
                vec![Type::Array(input)],
            )
            .unwrap_err();
            assert_eq!(
                error,
                ProgramError::Type(TypeError::invalid(format!(
                    "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
                ))),
            );
        }
    }

    #[test]
    fn test_compiled_kernel_bind_placed_inputs() {
        let compiled = compiled_copy();

        // The output aliases the input. Its declaration must preserve replication and manual variation.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh, 0);
        for (sharding, expected_program) in [
            (
                replicated.clone(),
                indoc! {r#"
                    lambda %0:i32[][sharding={mesh<['device'=2:manual]>, []}] .
                    let %1:i32[][sharding={mesh<['device'=2:manual]>, []}] = custom_call [
                        target=ryft.test.deferred_copy,
                        deferred.schema=1,
                        ryft.kernel.schema=1,
                        ryft.kernel.semantic="df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d",
                        ryft.kernel.configuration="9b504f8715e50a1265774108552c85c4822b04e39355818c680592419a1e0f7d",
                        input_output_alias=0->0,
                    ] %0
                    in (%1)
                "#},
            ),
            (
                replicated.with_varying_manual_axes(["device"]).unwrap(),
                indoc! {r#"
                    lambda %0:i32[][sharding={mesh<['device'=2:manual]>, [], varying_manual={'device'}}] .
                    let %1:i32[][sharding={mesh<['device'=2:manual]>, [], varying_manual={'device'}}] = custom_call [
                        target=ryft.test.deferred_copy,
                        deferred.schema=1,
                        ryft.kernel.schema=1,
                        ryft.kernel.semantic="df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d",
                        ryft.kernel.configuration="9b504f8715e50a1265774108552c85c4822b04e39355818c680592419a1e0f7d",
                        input_output_alias=0->0,
                    ] %0
                    in (%1)
                "#},
            ),
        ] {
            let placed = Type::Array(ArrayType::scalar(DataType::I32).with_sharding(sharding).unwrap());
            let (output_types, program) = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| compiled.bind(inputs[0].context(), &inputs),
                vec![placed.clone()],
            )
            .unwrap();
            assert_eq!(output_types, vec![placed.clone()]);
            assert_eq!(program.to_string(), expected_program.trim_end());
            let Operation::CustomCall(custom_call) = program.instructions()[0].operation() else {
                panic!("expected a custom call");
            };
            let Type::Array(placed) = placed else { unreachable!() };
            assert_eq!(custom_call.output_types(), std::slice::from_ref(&placed));
            assert_eq!(custom_call.infer_output_types(std::slice::from_ref(&placed), &[]), Ok(vec![placed]));
        }
    }

    #[test]
    fn test_compiled_kernel_into_custom_call() {
        let compiled = compiled_copy();
        assert_eq!(&compiled.clone().into_custom_call(), compiled.custom_call());
    }

    #[test]
    fn test_compiled_kernel_into_parts() {
        let compiled = compiled_copy();
        let (definition, call) = compiled.clone().into_parts();
        assert_eq!(definition.to_source(), Ok(compiled.definition().to_source().unwrap()));
        assert_eq!(&call, compiled.custom_call());
    }

    #[test]
    fn test_validate_custom_call_identity() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter_key = DeferredAdapter.configuration_key().unwrap();

        // Raw calls without annotations pass when no configuration is expected and fail when one is required.
        let raw = CustomCallOperation::new("ryft.test.raw", vec![]);
        assert_eq!(validate_custom_call_identity(&raw, &verified, None), Ok(()));
        assert!(matches!(
            validate_custom_call_identity(&raw, &verified, Some((b"producer", &adapter_key))),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        // Compiled calls pass both without and with the matching producer and adapter configuration bytes.
        let compiled =
            CompiledKernel::from_output(&verified, b"producer", &DeferredCopy { schema: 1 }, &DeferredAdapter).unwrap();
        let call = compiled.custom_call();
        assert_eq!(validate_custom_call_identity(call, &verified, None), Ok(()));
        assert_eq!(validate_custom_call_identity(call, &verified, Some((b"producer", &adapter_key))), Ok(()));

        // Duplicate, incomplete, mistyped, unsupported schema, malformed hex, and mismatched annotations are rejected.
        let duplicate = call.clone().with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            validate_custom_call_identity(&duplicate, &verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate kernel annotation `ryft.kernel.schema`",
        ));

        let incomplete = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            validate_custom_call_identity(&incomplete, &verified, None),
            Err(KernelCallError::Invalid { message })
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
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let bad_schema = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION) + 1)
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, semantic.clone())
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
        assert!(matches!(
            validate_custom_call_identity(&bad_schema, &verified, None),
            Err(KernelCallError::Invalid { message })
                if message == format!("unsupported kernel identity schema `{}`", i64::from(KERNEL_KEY_VERSION) + 1),
        ));

        for malformed in ["abcd".to_owned(), "A".repeat(64), "g".repeat(64)] {
            let bad_hex = CustomCallOperation::new("ryft.test.raw", vec![])
                .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
                .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, malformed)
                .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
            assert!(matches!(
                validate_custom_call_identity(&bad_hex, &verified, None),
                Err(KernelCallError::Invalid { message })
                    if message == "invalid SHA-256 kernel identity annotation",
            ));
        }

        let semantic_mismatch = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, "0".repeat(64))
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration);
        assert!(matches!(
            validate_custom_call_identity(&semantic_mismatch, &verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));

        assert!(matches!(
            validate_custom_call_identity(call, &verified, Some((b"other", &adapter_key))),
            Err(KernelCallError::Invalid { message })
                if message == "kernel configuration digest differs from the expected binding",
        ));
    }

    #[test]
    fn test_dense_memory_layouts() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let scalar = ArrayType::scalar(DataType::F32);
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
                dense_memory_layouts(&[matrix.clone().with_layout(layout.clone())], &[], "fixture kernel"),
                Err(KernelCallError::Invalid { message })
                    if message == "fixture kernel requires untiled dense row-major array layouts",
            ));
            assert!(matches!(
                dense_memory_layouts(&[], &[matrix.clone().with_layout(layout)], "fixture kernel"),
                Err(KernelCallError::Invalid { message })
                    if message == "fixture kernel requires untiled dense row-major array layouts",
            ));
        }
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "n",
                DimensionBounds::non_negative(Some(4)).unwrap(),
            ))]),
        );
        for invalid in [
            scalar.with_memory(Memory::Host { pinned: false }),
            dynamic,
            ArrayType::scalar(DataType::Zero),
            ArrayType::scalar(DataType::Token),
        ] {
            assert!(matches!(
                dense_memory_layouts(std::slice::from_ref(&invalid), &[], "fixture kernel"),
                Err(KernelCallError::Invalid { message })
                    if message == "fixture kernel requires static device array buffers",
            ));
            assert!(matches!(
                dense_memory_layouts(&[], &[invalid], "fixture kernel"),
                Err(KernelCallError::Invalid { message })
                    if message == "fixture kernel requires static device array buffers",
            ));
        }
    }

    #[test]
    fn test_handle_ffi_call() {
        let mut frame = empty_ffi_frame();
        // SAFETY: The frame and API remain live for the duration of the call.
        let error = unsafe { handle_ffi_call(&mut frame, FfiTypeId::UNKNOWN, |_| Ok(())) };
        assert!(error.is_null());

        // Callback error is converted into an owned XLA FFI error.
        let mut frame = empty_ffi_frame();
        // SAFETY: The frame and API remain live and the callback only returns an error.
        let error =
            unsafe { handle_ffi_call(&mut frame, FfiTypeId::UNKNOWN, |_| Err(FfiError::invalid_argument("fixture"))) };
        let api = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap().api().unwrap();
        assert!(matches!(
            unsafe { FfiError::from_c_api(error, api) },
            Ok(Some(FfiError::InvalidArgument { message, .. })) if message == "fixture",
        ));
    }

    #[test]
    fn test_handle_ffi_call_invalid_frame() {
        // Null frame returns null without invoking the callback.
        let mut invoked = false;
        // SAFETY: Passing a null frame exercises the null-frame guard without dereferencing.
        let error = unsafe {
            handle_ffi_call(std::ptr::null_mut(), FfiTypeId::UNKNOWN, |_| {
                invoked = true;
                Ok(())
            })
        };
        assert!(error.is_null());
        assert!(!invoked);

        // A frame without an XLA FFI API returns null without invoking the callback.
        let mut frame_without_api = empty_ffi_frame();
        frame_without_api.api = std::ptr::null();
        let mut invoked = false;
        // SAFETY: The frame has a valid `struct_size` and null API pointer.
        let error = unsafe {
            handle_ffi_call(&mut frame_without_api, FfiTypeId::UNKNOWN, |_| {
                invoked = true;
                Ok(())
            })
        };
        assert!(error.is_null());
        assert!(!invoked);
    }

    #[test]
    fn test_handle_ffi_call_metadata() {
        // Metadata registration populates `state_type_id` without invoking the callback.
        let mut metadata: XLA_FFI_Metadata = unsafe { std::mem::zeroed() };
        metadata.struct_size = size_of::<XLA_FFI_Metadata>();
        let mut extension = XLA_FFI_Metadata_Extension {
            extension_base: XLA_FFI_InternalExtension {
                struct_size: size_of::<XLA_FFI_Metadata_Extension>(),
                r#type: XLA_FFI_InternalExtension_Type_Metadata,
                next: std::ptr::null_mut(),
            },
            metadata: &mut metadata,
        };
        let mut metadata_frame = empty_ffi_frame();
        metadata_frame.extension_start = (&mut extension as *mut XLA_FFI_Metadata_Extension).cast();
        let state_type_id = FfiTypeId::new(77);
        let mut invoked = false;
        // SAFETY: `metadata_frame`, `extension`, and `metadata` remain live for the duration of the call.
        let error = unsafe {
            handle_ffi_call(&mut metadata_frame, state_type_id, |_| {
                invoked = true;
                Ok(())
            })
        };
        assert!(error.is_null());
        assert!(!invoked);
        assert_eq!(metadata.state_type_id.type_id, 77);
    }

    #[test]
    fn test_handle_ffi_call_panics() {
        /// Exercises unwind containment when destroying the callback's panic payload also panics.
        struct PanickingDropPayload;

        impl Drop for PanickingDropPayload {
            fn drop(&mut self) {
                panic!("drop boom");
            }
        }

        // `&str`, `String`, non-string, and drop-panicking payloads inside the callback are caught and converted into
        // `FfiError::Internal` without unwinding across `extern "C"`.
        for (panic_case, expected_message) in [
            (0usize, "kernel FFI handler panicked: boom"),
            (1usize, "kernel FFI handler panicked: owned boom"),
            (2usize, "kernel FFI handler panicked"),
            (3usize, "kernel FFI handler panicked while dropping panic payload"),
        ] {
            let mut frame = empty_ffi_frame();
            // SAFETY: The frame and API remain live and the panic is contained inside `handle_ffi_call`.
            let error = unsafe {
                handle_ffi_call(&mut frame, FfiTypeId::UNKNOWN, |_| match panic_case {
                    0 => panic!("boom"),
                    1 => panic!("{}", "owned boom".to_owned()),
                    2 => std::panic::panic_any(42usize),
                    _ => std::panic::panic_any(PanickingDropPayload),
                })
            };
            let api = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap().api().unwrap();
            assert!(matches!(
                unsafe { FfiError::from_c_api(error, api) },
                Ok(Some(FfiError::Internal { message, .. })) if message == expected_message,
            ));
        }
    }

    #[test]
    fn test_kernel_runtime_data() {
        let mut frame = empty_ffi_frame();
        let frame = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap();
        assert!(matches!(
            kernel_runtime_data(&frame, FfiTypeId::UNKNOWN, "test"),
            Err(FfiError::InvalidArgument { message, .. }) if message == "missing session test runtime",
        ));

        // Execute a real CPU custom call carrying FFI user data to verify both the success path and null-pointer
        // rejection.
        const TARGET: &str = "ryft.tests.kernel_runtime_data";
        const RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::new(0x5259_4654_0000_0099);
        static OBSERVED: AtomicUsize = AtomicUsize::new(0);
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        /// Reads the runtime value while the submitting test still owns the execution context.
        unsafe extern "C" fn runtime_data_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns `call_frame` for the duration of this handler invocation.
            unsafe {
                handle_ffi_call(call_frame, FfiTypeId::UNKNOWN, |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    let (_context, pointer) = kernel_runtime_data(frame, RUNTIME_TYPE_ID, "test")?;
                    // SAFETY: The test registers a pointer to a live `usize` value on the stack.
                    let value = *(pointer as *const usize);
                    OBSERVED.store(value, Ordering::SeqCst);
                    Ok(())
                })
            }
        }

        let client = cpu_client(1);
        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    TARGET,
                    client.platform_name().unwrap(),
                    FfiHandler::from(runtime_data_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });
        let mlir = formatdoc! {"
            module {{
              func.func @main() {{
                stablehlo.custom_call @{TARGET}() {{api_version = 4 : i32, has_side_effect = true}} : () -> ()
                return
              }}
            }}
        "};
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: mlir.into_bytes() }, &test_compilation_options(client, None))
            .unwrap();

        // Valid non-null user data succeeds and exposes the registered pointer.
        let mut payload = 12345usize;
        let context = client.execution_context().unwrap();
        // SAFETY: `payload` stays alive until `execution` completes below.
        unsafe {
            context
                .add_ffi_user_data(FfiUserData::new(RUNTIME_TYPE_ID, (&mut payload as *mut usize).cast()))
                .unwrap();
        }
        let custom_options = execution_context_options();
        let execution = executable
            .execute(
                vec![ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(context),
                None,
                None,
                None,
                &custom_options,
            )
            .unwrap();
        execution.block_until_ready().unwrap();
        assert_eq!(OBSERVED.load(Ordering::SeqCst), 12345);

        // A registered null user data pointer is rejected with the missing-runtime diagnostic.
        let null_context = client.execution_context().unwrap();
        // SAFETY: Registering a null pointer exercises the null check in `kernel_runtime_data` without dereferencing.
        unsafe {
            null_context.add_ffi_user_data(FfiUserData::new(RUNTIME_TYPE_ID, std::ptr::null_mut())).unwrap();
        }
        let error = executable
            .execute(
                vec![ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(null_context),
                None,
                None,
                None,
                &custom_options,
            )
            .and_then(|execution| execution.block_until_ready())
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(
            error,
            PjrtError::InvalidArgument { message, .. } if message.contains("missing session test runtime"),
        ));
    }

    #[test]
    fn test_validate_kernel_buffer() {
        let descriptor = ffi_buffer(FfiBufferType::I32, &[0; 24], &[2, 3]);
        // SAFETY: The descriptor borrows static data and dimensions for the duration of the test.
        let buffer = unsafe { FfiBuffer::from_c_api(&descriptor) }.unwrap();
        assert_eq!(validate_kernel_buffer(&buffer, FfiBufferType::I32, &[2, 3], "test"), Ok(()));
        for (element_type, shape) in
            [(FfiBufferType::F32, &[2, 3][..]), (FfiBufferType::I32, &[3, 2]), (FfiBufferType::I32, &[2])]
        {
            assert!(matches!(
                validate_kernel_buffer(&buffer, element_type, shape, "test"),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "test buffer differs from its declared element type or shape",
            ));
        }

        // Negative dimensions cannot satisfy any static `usize` extent.
        let negative_descriptor = ffi_buffer(FfiBufferType::I32, &[], &[-1, 3]);
        // SAFETY: Only the static dimension metadata is inspected. No data is read.
        let negative_buffer = unsafe { FfiBuffer::from_c_api(&negative_descriptor) }.unwrap();
        assert!(matches!(
            validate_kernel_buffer(&negative_buffer, FfiBufferType::I32, &[usize::MAX, 3], "test"),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "test buffer differs from its declared element type or shape",
        ));
    }

    #[test]
    fn test_is_kernel_custom_call() {
        let raw = CustomCallOperation::new("ryft.test.raw", vec![]);
        assert!(!is_kernel_custom_call(&raw));
        let marked = raw.with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(is_kernel_custom_call(&marked));
    }

    #[test]
    fn test_placed_custom_call() {
        let scalar = ArrayType::scalar(DataType::I32);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let custom_call = CustomCallOperation::new("ryft.test.copy", vec![scalar.clone()]);

        // Non-aliased write-only output preserves its declaration and matches the kernel call's inferred output.
        let placed = placed_custom_call(&operation, &custom_call, &[Type::Array(scalar.clone())]).unwrap();
        assert_eq!(placed, custom_call);

        // Adapting an aliased output for placed inputs preserves input layouts, batching, attributes, aliases, and
        // effect class on the reconstructed custom call.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let row_major = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let aliased_operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    vector.clone().with_layout(row_major.clone()),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let aliased_call =
            CustomCallOperation::new("ryft.test.placed", vec![vector.clone().with_layout(row_major.clone())])
                .with_input_layouts([Some(row_major.clone())])
                .with_batching(CustomCallBatching::Sequential { unroll: CustomCallUnrolling::default() })
                .with_attribute("custom.flag", true)
                .with_input_output_alias(0, 0)
                .unwrap()
                .with_effect_class(EffectClass::OrderedAssertion);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed_vector = vector.with_layout(row_major.clone()).with_sharding(Sharding::replicated(mesh, 1)).unwrap();
        let reconstructed =
            placed_custom_call(&aliased_operation, &aliased_call, &[Type::Array(placed_vector.clone())]).unwrap();
        assert_eq!(reconstructed.output_types(), std::slice::from_ref(&placed_vector));
        assert_eq!(reconstructed.input_layouts(), &[Some(row_major)]);
        assert_eq!(reconstructed.batching(), CustomCallBatching::Sequential { unroll: CustomCallUnrolling::default() });
        assert_eq!(reconstructed.attributes(), aliased_call.attributes());
        assert_eq!(reconstructed.input_output_aliases(), aliased_call.input_output_aliases());
        assert_eq!(reconstructed.effect_class(), Some(EffectClass::OrderedAssertion));

        // Mismatched custom call output type is rejected explicitly.
        let wrong_output = CustomCallOperation::new("ryft.test.copy", vec![ArrayType::scalar(DataType::F32)]);
        assert_eq!(
            placed_custom_call(&operation, &wrong_output, &[Type::Array(scalar)]),
            Err(TypeError::invalid(
                "selected kernel custom call does not have the output types of the kernel call that it replaces",
            )),
        );
    }

    #[test]
    fn test_validate_kernel_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])])
            .unwrap()
            .with_varying_manual_axes(["device"])
            .unwrap();
        let local = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let bound = BTreeMap::from([("device".to_owned(), mesh.clone())]);
        validate_kernel_sharding(std::slice::from_ref(&local), &bound).unwrap();
        assert!(matches!(
            validate_kernel_sharding(std::slice::from_ref(&local), &BTreeMap::new()),
            Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));

        // A bound axis with the same name and size on a different mesh topology does not bind this shard.
        let different_size_mesh =
            LogicalMesh::new(vec![MeshAxis::new("device", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        assert!(matches!(
            validate_kernel_sharding(
                std::slice::from_ref(&local),
                &BTreeMap::from([("device".to_owned(), different_size_mesh)]),
            ),
            Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));
        let different_topology_mesh = LogicalMesh::new(vec![
            MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("other", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        assert!(matches!(
            validate_kernel_sharding(&[local], &BTreeMap::from([("device".to_owned(), different_topology_mesh)])),
            Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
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
            Err(KernelCallError::Invalid { message })
                if message == "kernel input 0 has an unconstrained dimension placement, so it is not known to be a \
                               local shard",
        ));
        for pending_sharding in [
            Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["device"]).unwrap(),
            Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["device"]).unwrap(),
        ] {
            let pending = ArrayType::new_static(DataType::F32, [8]).with_sharding(pending_sharding).unwrap();
            assert!(matches!(
                validate_kernel_sharding(&[pending], &bound),
                Err(KernelCallError::Invalid { message })
                    if message == "kernel input 0 carries a pending reduction, which a kernel cannot complete",
            ));
        }
        assert_eq!(
            unbound_kernel_axis_message(0, "device"),
            "kernel input 0 is placed on or varies along mesh axis `device`, which no enclosing `shard_map` binds, so \
             one device holds only a part of it; replicate the input along `device` before the call, or apply the \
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
