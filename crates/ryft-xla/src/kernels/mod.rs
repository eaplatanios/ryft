//! Kernel staging, compilation, and execution in XLA programs.
//!
//! # Staging and Compilation
//!
//! [`KernelCallContext::call_kernel`](ryft_kernels::KernelCallContext::call_kernel) attaches a kernel call and its
//! body to the surrounding program for batching, control flow, and rematerialization. For projected arrays, use
//! [`KernelCallContext::call_projected_kernel`](ryft_kernels::KernelCallContext::call_projected_kernel). Both
//! functions accept portable kernels and kernels with compiler extensions that convert into [`KernelExtension`].
//!
//! Tracing records the call without acquiring native runtime resources. During lowering, XLA uses the
//! [`KernelCompilerBinding`] from the compilation options or session to compile the body and replace the call with
//! a custom call. The resulting program shares the in-memory cache and PJRT completion fences of other XLA
//! programs. A live [`Session`](crate::Session) can also execute the call directly.
//!
//! Platform crates own their compiler outputs and implement the [`KernelCustomCallAdapter`] trait defined
//! here to validate and translate those outputs into custom calls. [`KernelCustomCall::from_compiler`] and
//! [`KernelCustomCall::from_output`] retain the verified source alongside the selected [`CustomCallOperation`].
//! Use [`KernelCustomCall::bind`] to stage that call or [`KernelCustomCall::operation`] to inspect it.
//! Adapters can use [`KernelCallOperationExtension`] to check buffer layouts and
//! [`CustomCallOperationKernelExtension`] to inspect and validate a custom call's kernel identity annotations.
//!
//! Differentiation derives new kernels from the body of a kernel. Forward mode computes the primal outputs and
//! their tangents in one kernel call if the body satisfies [`VerifiedKernel::jvp`]. For other bodies and inside a
//! [`shard_map`](ryft_core::shard_map()), it calls the original kernel and then a derived kernel that computes the
//! tangents. Linearization and reverse mode always call the original kernel and then derived kernels that compute the
//! tangents or cotangents. [`KernelStagingContext`](KernelStagingContext#automatic-derivatives) shows these calls.
//!
//! Aliases and native peer calls need an explicit rule. For rules traced immediately, attach the programs
//! with [`KernelStagingContext::stage_kernel_with_jvp`], [`KernelStagingContext::stage_kernel_with_vjp`], or
//! [`KernelStagingContext::stage_kernel_with_fallback`]. Use [`KernelStagingContext::stage_kernel_with_rules`] for a
//! registered rule source. A [`composite`](ryft_core::composite) around an ordinary kernel gives its call a derivative
//! or batching rule on [`ArrayTracer`](crate::ArrayTracer) values. The primal retains the native kernel.
//!
//! Staging can defer [verification](KernelDefinition::verify) of a dynamic grid or of a grid that exceeds the default
//! budget, but differentiation cannot. Specialize the grid first, or verify the definition with a larger budget and
//! attach its derivative. In reverse mode, attach a [pullback](VerifiedKernel::pullback), which keeps the larger
//! budget. An attached JVP rule only helps forward mode, because reverse mode transposes it within the default budget.
//!
//! Batching preserves shared scalar prefetch inputs. When a scalar varies across the batch, a scan stages
//! the original call for each item. Native compilation needs concrete grid bounds and prefetch values. Use
//! [`KernelDefinition::specialize_grid`] and [`KernelDefinition::specialize_prefetch`] on the host before staging
//! those calls. Partial evaluation keeps the call in the residual program and rejects a complete set of known
//! prefetch inputs because it cannot implicitly transfer captured XLA values to the host.
//!
//! Per-shard compilation retains the full sharding metadata and requires inputs to be local to the device. Each axis
//! that an input is sharded over or varies along must be manual and bound by an enclosing shard map with the same
//! mesh topology. Kernel selection relies on the surrounding program to perform any necessary partitioning and
//! collectives. Verification rejects unsupported operations in portable kernel bodies, including SPMD collectives,
//! before native compilation.
//!
//! A [`PeerKernel`](ryft_kernels::PeerKernel) can still run inside [`shard_map`](ryft_core::shard_map()) through
//! [`KernelStagingContext::stage_peer_kernel`]. It records ordinary XLA collectives around the local kernel, so the
//! communication pattern and participant axis are part of the enclosing program. Pass the local inputs in declaration
//! order. Replicate the output of a gather or multicast on the participant axis. Shard outputs that vary by rank on
//! that axis. [`KernelStagingContext::stage_peer_protocol`] also transfers windows of the completed outputs in a
//! verified order. A [`PeerKernelBinding`] runs the protocol inside the native kernel instead and is required for
//! [exchange points](ryft_kernels::PeerKernel::exchange_points).
//!
//! A compiler binding can supply a private [`KernelRuntime`] for locally compiled calls. The session initializes
//! it on first use. With a [disk cache](ryft_core::DiskCache), the binding can reuse authenticated local kernel
//! artifacts and executables. It still checks the live target, kernel, and compiler configuration. A cache entry or
//! peer cannot supply the launcher. To execute trusted [`KernelCustomCall`]s or restore serialized executables,
//! register the platform's provider with [`RuntimeExtensions::with_provider`](crate::RuntimeExtensions::with_provider).
//!
//! ## Example
//!
//! Given a portable kernel with at least one array input, stage a function, compile it for the selected mesh,
//! and await its outputs. The binding supplies the launcher when the target requires one.
//!
//! ```no_run
//! # use ryft_core::{DeviceMesh, StagedFunction};
//! # use ryft_kernels::{KernelCallContext, KernelDefinition};
//! # use ryft_xla::{CompilationOptions, Error, KernelCompilerBinding, Session, Type, Value};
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
//!         |_, _, inputs| Ok(inputs[0].context().call_kernel(definition, &inputs)?),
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
//! For different implementations of one public signature, use [`KernelTuner::prepare_contract`]. It accepts an ordinary
//! reference and [`KernelRegion`]s that may each contain several calls. Every proposed write must be an explicit array
//! result. The [selection] module describes qualification and publication of the warmed program.
//!
//! # Ahead-of-Time Deployment
//!
//! [`Session::compile_kernel`](crate::Session::compile_kernel) compiles a standalone program ahead of time so that a
//! compatible session can run it later without invoking the kernel compiler. The resulting [`CompiledKernel`] packages
//! the complete serialized XLA executable, including native backend artifacts, with the verified source, StableHLO,
//! compatibility metadata, and a [`KernelCompilationReport`]. The core source codec rejects unsupported source before
//! native compilation.
//!
//! Pass the compiled kernel directly to [`Session::load_kernel`](crate::Session::load_kernel) or use
//! [`CompiledKernel::serialize`] and [`CompiledKernel::deserialize`] to store it between sessions. Loading checks
//! the compiler binding and live environment and returns a [`LoadedKernel`] for synchronous or asynchronous execution.
//! If compatibility changes, callers can explicitly recompile the retained definition. Only load compiled kernels from
//! trusted sources because their checksums detect corruption and provide no producer authentication.
//!
//! To reuse the same inputs across calls, use [`LoadedKernel::bind`] or [`PreparedKernel::bind`] to create a
//! [`BoundKernel`]. Each [submission](BoundKernel::submit) retains the original inputs and produces independent
//! outputs. Bind a fresh snapshot when the inputs change.
//!
//! # Distributed Execution
//!
//! A program with native kernel calls can run on a mesh that spans several processes, which must all submit it.
//! Each call only accesses buffers on its own device, and XLA collectives exchange data between devices. A
//! [`PeerKernelBinding`] is the exception. Its kernel accesses the buffers of other devices directly. If these
//! belong to other processes, the kernel can only access their outputs, and the devices need a direct connection
//! (e.g., NVLink).
//!
//! XLA uses [`ClientKernelExtension::validate_kernel_participants`] to check the mesh before resharding inputs,
//! donating buffers, or submitting work, including for restored executables and stateful calls. The PJRT
//! [`ExecutionFence`](ryft_pjrt::ExecutionFence) joins completion and asynchronous failures across all
//! participating local devices. It does not report failures of other processes.
//!
//! The [`DistributedRuntime`](crate::DistributedRuntime) owns compilation agreement. Its
//! [artifact exchange](crate::DistributedRuntime::new_compilation_artifact_exchange) addresses every checksummed
//! artifact by its exact persistent compilation key within one launch, so processes may compile programs in different
//! orders. Before receiving an artifact, the follower's [`CompilationCache`](ryft_core::CompilationCache) checks
//! that the leader announced the same key and process count. Callers using the exchange directly can request this
//! check with [`validate_compatibility`](ryft_core::CompilationArtifactExchange::validate_compatibility). The keys
//! include kernel compiler, target, plugin, and topology identities.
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

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use ryft_core::{
    ArrayType, Context, CustomCallAttribute, CustomCallOperation, Device, DeviceMesh, EffectClass, EffectsSummary,
    LogicalMesh, Memory, MeshAxisType, Operation, ProgramError, Sharding, ShardingDimension, TypeError, Typed,
};
use ryft_kernels::{
    KERNEL_KEY_VERSION, KernelCallOperation, KernelCompiler, KernelDefinition, KernelEffects, KernelError,
    KernelExtension as PortableKernelExtension, KernelInitializationError, KernelSchedule, NoKernelExtension,
    VerifiedKernel,
};
use ryft_pjrt::{Client, Error as PjrtError};

use crate::{CompilationOptions, FromPjrt, Type};

pub mod caching;
pub mod compilation;
pub mod distributed;
pub mod execution;
pub mod selection;
pub mod staging;
pub mod tuning;

pub use compilation::{CompiledKernel, CompiledKernelError, KernelCompilationReport, LoadedKernel};
pub use distributed::{DistributedKernel, DistributedKernelError, DistributedKernelOptions};
pub use execution::BoundKernel;
pub use selection::{
    KernelCandidateReport, KernelRegion, KernelSelectionOptions, KernelSelectionReport, PreparedKernel,
};
pub use staging::{
    KernelCompilerBinding, KernelDeviceFacts, KernelExecutionFacts, KernelExtension, KernelOperation, KernelRuntime,
    KernelStagingContext, KernelTarget, PeerKernelBinding,
};
pub use tuning::{
    KernelTuner, KernelTuningBudget, KernelTuningError, KernelTuningRequest, KernelTuningResult, KernelTuningRunner,
    SessionKernelTuningRunner,
};

/// Represents errors produced while compiling a kernel, converting it to an XLA custom call through
/// [`KernelCustomCall`], or validating its participants before execution. Converting to [`Error`](crate::Error)
/// preserves the concrete error in [`Error::KernelCall`](crate::Error::KernelCall). Compiler, platform, and JSON
/// sources compare by identity and are shared by clones of the error.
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

/// Number of private U32 counters appended to each side of a native peer custom call during lowering.
pub(crate) const PEER_COUNTERS_ATTRIBUTE: &str = "ryft.kernel.peer_counters";

/// Increasing U64 indices of the native peer custom call inputs that XLA allocates in collective memory.
pub(crate) const PEER_COLLECTIVE_INPUTS_ATTRIBUTE: &str = "ryft.kernel.peer_collective_inputs";

/// Increasing U64 indices of the native peer custom call outputs that XLA allocates in collective memory.
pub(crate) const PEER_COLLECTIVE_OUTPUTS_ATTRIBUTE: &str = "ryft.kernel.peer_collective_outputs";

/// Custom call attribute recording the schema version of a Ryft kernel call.
const KERNEL_SCHEMA_ATTRIBUTE: &str = "ryft.kernel.schema";

/// Custom call attribute recording the semantic digest of a Ryft kernel.
const KERNEL_SEMANTIC_ATTRIBUTE: &str = "ryft.kernel.semantic";

/// Custom call attribute recording the digest of the compiler and adapter configurations and loop pipeline hints.
const KERNEL_CONFIGURATION_ATTRIBUTE: &str = "ryft.kernel.configuration";

/// Custom call attribute recording the serialized provenance of a Ryft kernel.
const KERNEL_PROVENANCE_ATTRIBUTE: &str = "ryft.kernel.provenance";

/// Validates a kernel compiler's typed output and converts it into an XLA custom call.
///
/// The adapter receives the same [`VerifiedKernel`] as the compiler, so its `Extension` must implement
/// [`KernelExtension`](ryft_kernels::KernelExtension) even when the compiler output is loaded from a cache.
///
/// Implementations are trusted integration code, so they must validate the output's version, buffer argument map,
/// required buffers, target requirements, and serialized payload before returning. The XLA integration supplies the
/// adapter for the compiler's output type, which can stay independent of XLA. Both ready and deferred outputs use
/// this trait, and an adapter for deferred output also validates its native decoder and compiler input schema.
/// Registration and target capability checks must precede native loading or execution.
///
/// Both [`KernelCustomCall`] and [`KernelCompilerBinding`] check the logical signature, aliases and effects after the
/// adapter returns. They record the compiler configuration, loop pipeline hints, and the kernel's semantic digest.
/// A binding can reuse the same operation across calls with the same semantic key and loop hints in one program.
/// Without an exact key, the binding submits each call separately and omits the digest if compilation succeeds.
///
/// An adapter must preserve the kernel's logical inputs and outputs. The XLA integration discharges only the reference
/// state that the definition proves local. An adapter implementing native checked assertions must return precisely
/// [`EffectClass::OrderedAssertion`], preserving their token chain, because the assertions remain observable even
/// when the outputs are unused.
pub trait KernelCustomCallAdapter<Output, Extension: PortableKernelExtension = NoKernelExtension> {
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

    /// Checks whether an authenticated custom call still has a valid native payload and launch ABI for `kernel`. An
    /// adapter opts into disk caching by validating the platform envelope against the live kernel. The default declines
    /// disk caching. Only a binding with a matching [`KernelRuntime`] can use this path, and it verifies the compiler,
    /// adapter and kernel identities independently. Returning `true` grants no runtime access.
    fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_, Extension>, call: &CustomCallOperation) -> bool {
        let _ = (kernel, call);
        false
    }
}

impl<Output, Extension, A> KernelCustomCallAdapter<Output, Extension> for Arc<A>
where
    Extension: PortableKernelExtension,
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

    #[inline]
    fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_, Extension>, call: &CustomCallOperation) -> bool {
        self.as_ref().accepts_cached_call(kernel, call)
    }
}

/// Verified source definition and the canonical custom call built from its compiler output. Selection is explicit, and
/// no constructor falls back to another compiler. The retained definition prevents an opaque payload from masquerading
/// as an unverified kernel. Binding emits the selected custom call only after validating the exact logical inputs. Its
/// attributes participate in existing compilation and persistence keys based on StableHLO.
///
/// The retained [`KernelDefinition`] determines the [extension family](ryft_kernels::KernelExtension) of the call.
/// Portable kernels use [`NoKernelExtension`].
///
/// [`Self::bind`] stages the custom call inside a program that XLA still needs to compile. To compile a standalone
/// executable and retain it in a [`CompiledKernel`], use [`Session::compile_kernel`](crate::Session::compile_kernel).
#[derive(Clone, Debug)]
pub struct KernelCustomCall<Extension: PortableKernelExtension = NoKernelExtension> {
    /// Immutable body and boundary verified before compilation and custom call construction.
    definition: KernelDefinition<Extension>,

    /// Canonical array custom call selected for this exact definition and compiler configuration.
    operation: CustomCallOperation,
}

impl<Extension: PortableKernelExtension> KernelCustomCall<Extension> {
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
        let output = kernel.compile_and_check_configuration(compiler, target, options, schedule, &configuration)?;
        Self::from_output(kernel, &configuration, &output, adapter)
    }

    /// Builds a custom call from an available typed output, permitting use with only a runtime when the output format
    /// supports it. `configuration` must be the complete key emitted by the compiler that produced `output`. Before
    /// using this constructor on reloaded output, the caller must validate the persisted adapter, schema, and plugin
    /// compatibility. The resulting custom call identity also includes the adapter configuration and loop hints.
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
        let semantic = kernel.definition().semantic_key()?;
        let operation =
            kernel.build_custom_call(Some(&semantic), configuration, output, adapter, &adapter_configuration)?;
        let operation = with_kernel_provenance(kernel.definition(), operation)?;
        Ok(Self { definition: kernel.definition().clone(), operation })
    }

    /// Returns the immutable source retained when the custom call was built.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition<Extension> {
        &self.definition
    }

    /// Returns the selected [`CustomCallOperation`], including deterministic semantic and compiler configuration keys.
    #[inline]
    pub fn operation(&self) -> &CustomCallOperation {
        &self.operation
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
        let input_types = inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();
        let output_types = self.definition.operation().output_types_for(&input_types)?;
        let operation = placed_custom_call(&self.operation, &input_types, &output_types)?;
        context.bind(operation, Vec::new(), inputs)
    }

    /// Consumes this [`KernelCustomCall`] and returns its selected canonical [`CustomCallOperation`].
    #[inline]
    pub fn into_operation(self) -> CustomCallOperation {
        self.operation
    }

    /// Consumes this [`KernelCustomCall`] and returns its retained [`KernelDefinition`] and [`CustomCallOperation`].
    #[inline]
    pub fn into_parts(self) -> (KernelDefinition<Extension>, CustomCallOperation) {
        (self.definition, self.operation)
    }
}

/// Extends [`CustomCallOperation`] with functions for inspecting and validating Ryft kernel identity annotations.
pub trait CustomCallOperationKernelExtension {
    /// Returns whether this custom call carries the `ryft.kernel.schema` attribute. Its presence marks
    /// the call as a kernel even if the schema value is malformed or other annotations are missing.
    /// Use [`Self::validate_kernel_identity`] to check the annotations against a verified kernel.
    fn has_kernel_attribute(&self) -> bool;

    /// Validates the compiler identity annotations of a custom call against its verified source.
    ///
    /// A reusable call must carry the current schema and both SHA-256 digests. The semantic digest must identify
    /// `kernel`. Staged calls without an exact semantic key omit that digest and fail this check. Supply the producer
    /// and adapter keys in `expected_configuration` to check the configuration digest, including the loop hints in
    /// `kernel`. For staged calls the producer key includes the execution facts. A raw call may omit all three
    /// annotations only when `expected_configuration` is [`None`]. Matching digests do not authenticate a native image.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Invalid`] for missing, duplicated, malformed, or mismatched identity annotations and
    /// [`KernelCallError::Type`] if computing the semantic key fails.
    fn validate_kernel_identity<Extension: PortableKernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        expected_configuration: Option<(&[u8], &[u8])>,
    ) -> Result<(), KernelCallError>;
}

impl CustomCallOperationKernelExtension for CustomCallOperation {
    #[inline]
    fn has_kernel_attribute(&self) -> bool {
        self.attributes().iter().any(|(name, _)| name == KERNEL_SCHEMA_ATTRIBUTE)
    }

    fn validate_kernel_identity<Extension: PortableKernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        expected_configuration: Option<(&[u8], &[u8])>,
    ) -> Result<(), KernelCallError> {
        let attribute = |name| {
            let mut values = self.attributes().iter().filter(|(key, _)| key == name).map(|(_, value)| value);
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
            return Err(KernelCallError::Invalid {
                message: "incomplete or mistyped kernel identity annotations".into(),
            });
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

        if expected_configuration.is_some_and(|(producer, adapter)| {
            configuration_digest(kernel.definition(), producer, adapter) != *configuration
        }) {
            return Err(KernelCallError::Invalid {
                message: "kernel configuration digest differs from the expected binding".into(),
            });
        }

        Ok(())
    }
}

/// Extends [`KernelCallOperation`] with buffer validation for XLA custom call adapters.
pub trait KernelCallOperationExtension {
    /// Checks that every parameter is a dense row-major device buffer. Adapters whose kernels assume
    /// fixed row-major strides use this check before binding a custom call. The layout must satisfy
    /// [`ArrayType::has_contiguous_row_major_layout`], which excludes explicit byte strides.
    /// `owner` names the integration in diagnostics.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Invalid`] if a parameter is outside device memory or its layout is not untiled,
    /// dense, and row-major.
    fn validate_dense_row_major_buffers(&self, owner: &str) -> Result<(), KernelCallError>;
}

impl KernelCallOperationExtension for KernelCallOperation {
    fn validate_dense_row_major_buffers(&self, owner: &str) -> Result<(), KernelCallError> {
        // Kernel parameters already have static shapes and physical element types. Checking each parameter once
        // covers both sides of a read-write alias and excludes scalar prefetch values.
        for parameter in self.parameters() {
            let r#type = parameter.r#type();
            if r#type.memory() != Memory::Device {
                return Err(KernelCallError::Invalid {
                    message: format!("{owner} requires static device array buffers"),
                });
            }

            if !r#type.has_contiguous_row_major_layout() {
                return Err(KernelCallError::Invalid {
                    message: format!("{owner} requires untiled dense row-major array layouts"),
                });
            }
        }

        Ok(())
    }
}

/// Extends the PJRT [`Client`] with validation of the devices participating in a kernel call.
pub trait ClientKernelExtension {
    /// Checks that this client's process has at least one device in `mesh` and that this client can address all of its
    /// process's devices in `mesh`. The other devices can belong to other processes, because each process launches only
    /// the kernels of its own devices.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Invalid`] if no device belongs to this client's process or if this client cannot
    /// address one that does, or [`KernelCallError::Runtime`] if querying the client or its devices fails.
    fn validate_kernel_participants(&self, mesh: &DeviceMesh) -> Result<(), KernelCallError>;
}

impl ClientKernelExtension for Client<'_> {
    fn validate_kernel_participants(&self, mesh: &DeviceMesh) -> Result<(), KernelCallError> {
        let process = self.process_index()?;
        let mut devices = mesh.devices().iter().filter(|device| device.process_index() == process).peekable();
        if devices.peek().is_none() {
            return Err(KernelCallError::Invalid {
                message: "kernel execution requires a mesh with a device of the submitting process".to_owned(),
            });
        }

        let addressable =
            self.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<HashSet<_>, _>>()?;
        if devices.any(|device| !addressable.contains(device)) {
            return Err(KernelCallError::Invalid {
                message: "kernel execution requires the submitting client to address every mesh device of its process"
                    .to_owned(),
            });
        }

        Ok(())
    }
}

/// Compiles a verified kernel and builds the custom call shared by direct and staged XLA compilation.
trait VerifiedKernelCompilationExtension {
    /// Kernel extension used by the operations in this verified kernel.
    type Extension: PortableKernelExtension;

    /// Compiles this kernel, then checks that the compiler's configuration key still matches `expected_configuration`.
    /// A compiler may discover a different tool version during compilation, in which case the output cannot be
    /// cached under the original key.
    fn compile_and_check_configuration<E, C>(
        &self,
        compiler: &C,
        target: &C::Target,
        options: &C::Options,
        schedule: &KernelSchedule,
        expected_configuration: &[u8],
    ) -> Result<C::Output, KernelCallError>
    where
        E: 'static + std::error::Error + Send + Sync,
        C: KernelCompiler<Self::Extension, Error = E>;

    /// Adapts `output` before attaching the source locations of the call. Only a staged call that will never be reused
    /// can omit its semantic key.
    fn build_custom_call<Output, A: KernelCustomCallAdapter<Output, Self::Extension>>(
        &self,
        semantic: Option<&str>,
        configuration: &[u8],
        output: &Output,
        adapter: &A,
        adapter_configuration: &[u8],
    ) -> Result<CustomCallOperation, KernelCallError>;
}

impl<Extension: PortableKernelExtension> VerifiedKernelCompilationExtension for VerifiedKernel<'_, Extension> {
    type Extension = Extension;

    fn compile_and_check_configuration<E, C>(
        &self,
        compiler: &C,
        target: &C::Target,
        options: &C::Options,
        schedule: &KernelSchedule,
        expected_configuration: &[u8],
    ) -> Result<C::Output, KernelCallError>
    where
        E: 'static + std::error::Error + Send + Sync,
        C: KernelCompiler<Self::Extension, Error = E>,
    {
        let output = self
            .compile(compiler, target, options, schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        let current_configuration = compiler
            .configuration_key(target, options, schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        if current_configuration != expected_configuration {
            return Err(KernelCallError::Invalid {
                message: "kernel compiler configuration changed during compilation".to_owned(),
            });
        }
        Ok(output)
    }

    fn build_custom_call<Output, A: KernelCustomCallAdapter<Output, Self::Extension>>(
        &self,
        semantic: Option<&str>,
        configuration: &[u8],
        output: &Output,
        adapter: &A,
        adapter_configuration: &[u8],
    ) -> Result<CustomCallOperation, KernelCallError> {
        let required_effect = validate_kernel_effects(self.effects())?;
        let mut custom_call = adapter.custom_call(self, output)?;

        // An assertion is observable even when every array output is unused. A trusted adapter must implement
        // that exact effect with its native handler and preserve the canonical assertion token chain.
        match (required_effect, custom_call.effect_class()) {
            (None, None) => {}
            (Some(required), Some(actual)) if required == actual => {}
            (Some(required), None) => return Err(KernelCallError::UnsupportedEffect { effect: required }),
            (_, Some(actual)) => return Err(KernelCallError::UnsupportedEffect { effect: actual }),
        }

        let logical = self.definition().operation();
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

        // Placement and execution checks recognize every kernel by its schema, even when it cannot be reused.
        custom_call = custom_call.with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        if let Some(semantic) = semantic {
            custom_call = custom_call.with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, hex::encode(Sha256::digest(semantic)));
        }
        let digest = configuration_digest(self.definition(), configuration, adapter_configuration);
        custom_call = custom_call.with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, digest);

        let input_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        custom_call.infer_output_types(&input_types, &[])?;

        Ok(custom_call)
    }
}

/// Attaches the current source locations after compilation or a cache hit. Locations do not identify the artifact.
fn with_kernel_provenance<Extension: PortableKernelExtension>(
    definition: &KernelDefinition<Extension>,
    mut call: CustomCallOperation,
) -> Result<CustomCallOperation, KernelCallError> {
    let provenance = definition
        .body()
        .regions()
        .iter()
        .flat_map(|region| region.instructions())
        .filter(|instruction| !instruction.provenance().is_unknown())
        .map(|instruction| instruction.provenance().to_string())
        .filter(|origin| !origin.is_empty())
        .collect::<BTreeSet<_>>();

    if !provenance.is_empty() {
        call = call.with_attribute(KERNEL_PROVENANCE_ATTRIBUTE, serde_json::to_string(&provenance)?);
    }

    Ok(call)
}

/// Adapts `custom_call` to the placement of `input_types`. The caller supplies the `expected_output_types` inferred by
/// [`KernelCallOperation::output_types_for`] for the inputs. A read-write parameter shares its input's storage, so its
/// aliased output must have exactly the input's type. Other outputs keep their original declarations and inherit the
/// inputs' manual variation during custom call inference.
///
/// # Errors
///
/// Returns a [`TypeError`] if the custom call rejects the inputs or infers different output types than the kernel call.
fn placed_custom_call(
    custom_call: &CustomCallOperation,
    input_types: &[Type],
    expected_output_types: &[Type],
) -> Result<CustomCallOperation, TypeError> {
    let mut output_types = custom_call.output_types().to_vec();
    for alias in custom_call.input_output_aliases() {
        if let (Some(output), Some(Type::Array(r#type))) =
            (output_types.get_mut(alias.output_index()), expected_output_types.get(alias.output_index()))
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

    let array_input_types = input_types
        .iter()
        .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
        .collect::<Result<Vec<_>, _>>()?;
    let inferred = placed.infer_output_types(&array_input_types, &[])?;
    if inferred.into_iter().map(Type::Array).ne(expected_output_types.iter().cloned()) {
        return Err(TypeError::invalid(
            "selected kernel custom call does not have the output types of the kernel call that it replaces",
        ));
    }

    Ok(placed)
}

/// Returns the effect that the XLA custom call must preserve. Verification confines reference accesses to the kernel,
/// so only an ordered assertion needs a token. This includes checks in the mapping programs.
fn validate_kernel_effects(effects: EffectsSummary) -> Result<Option<EffectClass>, KernelCallError> {
    match KernelEffects::from(effects) {
        KernelEffects::Local => Ok(None),
        KernelEffects::OrderedAssertion => Ok(Some(EffectClass::OrderedAssertion)),
        KernelEffects::DeferredWork => {
            Err(KernelCallError::Invalid { message: "kernel has unresolved transformation obligations".into() })
        }
        KernelEffects::Unsupported(effect) => Err(KernelCallError::UnsupportedEffect { effect }),
    }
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

/// Validates that the inputs to a standalone kernel are local to each device before compilation or tuning.
/// Standalone kernels have no enclosing `shard_map` to bind manual axes or perform collectives.
fn validate_kernel_input_placements(inputs: &[ArrayType], options: &CompilationOptions) -> Result<(), KernelCallError> {
    let bound_axes = BTreeMap::new();
    for (index, input) in inputs.iter().enumerate() {
        if let Some(sharding) = input.sharding() {
            validate_kernel_input_sharding(index, sharding, &bound_axes)?;
        }
    }

    // Input types omit splits along auto mesh axes, so also check the original placement requests. As in lowering,
    // explicit shardings take precedence over the placements recorded during specialization.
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

/// Identifies reusable output from a single compiler binding. The semantic key alone selects the binding.
#[derive(PartialEq, Eq, Hash)]
struct KernelCallKey {
    /// Exact portable kernel semantics.
    semantic: String,

    /// Explicit pipeline settings in instruction order.
    loops: String,
}

/// Encodes explicit loop hints as a suffix to a complete key. Unhinted kernels retain their original identities.
fn loop_configuration<Extension: PortableKernelExtension>(definition: &KernelDefinition<Extension>) -> String {
    let mut key = String::new();
    for (index, stages) in definition.loop_pipeline_stages() {
        write!(key, "\n{index}={stages}").unwrap();
    }
    key
}

/// Hashes the length-delimited producer and adapter keys followed by any explicit loop hints.
fn configuration_digest<Extension: PortableKernelExtension>(
    definition: &KernelDefinition<Extension>,
    producer: &[u8],
    adapter: &[u8],
) -> String {
    let mut hash = Sha256::new();
    for component in [producer, adapter] {
        hash.update((component.len() as u64).to_le_bytes());
        hash.update(component);
    }
    hash.update(loop_configuration(definition));
    hex::encode(hash.finalize())
}

/// Returns the diagnostic for kernel input `index` that is placed on or varies along the mesh axis `axis`, which no
/// enclosing manual region binds. One device cannot run a kernel on such an input, because it holds only a part of it.
fn unbound_kernel_axis_message(index: usize, axis: &str) -> String {
    format!(
        "kernel input {index} is placed on or varies along mesh axis `{axis}`, which no enclosing `shard_map` binds, \
         so one device holds only a part of it; replicate the input along `{axis}` before the call, or apply the \
         kernel inside a `shard_map` over `{axis}`",
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as StandardError;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, CustomCallBatching, CustomCallUnrolling, DataType,
        DimensionBounds, DimensionSubOperation, DimensionType, DimensionValue, EffectClasses, Effects, InstructionId,
        Layout, MeshAxis, Operation as CoreOperation, Placeholder, ProgramBuilder as CoreProgramBuilder,
        ProvenanceScope, ReferenceRead, ReferenceWrite, ShardingError, StridedLayout, TiledLayout, Tracer,
        TracingContext,
    };
    use ryft_kernels::{
        BlockMapping, BoundaryPolicy, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, Grid, GridAxis,
        KERNEL_CALL_OPERATION_NAME, KernelCompilationError, KernelCompilerConfiguration, KernelInstructionLocation,
        KernelOperation as PortableKernelOperation, KernelParameter, KernelParameterAccess, MappingExpression,
        ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_pjrt::extensions::ffi::{
        FfiAttribute, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput, FfiScalar,
        FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };

    use crate::tests::{cpu_client, device_mesh_2x2, execution_client, hash_of};
    use crate::{
        Constant, CustomCallOperationExtension, Error, LoweringOptions, ORDERED_IO_RUNTIME_IDENTIFIER, Operation,
        ProgramLoweringExtension, RuntimeRequirement,
    };

    use super::*;

    /// Typed fixture compiler of any extension family that admits only a caller-selected target and retains exact
    /// option identity.
    pub(super) struct FixtureCompiler;

    impl FixtureCompiler {
        /// Reject the third instruction by position so repeated operation names cannot hide a provenance mismatch.
        pub(super) const REJECT_INSTRUCTION: u32 = u32::MAX - 1;
    }

    impl KernelCompilerConfiguration for FixtureCompiler {
        type Target = FixtureTarget;
        type Options = u32;
        type Error = io::Error;

        fn configuration_key(
            &self,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<io::Error>> {
            let _ = schedule;
            let mut key = vec![u8::from(!matches!(target, FixtureTarget::Unavailable))];
            key.extend_from_slice(&options.to_le_bytes());
            Ok(key)
        }
    }

    impl<Extension: PortableKernelExtension> KernelCompiler<Extension> for FixtureCompiler {
        type Output = ();

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            let _ = schedule;
            match target {
                FixtureTarget::Available => {}
                FixtureTarget::Unavailable => {
                    return Err(KernelCompilationError::Unavailable {
                        message: "fixture target unavailable".to_owned(),
                    });
                }
                FixtureTarget::Counting { admissions, .. } => {
                    admissions.fetch_add(1, Ordering::Relaxed);
                }
            }

            if *options == Self::REJECT_INSTRUCTION {
                let body = kernel.definition().body();
                let id = InstructionId::new(body.entry_region_ref().id(), 2);
                let instruction = body.instruction(id).unwrap();
                return Err(KernelCompilationError::Unsupported {
                    owner: "fixture".to_owned(),
                    operation: instruction.operation().name(),
                    requested: "exact arithmetic".to_owned(),
                    capability: "native arithmetic".to_owned(),
                    location: Some(Box::new(KernelInstructionLocation::new(id, instruction.provenance().clone()))),
                    source: Some(Box::new(io::Error::other("fixture instruction rejected"))),
                });
            }
            Ok(())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &FixtureTarget,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            self.admit(kernel, target, options, schedule)?;
            if let FixtureTarget::Counting { compilations, .. } = target {
                compilations.fetch_add(1, Ordering::Relaxed);
            }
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
        Counting { admissions: Arc<AtomicUsize>, compilations: Arc<AtomicUsize> },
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

    /// Produces an inert image and counts how often the adapter builds or validates a call.
    #[derive(Default)]
    pub(super) struct ImageAdapter {
        /// The warm path validates the existing image without consuming a new output.
        builds: AtomicUsize,

        /// Both storing and loading an image require validation.
        validations: AtomicUsize,
    }

    impl ImageAdapter {
        /// Returns how many compiler outputs were used to construct a new call.
        pub(super) fn builds(&self) -> usize {
            self.builds.load(Ordering::Relaxed)
        }

        /// Returns how often the disk cache asked the adapter to validate an image.
        pub(super) fn validations(&self) -> usize {
            self.validations.load(Ordering::Relaxed)
        }
    }

    impl KernelCustomCallAdapter<()> for ImageAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(ORDERED_IO_RUNTIME_IDENTIFIER.as_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            self.builds.fetch_add(1, Ordering::Relaxed);
            Ok(FixtureAdapter::new(ORDERED_IO_RUNTIME_IDENTIFIER)
                .custom_call(kernel, output)?
                .with_input_layouts([None])
                .with_runtime_requirements([RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER)])
                .unwrap()
                .with_attribute("image", vec![0u8, 1, 2, 255]))
        }

        fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_>, call: &CustomCallOperation) -> bool {
            let _ = kernel;
            self.validations.fetch_add(1, Ordering::Relaxed);
            call.target_name() == ORDERED_IO_RUNTIME_IDENTIFIER && call.has_kernel_attribute()
        }
    }

    /// A native CPU handler implements the kernel, so the compiler only supplies a configuration key.
    struct CpuCompiler;

    impl KernelCompilerConfiguration for CpuCompiler {
        type Target = CpuTarget;
        type Options = Vec<u8>;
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
    }

    impl KernelCompiler for CpuCompiler {
        type Output = ();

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

    /// Binds a registered CPU FFI handler for staging, standalone compilation, or distributed execution.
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

    /// Kernels that the custom calls of [`InterpretingAdapter`] refer to by index, with their execution counters.
    static INTERPRETED_KERNELS: Mutex<Vec<(KernelDefinition, Arc<AtomicUsize>)>> = Mutex::new(Vec::new());

    /// Emits custom calls whose CPU handler runs the original kernel in the host interpreter.
    struct InterpretingAdapter {
        /// Number of times that a kernel compiled with this adapter ran. Its address identifies the adapter.
        executions: Arc<AtomicUsize>,
    }

    impl InterpretingAdapter {
        /// Custom call handler shared by all interpreted kernels.
        const TARGET: &str = "ryft.test.interpret_kernel";

        /// Runs the kernel that the `kernel` attribute of the call selects.
        unsafe extern "C" fn interpret(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns the frame and its buffers for this callback. The custom call declares the types of the
            // kernel, whose arrays all have 32-bit elements in these tests, so each buffer holds four bytes per
            // element.
            unsafe {
                FfiHandler::dispatch(call_frame, FfiTypeId::default(), |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    let index = frame.attributes().find_map(|attribute| match attribute {
                        Ok(("kernel", FfiAttribute::Scalar { scalar: FfiScalar::U64(index) })) => Some(index as usize),
                        _ => None,
                    });
                    let index = index.ok_or_else(|| FfiError::invalid_argument("expected a kernel index"))?;
                    let (definition, executions) = INTERPRETED_KERNELS.lock().unwrap()[index].clone();

                    let inputs = definition
                        .operation()
                        .parameter_input_types()
                        .enumerate()
                        .map(|(index, r#type)| {
                            let FfiInput::Buffer { buffer } = frame.input(index)?;
                            let length = size_of::<f32>() * buffer.element_count()?;
                            let bytes = std::slice::from_raw_parts(buffer.data().cast::<u8>(), length);
                            Ok(Array::from_logical_bytes(r#type.clone(), bytes).unwrap())
                        })
                        .collect::<Result<Vec<_>, FfiError>>()?;
                    let outputs = definition
                        .interpret(inputs, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS)
                        .map_err(|error| FfiError::internal(error.to_string()))?;
                    for (index, output) in outputs.iter().enumerate() {
                        let FfiOutput::Buffer { buffer } = frame.output(index)?;
                        let bytes = output.logical_bytes();
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.data().cast::<u8>(), bytes.len());
                    }

                    executions.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
            }
        }
    }

    impl KernelCustomCallAdapter<()> for InterpretingAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok((Arc::as_ptr(&self.executions) as usize).to_le_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let mut kernels = INTERPRETED_KERNELS.lock().unwrap();
            kernels.push((kernel.definition().clone(), self.executions.clone()));
            Ok(FixtureAdapter::new(Self::TARGET)
                .custom_call(kernel, output)?
                .with_attribute("kernel", kernels.len() as u64 - 1))
        }
    }

    /// Binds a CPU compiler that runs portable kernels in the host interpreter and adds each run to `executions`. A
    /// test can then execute the kernels that a transform derives without a native handler for each of them.
    pub(super) fn interpreting_binding(executions: &Arc<AtomicUsize>) -> KernelCompilerBinding {
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        let client = cpu_client(1);
        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    InterpretingAdapter::TARGET,
                    client.platform_name().unwrap(),
                    FfiHandler::from(InterpretingAdapter::interpret as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });

        KernelCompilerBinding::new(
            CpuCompiler,
            CpuTarget,
            Vec::new(),
            KernelSchedule::default(),
            InterpretingAdapter { executions: executions.clone() },
            DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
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

    /// Varies only the pipeline hint on a bounded loop, keeping its arithmetic and signature fixed.
    pub(super) fn loop_definition<const STAGES: usize>() -> KernelDefinition {
        /// Increments a scalar four times.
        #[kernel(crate = "ryft_kernels")]
        fn count<const STAGES: usize>(#[inout(data_type = I32, rank = 0)] input: &mut Array) {
            let mut value = input.load();
            #[bound(4)]
            #[pipeline(stages = STAGES)]
            while true {
                value += 1i32;
            }
            input.store(value);
        }

        count::definition::<STAGES>(&ArrayType::scalar(DataType::I32)).unwrap()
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

    impl KernelCompilerConfiguration for DeferredCompiler {
        type Target = bool;
        type Options = u32;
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
    }

    impl KernelCompiler for DeferredCompiler {
        type Output = DeferredCopy;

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
    fn copy_custom_call() -> KernelCustomCall {
        let definition = definition();
        let verified = definition.verify().unwrap();
        KernelCustomCall::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
            .unwrap()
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
    fn test_kernel_custom_call_from_compiler() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let schedule = KernelSchedule::default();
        let compiler = DeferredCompiler::default();
        let first =
            KernelCustomCall::from_compiler(&verified, &compiler, &true, &1, &schedule, &DeferredAdapter).unwrap();
        let second =
            KernelCustomCall::from_compiler(&verified, &compiler, &true, &2, &schedule, &DeferredAdapter).unwrap();
        assert_eq!(first.definition().semantic_key().unwrap(), second.definition().semantic_key().unwrap());
        assert_ne!(first.operation(), second.operation());

        let configuration = compiler.configuration_key(&true, &1, &schedule).unwrap();
        let output = DeferredCopy { schema: 1 };
        let adapted = KernelCustomCall::from_output(&verified, &configuration, &output, &DeferredAdapter).unwrap();
        assert_eq!(first.operation(), adapted.operation());
        assert_eq!(
            first.definition().body().effects().classes().into_iter().collect::<Vec<_>>(),
            vec![EffectClass::OrderedState],
        );
        assert!(first.operation().effects().classes().is_empty());
        assert!(matches!(
            KernelCustomCall::from_compiler(&verified, &compiler, &false, &1, &schedule, &DeferredAdapter),
            Err(KernelCallError::Compiler(error))
                if error.to_string() == "kernel compiler is unavailable: fixture target unavailable",
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_compiler_configuration_change() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let compiler = DeferredCompiler { version: Cell::new(1), upgrade: Some(2) };
        let schedule = KernelSchedule::default();
        assert!(matches!(
            KernelCustomCall::from_compiler(&verified, &compiler, &true, &1, &schedule, &DeferredAdapter),
            Err(KernelCallError::Invalid { message })
                if message == "kernel compiler configuration changed during compilation",
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_output() {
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
        let first = KernelCustomCall::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let repeated = KernelCustomCall::from_output(&verified, b"a", &output, &Adapter(b"bc")).unwrap();
        let changed = KernelCustomCall::from_output(&verified, b"a", &output, &Adapter(b"bd")).unwrap();
        let repartitioned = KernelCustomCall::from_output(&verified, b"ab", &output, &Adapter(b"c")).unwrap();
        assert_eq!(first.operation(), repeated.operation());
        assert_ne!(first.operation(), changed.operation());
        assert_ne!(first.operation(), repartitioned.operation());

        // `Arc<A>` forwards `KernelCustomCallAdapter` without a wrapper type.
        let shared = KernelCustomCall::from_output(&verified, b"a", &output, &Arc::new(Adapter(b"bc"))).unwrap();
        assert_eq!(shared.operation(), first.operation());
    }

    #[test]
    fn test_kernel_custom_call_from_output_configuration_change() {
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
            KernelCustomCall::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &adapter),
            Err(KernelCallError::Invalid { message })
                if message == "kernel custom call adapter configuration changed during compilation",
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_output_provenance() {
        let operation = definition().operation().clone();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].context().invoke_with_provenance_scope(ProvenanceScope::new("copy_output"), || {
                references[0].write(&references[0].read()?)
            })
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let custom_call =
            KernelCustomCall::from_output(&verified, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        assert_eq!(
            custom_call.operation().to_string(),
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
        let custom_call =
            KernelCustomCall::from_output(&unknown, b"configuration", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        assert_eq!(
            custom_call.operation().to_string(),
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
    fn test_kernel_custom_call_from_output_rejects_deferred_schema() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"configuration", &DeferredCopy { schema: 2 }, &DeferredAdapter),
            Err(KernelCallError::Invalid { message }) if message == "unsupported deferred copy schema `2`",
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_output_accepts_reordered_aliases() {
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
        let custom_call =
            KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(reversed.clone())).unwrap();
        assert_eq!(custom_call.operation().input_output_aliases(), reversed.input_output_aliases());
    }

    #[test]
    fn test_kernel_custom_call_from_output_rejects_changed_aliases() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let call = CustomCallOperation::new("test.changed", vec![ArrayType::scalar(DataType::I32)]);
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(call)),
            Err(KernelCallError::Invalid { message })
                if message == "compiler aliases differ from the logical kernel aliases",
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_output_rejects_added_effects() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let call = DeferredAdapter.custom_call(&verified, &DeferredCopy { schema: 1 }).unwrap();
        let adapter = FixedAdapter(call.with_effect_class(EffectClass::OrderedIo));
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"config", &(), &adapter),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
        ));
    }

    #[test]
    fn test_kernel_custom_call_from_output_rejects_external_body_effects() {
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
                KernelCustomCall::from_output(&verified, b"config", &DeferredCopy { schema: 1 }, &DeferredAdapter),
                Err(KernelCallError::UnsupportedEffect { effect: actual }) if actual == effect,
            ));
        }
    }

    #[test]
    fn test_kernel_custom_call_from_output_mapping_assertions() {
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
            KernelCustomCall::from_output(&verified, b"configuration", &output, &DeferredAdapter),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
        assert!(matches!(
            KernelCustomCall::from_output(
                &verified,
                b"configuration",
                &(),
                &FixedAdapter(call.clone().with_effect_class(EffectClass::OrderedIo)),
            ),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
        ));
        let custom_call = KernelCustomCall::from_output(
            &verified,
            b"configuration",
            &(),
            &FixedAdapter(call.with_effect_class(EffectClass::OrderedAssertion)),
        )
        .unwrap();
        assert_eq!(custom_call.operation().effects().classes(), assertion);

        // The emitted custom call is ordered through the assertion token chain.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector.clone().into());
        builder.add_instruction(custom_call.operation().clone(), vec![], vec![input], None).unwrap();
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
        let configuration = configuration_digest(&definition, b"configuration", b"ryft.test.fixed.schema1");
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
    fn test_kernel_custom_call_from_output_qualification_assertion() {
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
            let custom_call = KernelCustomCall::from_output(&verified, b"configuration", &(), &adapter).unwrap();
            assert!(custom_call.operation().effects().classes().is_empty());
        }

        // The assertion of a mapping that may fail at a launch is not discharged by verification.
        let definition = mapping_assertion_definition();
        let verified = definition.verify().unwrap();
        assert_eq!(verified.effects(), definition.effects());
        assert!(verified.effects().classes().contains(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_kernel_custom_call_from_output_rejects_invalid_custom_calls() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let changed_output = CustomCallOperation::new("test.fixed", vec![ArrayType::scalar(DataType::F32)])
            .with_input_output_alias(0, 0)
            .unwrap();
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(changed_output)),
            Err(KernelCallError::Invalid { message })
                if message == "compiler output types differ from the logical kernel outputs",
        ));
        for target in ["", "test\0fixed"] {
            let invalid_target =
                CustomCallOperation::new(target, vec![scalar.clone()]).with_input_output_alias(0, 0).unwrap();
            assert!(matches!(
                KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(invalid_target)),
                Err(KernelCallError::Invalid { message })
                    if message == "custom call target must be non-empty and contain no NUL",
            ));
        }
        let reserved_attribute = CustomCallOperation::new("test.fixed", vec![scalar.clone()])
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(reserved_attribute)),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate or reserved custom call attribute `ryft.kernel.schema`",
        ));
        let duplicate_attribute = CustomCallOperation::new("test.fixed", vec![scalar])
            .with_input_output_alias(0, 0)
            .unwrap()
            .with_attribute("custom.key", 1i64)
            .with_attribute("custom.key", 2i64);
        assert!(matches!(
            KernelCustomCall::from_output(&verified, b"config", &(), &FixedAdapter(duplicate_attribute)),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate or reserved custom call attribute `custom.key`",
        ));
    }

    #[test]
    fn test_kernel_custom_call_definition() {
        let custom_call = copy_custom_call();
        assert_eq!(custom_call.definition().to_source(), Ok(definition().to_source().unwrap()));
    }

    #[test]
    fn test_kernel_custom_call_operation() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let custom_call = KernelCustomCall::from_output(
            &verified,
            b"fixture configuration",
            &DeferredCopy { schema: 1 },
            &DeferredAdapter,
        )
        .unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar.clone().into());
        let output = builder.add_instruction(custom_call.operation().clone(), vec![], vec![input], None).unwrap()[0];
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
    fn test_kernel_custom_call_bind() {
        let custom_call = copy_custom_call();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| custom_call.bind(inputs[0].context(), &inputs),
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
    fn test_kernel_custom_call_bind_invalid_signature() {
        let custom_call = copy_custom_call();
        let scalar = ArrayType::scalar(DataType::I32);
        for input in [
            ArrayType::scalar(DataType::F32),
            ArrayType::new_static(DataType::I32, [1]),
            scalar.clone().with_memory(Memory::Host { pinned: true }),
            scalar.with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![]))),
        ] {
            let error = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    custom_call.bind(inputs[0].context(), &inputs)
                },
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
    fn test_kernel_custom_call_bind_placed_inputs() {
        let custom_call = copy_custom_call();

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
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    custom_call.bind(inputs[0].context(), &inputs)
                },
                vec![placed.clone()],
            )
            .unwrap();
            assert_eq!(output_types, vec![placed.clone()]);
            assert_eq!(program.to_string(), expected_program.trim_end());
            let Operation::CustomCall(operation) = program.instructions()[0].operation() else {
                panic!("expected a custom call");
            };
            let Type::Array(placed) = placed else { unreachable!() };
            assert_eq!(operation.output_types(), std::slice::from_ref(&placed));
            assert_eq!(operation.infer_output_types(std::slice::from_ref(&placed), &[]), Ok(vec![placed]));
        }
    }

    #[test]
    fn test_kernel_custom_call_into_operation() {
        let custom_call = copy_custom_call();
        assert_eq!(&custom_call.clone().into_operation(), custom_call.operation());
    }

    #[test]
    fn test_kernel_custom_call_into_parts() {
        let custom_call = copy_custom_call();
        let (definition, operation) = custom_call.clone().into_parts();
        assert_eq!(definition.to_source(), Ok(custom_call.definition().to_source().unwrap()));
        assert_eq!(&operation, custom_call.operation());
    }

    #[test]
    fn test_custom_call_operation_has_kernel_marker() {
        let raw = CustomCallOperation::new("ryft.test.raw", vec![]);
        assert!(!raw.has_kernel_attribute());
        assert!(!raw.clone().with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, "digest").has_kernel_attribute());
        assert!(raw.with_attribute(KERNEL_SCHEMA_ATTRIBUTE, "malformed").has_kernel_attribute());
        assert!(copy_custom_call().operation().has_kernel_attribute());
    }

    #[test]
    fn test_custom_call_operation_validate_kernel_identity() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let adapter_key = DeferredAdapter.configuration_key().unwrap();

        // Raw calls without annotations pass when no configuration is expected and fail when one is required.
        let raw = CustomCallOperation::new("ryft.test.raw", vec![]);
        assert_eq!(raw.validate_kernel_identity(&verified, None), Ok(()));
        assert!(matches!(
            raw.validate_kernel_identity(&verified, Some((b"producer", &adapter_key))),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        // Compiled calls pass both without and with the matching producer and adapter configuration bytes.
        let custom_call =
            KernelCustomCall::from_output(&verified, b"producer", &DeferredCopy { schema: 1 }, &DeferredAdapter)
                .unwrap();
        let call = custom_call.operation();
        assert_eq!(call.validate_kernel_identity(&verified, None), Ok(()));
        assert_eq!(call.validate_kernel_identity(&verified, Some((b"producer", &adapter_key))), Ok(()));

        // Duplicate, incomplete, mistyped, unsupported schema, malformed hex, and mismatched annotations are rejected.
        let duplicate = call.clone().with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            duplicate.validate_kernel_identity(&verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "duplicate kernel annotation `ryft.kernel.schema`",
        ));

        let incomplete = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION));
        assert!(matches!(
            incomplete.validate_kernel_identity(&verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = configuration_digest(&definition, b"producer", &adapter_key);
        let mistyped = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, "1")
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, semantic.clone())
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
        assert!(matches!(
            mistyped.validate_kernel_identity(&verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "incomplete or mistyped kernel identity annotations",
        ));

        let bad_schema = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION) + 1)
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, semantic.clone())
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
        assert!(matches!(
            bad_schema.validate_kernel_identity(&verified, None),
            Err(KernelCallError::Invalid { message })
                if message == format!("unsupported kernel identity schema `{}`", i64::from(KERNEL_KEY_VERSION) + 1),
        ));

        for malformed in ["abcd".to_owned(), "A".repeat(64), "g".repeat(64)] {
            let bad_hex = CustomCallOperation::new("ryft.test.raw", vec![])
                .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
                .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, malformed)
                .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration.clone());
            assert!(matches!(
                bad_hex.validate_kernel_identity(&verified, None),
                Err(KernelCallError::Invalid { message })
                    if message == "invalid SHA-256 kernel identity annotation",
            ));
        }

        let semantic_mismatch = CustomCallOperation::new("ryft.test.raw", vec![])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, i64::from(KERNEL_KEY_VERSION))
            .with_attribute(KERNEL_SEMANTIC_ATTRIBUTE, "0".repeat(64))
            .with_attribute(KERNEL_CONFIGURATION_ATTRIBUTE, configuration);
        assert!(matches!(
            semantic_mismatch.validate_kernel_identity(&verified, None),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));

        assert!(matches!(
            call.validate_kernel_identity(&verified, Some((b"other", &adapter_key))),
            Err(KernelCallError::Invalid { message })
                if message == "kernel configuration digest differs from the expected binding",
        ));
    }

    #[test]
    fn test_kernel_call_operation_validate_dense_row_major_buffers() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let scalar = ArrayType::scalar(DataType::F32);
        let explicit = matrix.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                KernelParameter::whole_array(explicit, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        assert_eq!(operation.validate_dense_row_major_buffers("fixture kernel"), Ok(()));

        for access in
            [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly, KernelParameterAccess::ReadWrite]
        {
            for layout in [
                Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])),
                Layout::Strided(StridedLayout::new(vec![12, 4])),
                Layout::Strided(StridedLayout::new(vec![16, 4])),
            ] {
                let parameter = KernelParameter::whole_array(matrix.clone().with_layout(layout), access).unwrap();
                let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
                assert_eq!(
                    operation.validate_dense_row_major_buffers("fixture kernel"),
                    Err(KernelCallError::Invalid {
                        message: "fixture kernel requires untiled dense row-major array layouts".into(),
                    }),
                );
            }

            let host = scalar.clone().with_memory(Memory::Host { pinned: false });
            let parameter = KernelParameter::whole_array(host, access).unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            assert_eq!(
                operation.validate_dense_row_major_buffers("fixture kernel"),
                Err(KernelCallError::Invalid { message: "fixture kernel requires static device array buffers".into() }),
            );
        }
    }

    #[test]
    fn test_client_validate_kernel_participants() {
        let client = execution_client();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", devices.len(), MeshAxisType::Auto).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();
        assert_eq!(client.validate_kernel_participants(&mesh), Ok(()));
    }

    #[test]
    fn test_client_validate_kernel_participants_multiple_local_devices() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(devices.len(), 2);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();
        assert_eq!(client.validate_kernel_participants(&mesh), Ok(()));
    }

    #[test]
    fn test_client_validate_kernel_participants_several_processes() {
        let client = execution_client();
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let process = client.process_index().unwrap();
        let remote = Device::new(2048, process + 1);
        let mesh = |devices: [Device; 2]| {
            let axis = MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap();
            DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices.to_vec()).unwrap()
        };
        assert_eq!(client.validate_kernel_participants(&mesh([local, remote])), Ok(()));
        assert_eq!(client.validate_kernel_participants(&mesh([remote, local])), Ok(()));

        // The process must participate in the mesh.
        let expected = "kernel execution requires a mesh with a device of the submitting process";
        assert!(matches!(
            client.validate_kernel_participants(&mesh([remote, Device::new(2049, process + 1)])),
            Err(KernelCallError::Invalid { message }) if message == expected,
        ));

        // Its client must address all of its devices, even if other devices belong to other processes.
        let expected = "kernel execution requires the submitting client to address every mesh device of its process";
        assert!(matches!(
            client.validate_kernel_participants(&mesh([remote, Device::new(usize::MAX, process)])),
            Err(KernelCallError::Invalid { message }) if message == expected,
        ));
    }

    #[test]
    fn test_client_validate_kernel_participants_non_addressable_device() {
        let client = execution_client();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::new(usize::MAX, client.process_index().unwrap())],
        )
        .unwrap();
        let expected = "kernel execution requires the submitting client to address every mesh device of its process";
        assert!(matches!(
            client.validate_kernel_participants(&mesh),
            Err(KernelCallError::Invalid { message }) if message == expected,
        ));
    }

    #[test]
    fn test_placed_custom_call() {
        let scalar = ArrayType::scalar(DataType::I32);
        let custom_call = CustomCallOperation::new("ryft.test.copy", vec![scalar.clone()]);
        let scalar_types = [Type::Array(scalar)];

        // Non-aliased write-only output preserves its declaration and matches the kernel call's inferred output.
        assert_eq!(placed_custom_call(&custom_call, &scalar_types, &scalar_types), Ok(custom_call));

        // Adapting an aliased output for placed inputs preserves input layouts, batching, attributes, aliases, and
        // effect class on the reconstructed custom call.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let row_major = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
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
        let vector_types = [Type::Array(placed_vector.clone())];
        let reconstructed = placed_custom_call(&aliased_call, &vector_types, &vector_types).unwrap();
        assert_eq!(reconstructed.output_types(), std::slice::from_ref(&placed_vector));
        assert_eq!(reconstructed.input_layouts(), &[Some(row_major)]);
        assert_eq!(reconstructed.batching(), CustomCallBatching::Sequential { unroll: CustomCallUnrolling::default() });
        assert_eq!(reconstructed.attributes(), aliased_call.attributes());
        assert_eq!(reconstructed.input_output_aliases(), aliased_call.input_output_aliases());
        assert_eq!(reconstructed.effect_class(), Some(EffectClass::OrderedAssertion));

        // Mismatched custom call output type is rejected explicitly.
        let wrong_output = CustomCallOperation::new("ryft.test.copy", vec![ArrayType::scalar(DataType::F32)]);
        assert_eq!(
            placed_custom_call(&wrong_output, &scalar_types, &scalar_types),
            Err(TypeError::invalid(
                "selected kernel custom call does not have the output types of the kernel call that it replaces",
            )),
        );
    }

    #[test]
    fn test_validate_kernel_effects() {
        let local = definition().verify().unwrap().effects();
        assert_eq!(validate_kernel_effects(local), Ok(None));
        let assertions = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)).summary();
        assert_eq!(validate_kernel_effects(local.union(assertions)), Ok(Some(EffectClass::OrderedAssertion)));
        let external = Effects::explicit(EffectClasses::single(EffectClass::OrderedState)).summary();
        assert_eq!(
            validate_kernel_effects(assertions.union(external)),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedState }),
        );
        assert_eq!(
            validate_kernel_effects(EffectsSummary::DEFERRED_WORK),
            Err(KernelCallError::Invalid { message: "kernel has unresolved transformation obligations".into() }),
        );
    }

    #[test]
    fn test_validate_kernel_input_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["device"])])
            .unwrap()
            .with_varying_manual_axes(["device"])
            .unwrap();
        let bound = BTreeMap::from([("device".to_owned(), mesh.clone())]);
        assert_eq!(validate_kernel_input_sharding(0, &sharding, &bound), Ok(()));

        // An enclosing region must bind the named axis on a mesh with the same topology.
        let different_size_mesh =
            LogicalMesh::new(vec![MeshAxis::new("device", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        let different_topology_mesh = LogicalMesh::new(vec![
            MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("other", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        for bound_axes in [
            BTreeMap::new(),
            BTreeMap::from([("device".to_owned(), different_size_mesh)]),
            BTreeMap::from([("device".to_owned(), different_topology_mesh)]),
        ] {
            assert_eq!(
                validate_kernel_input_sharding(0, &sharding, &bound_axes),
                Err(KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "device") }),
            );
        }

        for pending_sharding in [
            Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["device"]).unwrap(),
            Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["device"]).unwrap(),
        ] {
            assert!(matches!(
                validate_kernel_input_sharding(0, &pending_sharding, &bound),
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
    }

    #[test]
    fn test_validate_kernel_input_placements() {
        let options = CompilationOptions::new(device_mesh_2x2());
        let mesh = options.mesh().logical_mesh().clone();
        let input = ArrayType::new_static(DataType::F32, [8]);
        let replicated = input.clone().with_sharding(Sharding::replicated(mesh.clone(), 1)).unwrap();
        assert_eq!(validate_kernel_input_placements(&[input.clone(), replicated], &options), Ok(()));

        // An input without sharding still occupies its position in diagnostics.
        let unconstrained = Sharding::new(mesh.clone(), vec![ShardingDimension::Unconstrained]).unwrap();
        let placed = input.clone().with_sharding(unconstrained).unwrap();
        assert!(matches!(
            validate_kernel_input_placements(&[input.clone(), placed], &options),
            Err(KernelCallError::Invalid { message })
                if message == "kernel input 1 has an unconstrained dimension placement, so it is not known to be a \
                               local shard",
        ));

        // An auto-axis split can only reach validation through the original placement request.
        let automatic = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        assert!(matches!(
            input.clone().with_sharding(automatic.clone()),
            Err(ShardingError::AutoAxisInArrayType { .. })
        ));
        assert_eq!(
            validate_kernel_input_placements(&[input], &options.with_input_shardings(vec![automatic])),
            Err(KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "x") }),
        );
    }
}
