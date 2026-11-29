//! Lowered and compiled program artifacts of the XLA [`Session`].
//!
//! Lowering a staged program produces a [`LoweredProgram`], which holds the StableHLO module, the effective PJRT
//! compilation options, and the invocation contract that maps logical values to executable slots. Compiling
//! it produces a [`CompiledProgram`], which retains the loaded PJRT executable together with the same invocation
//! contract and a reusable execution plan. Both artifacts expose the public program input and output types through
//! [`TypedProgram`]. Replacement executables must preserve the complete invocation contract of the program they replace.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use ryft_core::{
    ArrayType, CallOperation, DeviceMesh, ExternalReferenceBinding, Memory, ProgramError, Sharding, TypedProgram,
};
use ryft_pjrt::protos::{CompilationOptions, ExecutableCompilationOptions};
use ryft_pjrt::{ExecutionFence, LoadedExecutable};

use crate::arrays::metadata::ArrayOutputPlan;
use crate::compilation::CompilationError;
use crate::compilation::analysis::{CompilationAnalysis, OptimizedProgram};
use crate::compilation::keys::{COMPILER_IDENTITY, canonical_boundary_types};
use crate::compilation::options::{FeedbackDirectedProfile, PERSISTENT_KEY_EXCLUDED_XLA_FLAGS};
use crate::execution::{ExecutionPlan, validate_input_reduction};
use crate::lowering::programs::MlirProgramBoundaryMapping;
use crate::{Array, Error, RetainedArray, RuntimeRequirement, Session, Target, Type};

// TODO(eaplatanios): Review this module.

/// A hidden input that binds an original IR constant to the array supplied to the executable.
#[derive(Clone, Debug)]
pub(crate) struct SessionConstantBinding {
    /// Constant that defines the declared type, identity, and placement behavior of the capture in the program.
    source: RetainedArray,

    /// Retained array at the placement where the executable receives this input.
    input: RetainedArray,
}

impl SessionConstantBinding {
    /// Binds `source` to the retained array `input` that supplies its executable buffers.
    pub(super) fn new(source: RetainedArray, input: RetainedArray) -> Self {
        Self { source, input }
    }

    /// Returns the original constant as it appears in the IR.
    pub(crate) fn source(&self) -> &RetainedArray {
        &self.source
    }

    /// Returns the array that supplies the executable buffers.
    pub(super) fn input(&self) -> &RetainedArray {
        &self.input
    }
}

/// How an invocation resolves the ownership of its fixed execution mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OutputDeviceAssignment {
    /// The staged function names its devices, which every process shares.
    Fixed,

    /// The applying session and its inputs determine whether the execution mesh is assigned locally.
    FromCaller,
}

/// The StableHLO module and invocation contract shared by native compilation and remote eager dispatch.
#[derive(Clone, Debug)]
pub(crate) struct ProgramLowering {
    /// Textual StableHLO and Shardy module accepted by PJRT.
    stable_hlo: Arc<str>,

    /// SHA-256 digest of the textual module without debug information, which persistent compilation keys use (refer
    /// to [`LoweredProgram::location_free_digest`]).
    location_free_digest: [u8; 32],

    /// Invocation contract prior to native compilation.
    invocation: InvocationMetadata,

    /// Binding for each session constant of the program in hidden input order, following the staged capture table.
    session_constants: Arc<[SessionConstantBinding]>,

    /// Whether the donation of each public input cannot be used, or empty when no public input is donated (refer to
    /// [`LoweredProgram::unusable_donations`]). The other contents of the lowering determine these flags, so they are
    /// not part of the invocation contract.
    unusable_donations: Arc<[bool]>,
}

impl ProgramLowering {
    /// Combines the StableHLO text of a lowered module and the digest of its rendering without debug information
    /// with its invocation contract, with the bindings of its session constants to the arrays that execution passes as
    /// captures, and with the flags of the public inputs whose donations it cannot use.
    pub(crate) fn new(
        stable_hlo: Arc<str>,
        location_free_digest: [u8; 32],
        invocation: InvocationMetadata,
        session_constants: Arc<[SessionConstantBinding]>,
        unusable_donations: Arc<[bool]>,
    ) -> Self {
        Self { stable_hlo, location_free_digest, invocation, session_constants, unusable_donations }
    }

    /// Returns the session constant bindings after the staged capture table, in hidden input order.
    pub(super) fn session_constants(&self) -> &[SessionConstantBinding] {
        &self.session_constants
    }
}

/// Plans a pure, statically shaped eager output on a process that owns no device of its singleton mesh.
pub(crate) struct RemoteEagerProgram {
    /// Expected runtime sharding for each program input, with `None` for unread inputs.
    input_shardings: Vec<Option<Sharding>>,

    /// Number of leading inputs sourced from session constants.
    capture_count: usize,

    /// Output plans in program output order, with no local buffer positions.
    outputs: Vec<ArrayOutputPlan>,

    /// Whether each output's lowering commits it independently of its inputs.
    committed_outputs: Arc<[bool]>,
}

impl RemoteEagerProgram {
    /// Builds a description using the same invocation contract that the owner compiles.
    pub(super) fn new(lowering: &ProgramLowering) -> Result<Self, Error> {
        let program = &lowering.invocation;
        let boundary_mapping = &program.boundary_mapping;
        let output_types = &program.output_types[..program.output_count];
        if boundary_mapping.has_effects() || output_types.iter().any(|r#type| r#type.static_shape().is_none()) {
            return Err(ProgramError::UnsupportedOperation {
                message: "eager operations on a remote singleton require static outputs and no effects".to_string(),
            }
            .into());
        }
        // Erased zero arrays have a sharding and can carry a failed producer. Only unread inputs have no dependency.
        let input_shardings = program.input_shardings();
        let outputs = output_types
            .iter()
            .zip(program.output_shardings.iter())
            .map(|(r#type, sharding)| ArrayOutputPlan::new(r#type.clone(), Some(sharding.clone()), &program.mesh, &[]))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            input_shardings,
            capture_count: program.capture_count,
            outputs,
            committed_outputs: Arc::clone(&program.committed_outputs),
        })
    }

    /// Returns the explicit commitment flags of the lowering.
    fn committed_outputs(&self) -> &[bool] {
        &self.committed_outputs
    }

    /// Reconstructs outputs with no local buffers, preserving producer dependencies of the admitted inputs.
    pub(crate) fn execute(&self, session: &Session, inputs: &[Array]) -> Result<Vec<Array>, Error> {
        debug_assert_eq!(inputs.len(), self.input_shardings.len());
        let mut fences = Vec::new();
        for (index, (input, sharding)) in inputs.iter().zip(&self.input_shardings).enumerate() {
            if let Some(sharding) = sharding {
                validate_input_reduction(input, sharding, index, self.capture_count)?;
                fences.extend(input.execution_fence().cloned());
            }
        }
        let fence = ExecutionFence::join(fences);
        Ok(self
            .outputs
            .iter()
            .map(|plan| Array::from_execution_output(session, plan, Vec::new(), fence.clone()))
            .collect())
    }
}

/// How this process participates in an eager operation.
#[derive(Clone)]
pub(crate) enum EagerDispatchProgram {
    /// This process loads an executable and submits it to its local devices.
    Local(Arc<CompiledProgram>),

    /// This process reconstructs remote outputs of a singleton without submitting device work.
    Remote(Arc<RemoteEagerProgram>),
}

impl EagerDispatchProgram {
    /// Returns the outputs committed by the lowering independently of the actual inputs.
    pub(crate) fn committed_outputs(&self) -> &[bool] {
        match self {
            Self::Local(program) => program.invocation().committed_outputs(),
            Self::Remote(program) => program.committed_outputs(),
        }
    }
}

/// StableHLO lowering and metadata of the call boundary produced before PJRT compilation.
///
/// A [`Session`] lowers a staged program into this artifact with its effective compilation
/// options and the mapping between logical values and executable slots. PJRT compilation produces a
/// [`CompiledProgram`] retaining the same invocation contract.
///
/// This flat artifact exposes the public program input and output types through [`TypedProgram`]. Typed function
/// handles in [`functions`](crate::compilation::functions) also retain the Rust input and output container structures.
/// Hidden final reference states remain in the internal metadata but are excluded from the public output types.
#[derive(Clone, Debug)]
pub struct LoweredProgram {
    /// Lowered module and invocation contract.
    lowering: ProgramLowering,

    /// Identity of the target and of the compiler that this program was lowered for.
    identity: Arc<TargetIdentity>,
}

impl LoweredProgram {
    /// Adds the concrete target identity needed to compile this lowering and reuse its executable.
    pub(crate) fn new(lowering: ProgramLowering, target: &Target) -> Result<Self, Error> {
        let identity = TargetIdentity::new(target, lowering.invocation.mesh())?;
        Ok(Self { lowering, identity: Arc::new(identity) })
    }

    /// Returns this lowering with an opaque feedback-directed profile installed in its exact PJRT compilation
    /// options.
    ///
    /// The StableHLO and runtime signature are unchanged. Because canonical compilation identity includes the
    /// complete PJRT options, the returned lowering receives a distinct in-memory, persistent, and distributed cache
    /// key from the baseline executable.
    pub fn with_feedback_directed_profile(mut self, profile: FeedbackDirectedProfile) -> Self {
        self.lowering
            .invocation
            .compilation_options
            .executable_build_options
            .get_or_insert_with(ExecutableCompilationOptions::default)
            .fdo_profile = profile.bytes().to_vec();
        self.lowering.invocation.compilation_options.profile_version = profile.version();
        self
    }

    /// Returns this program with `stable_hlo` in place of its lowered module, for tests that compile a module which
    /// lowering itself would never produce. The persistent compilation key uses `stable_hlo` as well.
    #[cfg(test)]
    pub(crate) fn with_stable_hlo(mut self, stable_hlo: impl Into<Arc<str>>) -> Self {
        self.lowering.stable_hlo = stable_hlo.into();
        self.lowering.location_free_digest =
            <sha2::Sha256 as sha2::Digest>::digest(self.lowering.stable_hlo.as_bytes()).into();
        self
    }

    /// Returns this program with `compilation_options` in place of its effective compilation options, for tests
    /// that force a compilation mode which lowering would not select.
    #[cfg(test)]
    pub(crate) fn with_compilation_options(mut self, compilation_options: CompilationOptions) -> Self {
        self.lowering.invocation.compilation_options = compilation_options;
        self
    }

    /// Returns the textual StableHLO and Shardy module.
    #[inline]
    pub fn stable_hlo(&self) -> &str {
        &self.lowering.stable_hlo
    }

    /// Returns the SHA-256 digest of the textual module without debug information, which is the digest of
    /// [`Self::stable_hlo`] itself unless the program has provenance. Locations only feed the metadata of the compiled
    /// executable, not its code, so the persistent compilation key uses this digest, and a persistent hit keeps the
    /// locations of the lowering that first wrote it.
    #[inline]
    pub(super) fn location_free_digest(&self) -> &[u8; 32] {
        &self.lowering.location_free_digest
    }

    /// Returns the effective types of the flattened public outputs, including leaves of zero size erased from the
    /// executable ABI but excluding the hidden final state output suffix appended by reference discharge.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.lowering.invocation.output_types()
    }

    /// Returns the runtime contracts that the invoking session must provide before compilation or execution.
    #[inline]
    pub fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        self.lowering.invocation.runtime_requirements()
    }

    /// Returns the device mesh this lowering targets.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        self.lowering.invocation.mesh()
    }

    /// Returns the effective PJRT compilation options that this program is compiled with.
    #[inline]
    pub fn compilation_options(&self) -> &CompilationOptions {
        self.lowering.invocation.compilation_options()
    }

    /// Returns the default donation flag of each public input.
    #[inline]
    pub fn donation_flags(&self) -> &[bool] {
        self.lowering.invocation.donation_flags()
    }

    /// Returns, for each public input, whether it is donated but the executable cannot reuse its buffers, or an empty
    /// slice when no public input is donated. Such a donation is ignored rather than rejected, which is what JAX warns
    /// about for a donated argument without a matching output. A donation cannot be used when its input has no
    /// executable input (e.g., because the function never reads it, refer to
    /// [`Options::with_keep_unused`](crate::Options::with_keep_unused), or because it is a static array of the zero
    /// data type), when the input is an external reference state, and when no output can share its buffers (i.e., when
    /// the input has a dynamic shape or is not in device memory, when no output that no other input is paired with
    /// matches its type and sharding or the types of its shards, or when every such output is open on a mesh of more
    /// than one device).
    #[inline]
    pub fn unusable_donations(&self) -> &[bool] {
        &self.lowering.unusable_donations
    }

    /// Returns the sharding with which the executable receives each public input, in logical order, including the
    /// placement over auto mesh axes that input types never record (e.g., that of an input sharding override). An input
    /// that the executable never reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero
    /// data type) has the sharding of its declared type, or replication when its type records none.
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        let invocation = &self.lowering.invocation;
        invocation.input_shardings().split_off(invocation.capture_count())
    }

    /// Returns the placement of each public output over all mesh axes, including the auto mesh axes that output types
    /// never record, or [`None`] for an output whose placement over auto mesh axes the compiler chooses. The compiled
    /// program reports the placement that the compiler chose for such an output (refer to
    /// [`CompiledProgram::output_shardings`]).
    pub fn output_shardings(&self) -> Vec<Option<Sharding>> {
        let invocation = &self.lowering.invocation;
        invocation.output_shardings()[..invocation.output_count()]
            .iter()
            .zip(self.open_outputs())
            .map(|(sharding, is_open)| (!is_open).then(|| sharding.clone()))
            .collect()
    }

    /// Returns the name of the PJRT platform that this program was lowered for.
    #[inline]
    pub fn platform_name(&self) -> &str {
        self.identity.platform_name()
    }

    /// Returns the version of the PJRT platform that this program was lowered for.
    #[inline]
    pub fn platform_version(&self) -> &str {
        self.identity.platform_version()
    }

    /// Returns the PJRT device kinds of the mesh devices in mesh order.
    #[inline]
    pub fn device_kinds(&self) -> &[String] {
        self.identity.device_kinds()
    }

    /// Returns the bindings of the session constants after the staged capture table, in hidden input order.
    #[inline]
    pub(crate) fn session_constants(&self) -> &[SessionConstantBinding] {
        self.lowering.session_constants()
    }

    /// Returns whether lowering left each program output open over auto mesh axes, so that the compiler chooses its
    /// placement over them, as JAX does for outputs without `out_shardings`.
    #[inline]
    pub(crate) fn open_outputs(&self) -> &[bool] {
        self.lowering.invocation.open_outputs().unwrap()
    }

    /// Returns the invocation contract of this lowering, which its compiled program retains.
    #[inline]
    pub(crate) fn invocation(&self) -> &InvocationMetadata {
        &self.lowering.invocation
    }

    /// Returns the identity of the target and of the compiler that this program was lowered for.
    #[inline]
    pub(crate) fn identity(&self) -> &TargetIdentity {
        &self.identity
    }
}

impl TypedProgram for LoweredProgram {
    type Type = Type;

    // Core reads the public logical signature in the type universe of the domain, which excludes the hidden
    // final state output suffix appended by reference discharge, like the inherent `output_types` function.
    fn input_count(&self) -> usize {
        self.lowering.invocation.input_types.len()
    }

    fn input_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.lowering.invocation.input_types.iter().cloned().map(Into::into).collect())
    }

    fn output_count(&self) -> usize {
        self.lowering.invocation.output_count
    }

    fn output_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.output_types().iter().cloned().map(Into::into).collect())
    }
}

/// Loaded PJRT executable plus the metadata required to invoke it safely.
///
/// Compilation retains the [`LoweredProgram`]'s input and output types, captures, reference bindings, and
/// executable boundary mapping alongside a reusable execution plan. This flat artifact exposes the public program
/// input and output types through [`TypedProgram`], excluding hidden final reference states. Typed function handles in
/// [`functions`](crate::compilation::functions) retain the Rust container structures separately. Reused and
/// replacement executables must preserve the complete invocation contract before execution.
///
/// The invoking [`Session`] validates inputs, resolves placement and runtime resources,
/// materializes bounded dynamic inputs, and reconstructs logical outputs. Ordinary calls carry completion through
/// their outputs. Stateful calls coordinate external references through [`ryft_core::StatefulExecution`], publishing
/// mutations only after submission and tracking completion of the whole invocation.
#[derive(Clone)]
pub struct CompiledProgram {
    /// Loaded PJRT executable, shared by cloned program handles.
    executable: Arc<LoadedExecutable<'static>>,

    /// Invocation contract with output shardings resolved by the executable.
    invocation: InvocationMetadata,

    /// Identity of the target and of the compiler that this program was compiled for.
    identity: Arc<TargetIdentity>,

    /// Wall-clock duration of the PJRT compilation request, if retained by the artifact.
    compilation_duration: Option<Duration>,

    /// Shared lazy analysis result, retaining both successful queries and their original failures.
    analysis: Arc<OnceLock<Result<CompilationAnalysis, Error>>>,

    /// Execution metadata that does not depend on runtime values, computed once when the program is compiled or
    /// loaded.
    plan: Arc<ExecutionPlan>,
}

impl CompiledProgram {
    /// Creates the compiled program of `program` from the `executable` that the backend compiled for it. The
    /// invocation contract is shared with `program`.
    ///
    /// # Parameters
    ///
    ///   - `program`: Lowered program that `executable` was compiled from.
    ///   - `executable`: Loaded PJRT executable.
    ///   - `output_shardings`: Resolved sharding of each output, including the placements that the compiler chose.
    ///   - `plan`: Execution plan derived from `executable` and the invocation contract.
    ///   - `compilation_duration`: Time that the backend compilation took.
    pub(super) fn new(
        program: &LoweredProgram,
        executable: LoadedExecutable<'static>,
        output_shardings: Arc<[Sharding]>,
        plan: ExecutionPlan,
        compilation_duration: Duration,
    ) -> Self {
        Self {
            executable: Arc::new(executable),
            invocation: InvocationMetadata {
                output_shardings,
                open_outputs: None,
                ..program.lowering.invocation.clone()
            },
            identity: Arc::clone(&program.identity),
            compilation_duration: Some(compilation_duration),
            analysis: Arc::new(OnceLock::new()),
            plan: Arc::new(plan),
        }
    }

    /// Creates a compiled program from an `executable` that was loaded from its serialized form and from the
    /// invocation contract that was persisted with it.
    ///
    /// # Parameters
    ///
    ///   - `executable`: Loaded PJRT executable.
    ///   - `invocation`: Invocation contract that was persisted with the executable.
    ///   - `identity`: Identity of the target and of the compiler that produced the executable.
    ///   - `compilation_duration`: Time that the original backend compilation took, if it was recorded.
    ///   - `plan`: Execution plan derived from `executable` and the invocation contract.
    pub(super) fn from_persisted_parts(
        executable: LoadedExecutable<'static>,
        invocation: InvocationMetadata,
        identity: TargetIdentity,
        compilation_duration: Option<Duration>,
        plan: ExecutionPlan,
    ) -> Self {
        Self {
            executable: Arc::new(executable),
            invocation,
            identity: Arc::new(identity),
            compilation_duration,
            analysis: Arc::new(OnceLock::new()),
            plan: Arc::new(plan),
        }
    }

    /// Reuses the native executable with the requesting lowering's boundary and output assignment. Dimension
    /// identities can differ across lowerings of the same executable, and output assignment belongs to each request.
    /// When both already agree, returns the same shared program.
    pub(super) fn rebound_to(mut program: Arc<Self>, lowered: &LoweredProgram) -> Arc<Self> {
        let lowered = &lowered.lowering.invocation;
        let compiled = &program.invocation;
        let same_inputs =
            Arc::ptr_eq(&compiled.input_types, &lowered.input_types) || compiled.input_types == lowered.input_types;
        let same_outputs =
            Arc::ptr_eq(&compiled.output_types, &lowered.output_types) || compiled.output_types == lowered.output_types;
        if !same_inputs || !same_outputs || compiled.output_device_assignment != lowered.output_device_assignment {
            let compiled = &mut Arc::make_mut(&mut program).invocation;
            compiled.input_types = Arc::clone(&lowered.input_types);
            compiled.output_types = Arc::clone(&lowered.output_types);
            compiled.reference_states = Arc::clone(&lowered.reference_states);
            compiled.boundary_mapping = lowered.boundary_mapping.clone();
            compiled.output_device_assignment = lowered.output_device_assignment;
        }
        program
    }

    /// Returns this program with `platform_index` as the index of the target platform that executes it, which an
    /// executable of a module lowered for several platforms takes as its last input (refer to
    /// [`MlirProgramBoundaryMapping::platform_index_input_index`]). Executions of such a program without an index fail
    /// with [`ExecutionError::MissingPlatformIndex`](crate::ExecutionError::MissingPlatformIndex). The index is
    /// uploaded once through the PJRT client of `session`, which must own the executable.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError::IncompatibleExecutable`] when the executable takes no platform index, or when the
    /// execution plan of this program is shared with a clone of it, and the PJRT errors of uploading the index.
    pub(crate) fn with_platform_index(mut self, session: &Session, platform_index: i32) -> Result<Self, Error> {
        let incompatible =
            |reason: &str| Error::Compilation(CompilationError::IncompatibleExecutable { reason: reason.into() });
        if self.invocation.boundary_mapping.platform_index_input_index().is_none() {
            return Err(incompatible("the executable takes no platform index"));
        }
        let plan = Arc::into_inner(self.plan).ok_or_else(|| {
            incompatible("the execution plan of a shared compiled program cannot take a platform index")
        })?;
        self.plan = Arc::new(plan.with_platform_index(session.client(), platform_index)?);
        Ok(self)
    }

    /// Returns this program with `kernel_execution_facts` in place of its recorded kernel execution facts, for tests
    /// of execution admission that need no kernel compiler.
    #[cfg(test)]
    pub(crate) fn with_kernel_execution_facts(mut self, kernel_execution_facts: Option<Vec<u8>>) -> Self {
        self.invocation.kernel_execution_facts = kernel_execution_facts;
        self
    }

    /// Returns this program with `mesh` in place of the mesh that it was compiled for, for tests of execution
    /// admission against a changed topology.
    #[cfg(test)]
    pub(crate) fn with_mesh(mut self, mesh: DeviceMesh) -> Self {
        self.invocation.mesh = mesh;
        self
    }

    /// Returns the loaded PJRT executable.
    #[inline]
    pub fn executable(&self) -> &LoadedExecutable<'static> {
        &self.executable
    }

    /// Returns the types of the flattened public outputs in the order that users see, including reconstructed leaves of
    /// zero size but excluding the hidden final state output suffix appended by reference discharge.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.invocation.output_types()
    }

    /// Returns the runtime contracts resolved against the invoking session on every call.
    #[inline]
    pub fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        self.invocation.runtime_requirements()
    }

    /// Returns the mesh the compiled program runs against.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        self.invocation.mesh()
    }

    /// Returns the effective PJRT compilation options that this program was compiled with.
    #[inline]
    pub fn compilation_options(&self) -> &CompilationOptions {
        self.invocation.compilation_options()
    }

    /// Returns the sharding with which the executable receives each public input, in logical order, including the
    /// placement over auto mesh axes that input types never record (e.g., that of an input sharding override). An input
    /// that the executable never reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero
    /// data type) has the sharding of its declared type, or replication when its type records none.
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.invocation.input_shardings().split_off(self.invocation.capture_count())
    }

    /// Returns the placement of each public output over all mesh axes, including the auto mesh axes that output types
    /// never record and the placements that the compiler chose for the outputs that lowering left open. The hidden
    /// final reference states are excluded.
    #[inline]
    pub fn output_shardings(&self) -> &[Sharding] {
        &self.invocation.output_shardings()[..self.invocation.output_count()]
    }

    /// Returns whether the executable requires the host runtime assertion handler.
    #[inline]
    pub fn requires_assertion_handler(&self) -> bool {
        self.invocation.boundary_mapping().requires_assertion_handler()
    }

    /// Returns the invocation contract of this program, with the output shardings that its executable resolved.
    #[inline]
    pub(crate) fn invocation(&self) -> &InvocationMetadata {
        &self.invocation
    }

    /// Returns the identity of the target and of the compiler that this program was compiled for.
    #[inline]
    pub(crate) fn identity(&self) -> &TargetIdentity {
        &self.identity
    }

    /// Returns the execution metadata that was derived once when this program was compiled or loaded.
    #[inline]
    pub(crate) fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// Returns the wall-clock duration of the PJRT compilation request, if retained by the artifact.
    #[inline]
    pub(super) fn compilation_duration(&self) -> Option<Duration> {
        self.compilation_duration
    }

    /// Returns the shared lazy analysis result, retaining both successful queries and their original failures.
    #[inline]
    pub(super) fn analysis(&self) -> &Arc<OnceLock<Result<CompilationAnalysis, Error>>> {
        &self.analysis
    }

    /// Returns the backend's optimized program only when explicitly requested.
    pub fn optimized_program(&self) -> Result<OptimizedProgram, Error> {
        Ok(OptimizedProgram::new(self.executable.executable()?.optimized_program()?))
    }

    /// Returns whether this executable requires a stateful reference invocation boundary.
    #[inline]
    pub(crate) fn requires_stateful_call(&self) -> bool {
        !self.invocation.reference_states.is_empty()
    }

    /// Returns whether this executable has no captures, needs no stateful call, and has a public boundary that matches
    /// `inputs` and `outputs`. It is checked before an independently loaded executable is exposed.
    pub(crate) fn matches_stateless_signature(&self, inputs: &[ArrayType], outputs: &[ArrayType]) -> bool {
        // An independently loaded executable recreates its dimension variables, and `ArrayType` equality compares
        // their identities, so boundaries that are not equal are compared through their canonical encoding.
        let input_types = self.invocation.input_types.as_ref();
        self.invocation.capture_count == 0
            && !self.requires_stateful_call()
            && ((input_types == inputs && self.output_types() == outputs)
                || canonical_boundary_types(input_types, self.output_types())
                    == canonical_boundary_types(inputs, outputs))
    }
}

impl TypedProgram for CompiledProgram {
    type Type = Type;

    // Core reads the public logical signature in the type universe of the domain, which excludes the hidden
    // final state output suffix appended by reference discharge, like the inherent `output_types` function.
    fn input_count(&self) -> usize {
        self.invocation.input_types.len()
    }

    fn input_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.invocation.input_types.iter().cloned().map(Into::into).collect())
    }

    fn output_count(&self) -> usize {
        self.invocation.output_count
    }

    fn output_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.output_types().iter().cloned().map(Into::into).collect())
    }
}

/// Identity of the target and of the compiler that a program is lowered and compiled for. An executable is reused
/// only for a lowering with the same identity, and a persisted executable is loaded only by a session with it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub(crate) struct TargetIdentity {
    /// PJRT platform name of the client.
    platform_name: String,

    /// PJRT platform version of the client.
    platform_version: String,

    /// PJRT device kinds of the mesh devices, in mesh order.
    device_kinds: Vec<String>,

    /// Exact Ryft, OpenXLA, and JAX build identity.
    compiler_identity: String,

    /// Canonical XLA flags of the process (refer to [`Self::canonical_xla_flags`]).
    xla_flags: String,
}

impl TargetIdentity {
    /// Captures the identity of `target`, of this build, and of this process for a program on `mesh`.
    pub(super) fn new(target: &Target, mesh: &DeviceMesh) -> Result<Self, Error> {
        Ok(Self {
            platform_name: target.platform_name().to_string(),
            platform_version: target.platform_version().to_string(),
            device_kinds: target.mesh_device_kinds(mesh)?,
            compiler_identity: COMPILER_IDENTITY.as_str().to_string(),
            xla_flags: Self::canonical_xla_flags(&std::env::var("XLA_FLAGS").unwrap_or_default()),
        })
    }

    /// Returns the canonical form of the raw `XLA_FLAGS` value `xla_flags`, which compilation keys and the loading of
    /// persisted executables compare. The flags are split on whitespace and sorted, and the flags in
    /// [`PERSISTENT_KEY_EXCLUDED_XLA_FLAGS`] are dropped, which only write diagnostics, name local paths, or set the
    /// device count of the host platform, which the device mesh already covers, so they do not change generated code.
    /// A flag is matched by its name before any `=`, without its leading `--`, as JAX matches the flags that it
    /// excludes from its persistent cache keys in
    /// [`jax/_src/cache_key.py`](https://github.com/jax-ml/jax/blob/main/jax/_src/cache_key.py). The remaining flags
    /// are joined with single spaces.
    pub(crate) fn canonical_xla_flags(xla_flags: &str) -> String {
        let mut flags = xla_flags
            .split_whitespace()
            .filter(|flag| {
                let name = flag.split_once('=').map_or(*flag, |(name, _)| name);
                !name.strip_prefix("--").is_some_and(|name| PERSISTENT_KEY_EXCLUDED_XLA_FLAGS.contains(&name))
            })
            .collect::<Vec<_>>();
        flags.sort_unstable();
        flags.join(" ")
    }

    /// Returns the PJRT platform name of the client.
    #[inline]
    pub(crate) fn platform_name(&self) -> &str {
        &self.platform_name
    }

    /// Returns the PJRT platform version of the client.
    #[inline]
    pub(crate) fn platform_version(&self) -> &str {
        &self.platform_version
    }

    /// Returns the PJRT device kinds of the mesh devices, in mesh order.
    #[inline]
    pub(crate) fn device_kinds(&self) -> &[String] {
        &self.device_kinds
    }

    /// Returns the exact Ryft, OpenXLA, and JAX build identity.
    #[inline]
    pub(crate) fn compiler_identity(&self) -> &str {
        &self.compiler_identity
    }

    /// Returns the canonical XLA flags of the process (refer to [`Self::canonical_xla_flags`]).
    #[inline]
    pub(crate) fn xla_flags(&self) -> &str {
        &self.xla_flags
    }

    /// Returns whether an executable for this platform depends on the positions of its devices in the mesh rather than
    /// on which devices of the same kinds they are, which is the case for the `cpu`, `cuda`, and `rocm` platforms.
    /// Their PJRT clients apply the device assignment of the compilation options passed to deserialization, so an
    /// executable that was compiled for some devices loads for others. Persistent compilation keys then identify
    /// devices by position, as JAX strips the device assignment from its GPU keys in
    /// [`jax/_src/cache_key.py`](https://github.com/jax-ml/jax/blob/main/jax/_src/cache_key.py), and loading binds
    /// a persisted executable to the devices of the requesting program. Other platforms keep device identifiers.
    pub(crate) fn identifies_devices_by_position(&self) -> bool {
        ["cpu", "cuda", "rocm"].iter().any(|platform| self.platform_name.eq_ignore_ascii_case(platform))
    }
}

/// Owned invocation contract shared by lowered and compiled artifacts.
///
/// A compiled artifact can also be loaded independently of its source, so StableHLO text and live constant bindings
/// belong only to the lowering.
#[derive(Clone, Debug)]
pub(crate) struct InvocationMetadata {
    /// Effective PJRT compilation options, including SPMD partition count.
    compilation_options: CompilationOptions,

    /// Effective program input types, with captures first.
    input_types: Arc<[ArrayType]>,

    /// Effective program output types after applying output sharding overrides.
    output_types: Arc<[ArrayType]>,

    /// Number of leading program outputs exposed through the structured public function output.
    output_count: usize,

    /// Number of leading program inputs supplied by the staged capture table and
    /// [`LoweredProgram::session_constants`].
    capture_count: usize,

    /// Binding recipes for external reference states in canonical source order.
    ///
    /// Flat input positions are derived from each binding's source and [`Self::capture_count`].
    reference_states: Arc<[ExternalReferenceBinding]>,

    /// Mapping from the logical boundary to the executable boundary shared by StableHLO and PJRT.
    boundary_mapping: MlirProgramBoundaryMapping,

    /// Canonical runtime contracts resolved against the invoking session.
    runtime_requirements: Arc<[RuntimeRequirement]>,

    /// Donation declarations for public inputs. Captures are never donatable.
    donation_flags: Arc<[bool]>,

    /// Effective sharding expected for every executable array input, including materialized captures first.
    expected_input_shardings: Arc<[Sharding]>,

    /// Runtime placement of every logical output over all mesh axes, including the auto mesh axes that output types
    /// never record. It also covers the hidden final reference states after the public outputs. The placement of an
    /// output flagged in [`Self::open_outputs`] is only the placement that its type records. Compilation
    /// resolves its placement over auto mesh axes from the executable.
    output_shardings: Arc<[Sharding]>,

    /// Whether lowering left each program output open over auto mesh axes, so that the compiler chooses its placement
    /// over them, as JAX does for outputs without `out_shardings`. Compiled programs have `None` here.
    open_outputs: Option<Arc<[bool]>>,

    /// Whether executions commit each program output to its devices whatever the commitment of their inputs (refer to
    /// [`Self::committed_outputs`]).
    committed_outputs: Arc<[bool]>,

    /// Whether this invocation takes output assignment from the caller or names its devices explicitly.
    output_device_assignment: OutputDeviceAssignment,

    /// Concrete mesh against which the module was lowered.
    mesh: DeviceMesh,

    /// Exact live execution facts for selected kernels, absent for ordinary executables.
    kernel_execution_facts: Option<Vec<u8>>,
}

impl InvocationMetadata {
    /// Creates the invocation contract of a program.
    ///
    /// # Parameters
    ///
    ///   - `compilation_options`: Exact options that PJRT compiles the module with.
    ///   - `input_types`: Effective flat input types, starting with the lowered captures.
    ///   - `output_types`: Flat output types, including the hidden final reference states.
    ///   - `output_count`: Number of public outputs.
    ///   - `capture_count`: Number of leading inputs that are lowered captures.
    ///   - `reference_states`: External reference states of the program.
    ///   - `boundary_mapping`: Mapping between the logical boundary and the executable's input and output slots.
    ///   - `runtime_requirements`: Runtime contracts that executions of the program need.
    ///   - `donation_flags`: Donation declaration of each public input.
    ///   - `expected_input_shardings`: Sharding that each executable array input must have at the call boundary.
    ///   - `output_shardings`: Runtime placement of each output.
    ///   - `open_outputs`: Whether the compiler chooses the placement of each output over auto mesh axes, for a
    ///     lowering, or [`None`] for a compiled program, whose output shardings are resolved.
    ///   - `committed_outputs`: Whether executions commit each output whatever the commitment of their inputs.
    ///   - `output_device_assignment`: Whether this invocation takes output assignment from the caller.
    ///   - `mesh`: Device mesh that the program is compiled for and executes on.
    ///   - `kernel_execution_facts`: Configuration key of the live execution facts when the module embeds kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        compilation_options: CompilationOptions,
        input_types: Arc<[ArrayType]>,
        output_types: Arc<[ArrayType]>,
        output_count: usize,
        capture_count: usize,
        reference_states: Arc<[ExternalReferenceBinding]>,
        boundary_mapping: MlirProgramBoundaryMapping,
        runtime_requirements: Arc<[RuntimeRequirement]>,
        donation_flags: Arc<[bool]>,
        expected_input_shardings: Arc<[Sharding]>,
        output_shardings: Arc<[Sharding]>,
        open_outputs: Option<Arc<[bool]>>,
        committed_outputs: Arc<[bool]>,
        output_device_assignment: OutputDeviceAssignment,
        mesh: DeviceMesh,
        kernel_execution_facts: Option<Vec<u8>>,
    ) -> Self {
        Self {
            compilation_options,
            input_types,
            output_types,
            output_count,
            capture_count,
            reference_states,
            boundary_mapping,
            runtime_requirements,
            donation_flags,
            expected_input_shardings,
            output_shardings,
            open_outputs,
            committed_outputs,
            output_device_assignment,
            mesh,
            kernel_execution_facts,
        }
    }

    /// Returns the effective PJRT compilation options of the program.
    #[inline]
    pub(crate) fn compilation_options(&self) -> &CompilationOptions {
        &self.compilation_options
    }

    /// Returns the effective program input types, with captures first.
    #[inline]
    pub(crate) fn input_types(&self) -> &[ArrayType] {
        &self.input_types
    }

    /// Returns the types of the flattened public outputs, including leaves of zero size erased from the executable
    /// ABI but excluding the hidden final state output suffix appended by reference discharge.
    #[inline]
    pub(crate) fn output_types(&self) -> &[ArrayType] {
        &self.output_types[..self.output_count]
    }

    /// Returns the types of all flattened program outputs, with the public outputs from [`Self::output_types`]
    /// followed by the hidden final state outputs appended by reference discharge.
    #[inline]
    pub(crate) fn all_output_types(&self) -> &[ArrayType] {
        &self.output_types
    }

    /// Returns the number of leading program outputs exposed through the structured public function output.
    #[inline]
    pub(crate) fn output_count(&self) -> usize {
        self.output_count
    }

    /// Returns the number of leading program inputs supplied by the staged capture table, followed by the hidden
    /// inputs that carry [`LoweredProgram::session_constants`].
    #[inline]
    pub(crate) fn capture_count(&self) -> usize {
        self.capture_count
    }

    /// Returns the binding recipes for external reference states in canonical source order, whose final states are
    /// the hidden outputs of the executable. Flat input positions are derived from each binding's source and
    /// [`Self::capture_count`].
    #[inline]
    pub(crate) fn reference_states(&self) -> &[ExternalReferenceBinding] {
        &self.reference_states
    }

    /// Returns the mapping between the logical boundary of the program and the slots of its executable.
    #[inline]
    pub(crate) fn boundary_mapping(&self) -> &MlirProgramBoundaryMapping {
        &self.boundary_mapping
    }

    /// Returns the runtime contracts that the invoking session must provide before compilation or execution.
    #[inline]
    pub(crate) fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        &self.runtime_requirements
    }

    /// Returns the default donation flag of each public input.
    #[inline]
    pub(crate) fn donation_flags(&self) -> &[bool] {
        &self.donation_flags
    }

    /// Returns the effective sharding expected for every executable array input, including materialized captures first.
    #[inline]
    pub(crate) fn expected_input_shardings(&self) -> &[Sharding] {
        &self.expected_input_shardings
    }

    /// Returns the sharding with which the program receives each of its inputs, in logical order with captures first,
    /// including the placement over auto mesh axes that input types never record. An input that the executable never
    /// reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero data type) has the
    /// sharding of its declared type, or replication when its type records none.
    pub(crate) fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.boundary_mapping
            .input_mapping()
            .iter()
            .zip(self.input_types.iter())
            .enumerate()
            .map(|(index, (executable_index, input_type))| {
                if self.boundary_mapping.is_unread_input(index) {
                    return None;
                }
                Some(match executable_index {
                    Some(index) => self.expected_input_shardings[*index].clone(),
                    None => CallOperation::declared_input_sharding(input_type, self.mesh.logical_mesh()),
                })
            })
            .collect()
    }

    /// Returns the runtime placement of every logical output over all mesh axes, including the auto mesh axes that
    /// output types never record. It also covers the hidden final reference states after the public outputs. The
    /// placement of an output flagged in [`Self::open_outputs`] is only the placement that its type records, and
    /// compilation resolves its placement over auto mesh axes from the executable.
    #[inline]
    pub(crate) fn output_shardings(&self) -> &[Sharding] {
        &self.output_shardings
    }

    /// Returns whether lowering left each program output open over auto mesh axes, so that the compiler chooses its
    /// placement over them, as JAX does for outputs without `out_shardings`, or [`None`] for a compiled program.
    #[inline]
    pub(crate) fn open_outputs(&self) -> Option<&[bool]> {
        self.open_outputs.as_deref()
    }

    /// Returns whether executions of the program commit each program output to its devices whatever the commitment of
    /// their inputs. This is the case for every public output of a lowering that requests a placement explicitly
    /// anywhere (i.e., through an input or output sharding override, or through a `place` with a target or a
    /// `constrain_sharding` in any region that it emits), as JAX commits the results of `jit` functions with explicit
    /// shardings. It is also the case for every output, including the hidden final reference states, of a lowering
    /// for a mesh of more than one device, as JAX commits every result of a computation on more than one device. The
    /// arrays that a lowering captures never commit its outputs, as JAX ignores the commitment of the arrays that a
    /// `jit` function closes over. Lowerings of the same module can differ in these flags (e.g., the identity and a
    /// placement onto the memory that a device array is already in, which lowers to nothing), so they are part of the
    /// compilation key, and a cached program serves only lowerings that commit the same outputs.
    #[inline]
    pub(crate) fn committed_outputs(&self) -> &[bool] {
        &self.committed_outputs
    }

    /// Returns how an invocation assigns its output devices.
    #[inline]
    pub(crate) fn output_device_assignment(&self) -> OutputDeviceAssignment {
        self.output_device_assignment
    }

    /// Returns the device mesh that the program is compiled for and executes on.
    #[inline]
    pub(crate) fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Returns the execution facts that selected kernels were compiled against, or [`None`] for a program without
    /// selected kernels.
    #[inline]
    pub(crate) fn kernel_execution_facts(&self) -> Option<&[u8]> {
        self.kernel_execution_facts.as_deref()
    }
    /// Returns the flat input index of each of the external `reference_states` of a program, after validating the
    /// states against the logical signature of the program. Lowering admits reference states by these rules, and
    /// loading a persisted executable checks them again, because executions trust them.
    ///
    /// # Parameters
    ///
    ///   - `reference_states`: External reference states of the program.
    ///   - `input_types`: Effective flat input types of the program, starting with its lowered captures.
    ///   - `capture_count`: Number of leading inputs that are lowered captures.
    ///   - `output_count`: Number of public outputs.
    ///   - `all_output_count`: Number of outputs, including the hidden final reference states.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] if the states do not follow strictly increasing input order, if a
    /// state reads an input that the program does not have, or if the mutated states do not cover the hidden outputs
    /// exactly once and in order. Returns [`CompilationError::UnsupportedReferenceAbi`] if the input of a state has a
    /// zero-space type, is not in device memory, has an unbounded dynamic dimension, or is mutated while having a
    /// bounded dynamic dimension.
    pub(super) fn reference_state_input_indices(
        reference_states: &[ExternalReferenceBinding],
        input_types: &[ArrayType],
        capture_count: usize,
        output_count: usize,
        all_output_count: usize,
    ) -> Result<Vec<usize>, Error> {
        let unsupported = |reason: String| Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason });
        if output_count > all_output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "output count {output_count} exceeds the complete discharged output count {all_output_count}",
            ))
            .into());
        }
        let input_indices = reference_states
            .iter()
            .map(|state| state.source().flat_input_index(capture_count))
            .collect::<Result<Vec<_>, _>>()?;
        if input_indices.windows(2).any(|indices| indices[0] >= indices[1]) {
            return Err(ProgramError::MalformedProgram(
                "external reference states must follow strictly increasing logical input order".to_string(),
            )
            .into());
        }
        if !reference_states
            .iter()
            .filter_map(ExternalReferenceBinding::output_index)
            .eq(output_count..all_output_count)
        {
            return Err(ProgramError::MalformedProgram(
                "hidden discharged outputs must be covered exactly once by mutated external state".to_string(),
            )
            .into());
        }
        for (state, &input_index) in reference_states.iter().zip(&input_indices) {
            let input_type = input_types.get(input_index).ok_or_else(|| {
                ProgramError::MalformedProgram(format!("external state logical input {input_index} is out of range"))
            })?;
            if input_type.data_type().is_zero() {
                return Err(unsupported(format!(
                    "external reference state at logical input {input_index} cannot use a zero-space type because it \
                     has no executable buffer",
                )));
            }
            if input_type.memory() != Memory::Device {
                return Err(unsupported(format!(
                    "external reference state at logical input {input_index} must use device memory",
                )));
            }
            if input_type
                .shape()
                .dimensions()
                .iter()
                .any(|dimension| dimension.value().is_none() && dimension.upper_bound().is_none())
            {
                return Err(unsupported(format!(
                    "external reference state at logical input {input_index} has an unbounded dynamic dimension",
                )));
            }
            if input_type.static_shape().is_none() && state.output_index().is_some() {
                return Err(unsupported(format!(
                    "mutated bounded-dynamic external state input {input_index} is unsupported because backend alias \
                     compatibility has not been verified",
                )));
            }
        }
        Ok(input_indices)
    }

    /// Returns the first field of the invocation metadata on which the two programs disagree, if any. Output placements
    /// are compared for the outputs that neither program leaves to the compiler, because the placement of an open
    /// output is only known once the compiler has chosen it, and they are not compared when neither program is a
    /// lowering, because a compiled program does not record which of its outputs were open. Output types do not record
    /// placements along auto mesh axes, so this comparison is what distinguishes executables that place an output
    /// along different auto axes of the same size, whose buffers have the same shapes.
    pub(super) fn incompatible_field(&self, other: &Self) -> Option<&'static str> {
        // Structurally equal boundary types have equal canonical encodings, so only unequal ones pay for encoding both.
        let equal_boundary_types = self.input_types == other.input_types && self.output_types == other.output_types;
        if !equal_boundary_types
            && canonical_boundary_types(&self.input_types, &self.output_types)
                != canonical_boundary_types(&other.input_types, &other.output_types)
        {
            Some("boundary types")
        } else if self.output_count != other.output_count {
            Some("output count")
        } else if self.reference_states != other.reference_states {
            Some("reference-state signature")
        } else if self.boundary_mapping != other.boundary_mapping {
            Some("executable signature")
        } else if self.runtime_requirements != other.runtime_requirements {
            Some("runtime requirements")
        } else if self.donation_flags != other.donation_flags {
            Some("donation flags")
        } else if self.capture_count != other.capture_count {
            Some("capture count")
        } else if self.expected_input_shardings != other.expected_input_shardings {
            Some("input shardings")
        } else if !self.has_compatible_output_shardings(other) {
            Some("output shardings")
        } else if self.committed_outputs != other.committed_outputs {
            Some("committed outputs")
        } else if self.mesh != other.mesh {
            Some("device mesh")
        } else if self.kernel_execution_facts != other.kernel_execution_facts {
            Some("kernel execution facts")
        } else {
            None
        }
    }

    /// Returns whether the two programs place the outputs that neither of them leaves open the same way, as
    /// [`Self::incompatible_field`] describes.
    fn has_compatible_output_shardings(&self, other: &Self) -> bool {
        if self.open_outputs.is_none() && other.open_outputs.is_none() {
            return true;
        }
        let is_open = |open_outputs: Option<&[bool]>, index: usize| {
            open_outputs.is_some_and(|open_outputs| open_outputs.get(index).copied().unwrap_or(false))
        };
        self.output_shardings.len() == other.output_shardings.len()
            && self.output_shardings.iter().zip(other.output_shardings.iter()).enumerate().all(
                |(index, (sharding, other_sharding))| {
                    is_open(self.open_outputs.as_deref(), index)
                        || is_open(other.open_outputs.as_deref(), index)
                        || sharding == other_sharding
                },
            )
    }

    /// Validates that `replacement` preserves this program's complete invocation contract, naming the first
    /// incompatible metadata field otherwise.
    pub(super) fn validate_replacement(&self, replacement: &Self) -> Result<(), Error> {
        let incompatible = self
            .incompatible_field(replacement)
            .or((self.output_device_assignment != replacement.output_device_assignment)
                .then_some("output device assignment"));
        match incompatible {
            Some(field) => Err(Error::Compilation(CompilationError::IncompatibleExecutable {
                reason: format!("replacement executable has incompatible {field}"),
            })),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayType, CompiledFunction, DataType, Dimension, DimensionBounds, DimensionVariable, ExternalReferenceBinding,
        LoweredFunction, MeshAxisType, ReferenceAddUpdate, ReferenceRead, ReferenceSource, ReferenceType, Shape,
        ShardingDimension, Sin,
    };

    use crate::compilation::functions::{compile_statefully, stage};
    use crate::lowering::programs::MlirProgramBoundaryMapping;
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, device_mesh_2x2, execution_client};
    use crate::{Error, Options, Session};

    use super::*;

    /// Lowers `f(x, z) = (sin(x), x, z)` on a mesh of two devices with an auto axis `x`, whose input override splits
    /// `x` along that axis, which its type does not record, and replicates the bufferless `z` of the zero data type.
    /// Returns the lowered function and the split sharding.
    fn lower_auto_axis_function(
        session: &Session,
        mesh: &DeviceMesh,
    ) -> (LoweredFunction<Session, (Type, Type), (Type, Type, Type)>, Sharding) {
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_types = (ArrayType::new_static(DataType::F32, [4]), ArrayType::scalar(DataType::Zero));
        let options = Options::new(mesh.clone()).with_input_shardings(vec![split.clone(), replicated]);
        let staged = stage::<_, (ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType)>(
            |(x, z)| (x.sin().unwrap(), x, z),
            input_types,
            options,
        )
        .unwrap()
        .into_inner();
        (staged.lower(session).unwrap(), split)
    }

    #[test]
    fn test_lowered_program_input_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);

        // The split input keeps the placement of its override over the auto axis, and the bufferless input, which has
        // no executable slot, reports the sharding of its declared type.
        assert_eq!(
            lowered.lowered_program().input_shardings(),
            vec![Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0))],
        );
    }

    #[test]
    fn test_lowered_program_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);

        // The compiler chooses the placement of `sin(x)` over the auto axis, while the output that returns `x` is placed
        // where `x` enters the executable.
        assert_eq!(
            lowered.lowered_program().output_shardings(),
            vec![None, Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0))],
        );
    }

    #[test]
    fn test_compiled_program_input_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);
        let compiled: CompiledFunction<Session, (Type, Type), (Type, Type, Type)> = lowered.compile(&session).unwrap();
        assert_eq!(
            compiled.compiled_program().input_shardings(),
            vec![Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0))],
        );
    }

    #[test]
    fn test_compiled_program_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);
        let compiled: CompiledFunction<Session, (Type, Type), (Type, Type, Type)> = lowered.compile(&session).unwrap();

        // The compiled program reports the placement that the compiler chose for the output that lowering left open.
        assert_eq!(
            compiled.compiled_program().output_shardings(),
            &[split.clone(), split, Sharding::replicated(mesh.logical_mesh().clone(), 0)],
        );

        // The hidden final state of a mutated reference is not a public output.
        let state_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))
            .unwrap();
        let stateful = compile_statefully::<_, (Type, Type), Type>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(state_type.clone())), Type::Array(state_type)),
            &session,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let program = stateful.executable().compiled_program();
        assert_eq!(program.invocation().output_shardings().len(), 2);
        assert_eq!(program.output_shardings(), &program.invocation().output_shardings()[..1]);
    }

    #[test]
    fn test_compiled_program_matches_stateless_signature() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let compile = |upper: usize| {
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(upper)).unwrap());
            let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
                .unwrap();
            let staged =
                stage::<_, ArrayType, ArrayType>(|input| input.clone() + input, input_type, Options::new(mesh.clone()))
                    .unwrap()
                    .into_inner();
            let compiled: CompiledFunction<Session, Type, Type> =
                staged.lower(&session).unwrap().compile(&session).unwrap();
            compiled
        };

        // Two compilations of one function create distinct dimension variables, like a compilation and the executable
        // that is later loaded for it, and their boundaries still match. A boundary with another bound does not. The
        // second compilation reuses the executable of the first and keeps its own boundary types.
        let (first, second, other) = (compile(8), compile(8), compile(9));
        assert_eq!(session.cached_program_count(), 2);
        let (first, second, other) = (first.compiled_program(), second.compiled_program(), other.compiled_program());
        assert_ne!(first.invocation().input_types(), second.invocation().input_types());
        assert!(first.matches_stateless_signature(first.invocation().input_types(), first.output_types()));
        assert!(first.matches_stateless_signature(second.invocation().input_types(), second.output_types()));
        assert!(!first.matches_stateless_signature(other.invocation().input_types(), other.output_types()));
    }

    #[test]
    fn test_target_identity_new() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let target = session.target().unwrap();
        let identity = TargetIdentity::new(target, &mesh).unwrap();
        assert_eq!(identity.platform_name(), target.platform_name());
        assert_eq!(identity.platform_version(), target.platform_version());
        assert_eq!(identity.device_kinds(), target.mesh_device_kinds(&mesh).unwrap());
        assert_eq!(identity.compiler_identity(), COMPILER_IDENTITY.as_str());
        assert_eq!(
            identity.xla_flags(),
            TargetIdentity::canonical_xla_flags(&std::env::var("XLA_FLAGS").unwrap_or_default()),
        );
        assert_eq!(identity, TargetIdentity::new(target, &mesh).unwrap());
    }

    #[test]
    fn test_target_identity_canonical_xla_flags() {
        // Flags are sorted, whitespace is normalized, and the flags that do not change generated code are dropped
        // whatever their values, including those given without a value.
        assert_eq!(TargetIdentity::canonical_xla_flags(""), "");
        assert_eq!(
            TargetIdentity::canonical_xla_flags(
                "  --xla_gpu_autotune_level=0 --xla_dump_to=/tmp/dumps\n\t--xla_cpu_enable_fast_math=true \
                 --xla_dump_hlo_as_text --xla_force_host_platform_device_count=8 --xla_gpu_cuda_data_dir=/opt/cuda",
            ),
            "--xla_cpu_enable_fast_math=true --xla_gpu_autotune_level=0",
        );

        // Only exact names are dropped, so a flag whose name merely starts with an excluded name is kept, and so is an
        // excluded name that is not given as a `--` flag.
        assert_eq!(
            TargetIdentity::canonical_xla_flags("--xla_dump_to_other=1 xla_dump_to=/tmp"),
            "--xla_dump_to_other=1 xla_dump_to=/tmp",
        );
    }

    #[test]
    fn test_target_identity_identifies_devices_by_position() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let identity = TargetIdentity::new(session.target().unwrap(), &mesh).unwrap();
        let on_platform = |platform_name: &str| {
            let mut identity = serde_json::to_value(&identity).unwrap();
            identity["platform_name"] = serde_json::json!(platform_name);
            serde_json::from_value::<TargetIdentity>(identity).unwrap()
        };

        // Executables on CPUs and GPUs depend only on the positions of their devices, while those of other platforms
        // stay tied to their devices. Platform names are compared without regard to case.
        assert!(identity.identifies_devices_by_position());
        assert!(on_platform("cuda").identifies_devices_by_position());
        assert!(on_platform("ROCM").identifies_devices_by_position());
        assert!(!on_platform("tpu").identifies_devices_by_position());
        assert!(!on_platform("metal").identifies_devices_by_position());
    }

    #[test]
    fn test_invocation_metadata_reference_state_input_indices() {
        let scalar = ArrayType::scalar(DataType::F32);
        let dynamic = |upper: Option<usize>| {
            let extent = DimensionVariable::new("n", DimensionBounds::new(0, upper).unwrap());
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
        };
        let capture = |output_index| ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, output_index);
        let input = |output_index| ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, output_index);
        let indices = |states: &[ExternalReferenceBinding], input_types: &[ArrayType], all_output_count: usize| {
            InvocationMetadata::reference_state_input_indices(states, input_types, 1, 1, all_output_count)
        };
        let types = [scalar.clone(), scalar.clone()];

        // A read state has no hidden output, and each mutated state has the next one after the public outputs.
        assert_eq!(indices(&[], &types, 1), Ok(Vec::new()));
        assert_eq!(indices(&[capture(None), input(Some(1))], &types, 2), Ok(vec![0, 1]));
        assert_eq!(indices(&[capture(Some(1)), input(Some(2))], &types, 3), Ok(vec![0, 1]));

        // The states of a malformed discharge are rejected before any of them is read.
        let malformed = |message: &str| Err(Error::from(ProgramError::MalformedProgram(message.to_string())));
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[], &types, 1, 2, 1),
            malformed("output count 2 exceeds the complete discharged output count 1"),
        );
        assert_eq!(
            indices(&[input(None), capture(None)], &types, 1),
            malformed("external reference states must follow strictly increasing logical input order"),
        );
        assert_eq!(
            indices(&[capture(None), input(None)], &types, 2),
            malformed("hidden discharged outputs must be covered exactly once by mutated external state"),
        );
        assert_eq!(
            indices(&[capture(Some(2)), input(Some(1))], &types, 3),
            malformed("hidden discharged outputs must be covered exactly once by mutated external state"),
        );
        assert_eq!(
            indices(&[input(None)], &types[..1], 1),
            malformed("external state logical input 1 is out of range"),
        );

        // The inputs of the states must have buffers on the device and bounded extents.
        let unsupported = |reason: &str| {
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason: reason.to_string() }))
        };
        assert_eq!(
            indices(&[capture(None)], &[ArrayType::scalar(DataType::Zero), scalar.clone()], 1),
            unsupported(
                "external reference state at logical input 0 cannot use a zero-space type because it has no \
                 executable buffer",
            ),
        );
        assert_eq!(
            indices(&[input(None)], &[scalar.clone(), scalar.clone().with_memory(Memory::Host { pinned: false })], 1),
            unsupported("external reference state at logical input 1 must use device memory"),
        );
        assert_eq!(
            indices(&[capture(None)], &[dynamic(None), scalar.clone()], 1),
            unsupported("external reference state at logical input 0 has an unbounded dynamic dimension"),
        );
        assert_eq!(indices(&[capture(None)], &[dynamic(Some(4)), scalar.clone()], 1), Ok(vec![0]));
        assert_eq!(
            indices(&[capture(Some(1))], &[dynamic(Some(4)), scalar], 2),
            unsupported(
                "mutated bounded-dynamic external state input 0 is unsupported because backend alias compatibility \
                 has not been verified",
            ),
        );
    }

    #[test]
    fn test_invocation_metadata_incompatible_field() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let other_mesh = device_mesh_2x2();
        let boundary_mapping = MlirProgramBoundaryMapping::new(&[], &[]);
        let other_boundary_mapping = MlirProgramBoundaryMapping::new(&[ArrayType::scalar(DataType::F32)], &[]);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let current = InvocationMetadata {
            compilation_options: CompilationOptions::default(),
            input_types: [].into(),
            output_types: [].into(),
            output_count: 0,
            reference_states: [].into(),
            boundary_mapping,
            runtime_requirements: [].into(),
            donation_flags: [false].into(),
            capture_count: 0,
            expected_input_shardings: [].into(),
            output_shardings: [].into(),
            committed_outputs: [].into(),
            output_device_assignment: OutputDeviceAssignment::Fixed,
            open_outputs: None,
            mesh,
            kernel_execution_facts: None,
        };
        assert_eq!(current.incompatible_field(&current), None);
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                boundary_mapping: other_boundary_mapping,
                ..current.clone()
            }),
            Some("executable signature"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { committed_outputs: [true].into(), ..current.clone() }),
            Some("committed outputs"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { capture_count: 1, ..current.clone() }),
            Some("capture count")
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                expected_input_shardings: [sharding.clone()].into(),
                ..current.clone()
            }),
            Some("input shardings"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { mesh: other_mesh, ..current.clone() }),
            Some("device mesh")
        );

        // Output placements are compared for the outputs that a lowering leaves closed, because a compiled program
        // records the placement that the compiler chose for an open output and does not record which outputs were open.
        let other_sharding = Sharding::replicated(current.mesh.logical_mesh().clone(), 1);
        let lowered = InvocationMetadata {
            output_shardings: [sharding].into(),
            open_outputs: Some([false].into()),
            ..current.clone()
        };
        let compiled =
            InvocationMetadata { output_shardings: [other_sharding].into(), open_outputs: None, ..current.clone() };
        assert_eq!(lowered.incompatible_field(&lowered), None);
        assert_eq!(lowered.incompatible_field(&compiled), Some("output shardings"));
        assert_eq!(compiled.incompatible_field(&lowered), Some("output shardings"));
        assert_eq!(
            InvocationMetadata { open_outputs: Some([true].into()), ..lowered.clone() }.incompatible_field(&compiled),
            None
        );
        assert_eq!(compiled.incompatible_field(&InvocationMetadata { open_outputs: None, ..lowered.clone() }), None);
    }

    #[test]
    fn test_invocation_metadata_validate_replacement() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let boundary_mapping = MlirProgramBoundaryMapping::new(&[], &[]);
        let current = InvocationMetadata {
            compilation_options: CompilationOptions::default(),
            input_types: [].into(),
            output_types: [].into(),
            output_count: 0,
            reference_states: [].into(),
            boundary_mapping,
            runtime_requirements: [].into(),
            donation_flags: [false].into(),
            capture_count: 0,
            expected_input_shardings: [].into(),
            output_shardings: [].into(),
            committed_outputs: [].into(),
            output_device_assignment: OutputDeviceAssignment::Fixed,
            open_outputs: None,
            mesh,
            kernel_execution_facts: None,
        };
        let replacement = InvocationMetadata { kernel_execution_facts: Some(b"changed".to_vec()), ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible kernel execution facts",
        ));
        let requirements = [RuntimeRequirement::builtin("test.runtime")];
        let replacement = InvocationMetadata { runtime_requirements: requirements.into(), ..current.clone() };
        assert_eq!(current.incompatible_field(&replacement), Some("runtime requirements"));
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible runtime requirements",
        ));
        let replacement = InvocationMetadata { donation_flags: [true].into(), ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible donation flags",
        ));
        let replacement = InvocationMetadata { output_count: 1, ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible output count",
        ));
        let state = ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None);
        let replacement = InvocationMetadata { reference_states: [state].into(), ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible reference-state signature",
        ));
        // Whether an executable requires the runtime assertion handler is part of its boundary mapping.
        let asserting = current.boundary_mapping.clone().with_effects(false, false, true, false);
        let replacement = InvocationMetadata { boundary_mapping: asserting, ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible executable signature",
        ));

        // Boundary types compare through the persistent encoding, which numbers dimension variables canonically.
        // Structurally identical bounded dynamic boundaries built from fresh dimension variables must be compatible
        // even though `ArrayType` equality compares dimension variables by identity, while a genuinely different
        // boundary must be rejected.
        let dynamic_boundary = || {
            vec![ArrayType::new(
                DataType::F32,
                Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                    "n",
                    DimensionBounds::new(0, Some(8)).unwrap(),
                ))]),
            )]
        };
        let left_types = dynamic_boundary();
        let right_types = dynamic_boundary();
        assert_ne!(left_types, right_types);
        let left = InvocationMetadata { input_types: left_types.into(), ..current.clone() };
        let right = InvocationMetadata { input_types: right_types.into(), ..current.clone() };
        assert!(matches!(left.validate_replacement(&right), Ok(())));
        let static_types = vec![ArrayType::scalar(DataType::F32)];
        let different = InvocationMetadata { input_types: static_types.into(), ..current.clone() };
        assert!(matches!(
            left.validate_replacement(&different),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible boundary types",
        ));
    }
}
