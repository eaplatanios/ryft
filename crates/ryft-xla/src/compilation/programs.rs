use std::borrow::Cow;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CallOperation, DeviceMesh, ExternalReferenceBinding, Memory, ProgramError, Sharding, Type as CoreType,
    TypeRefinements, Typed, TypedProgram,
};
use ryft_kernels::KernelExecutionKey;
use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, ExecutableCompilationOptions};
use ryft_pjrt::{ExecutionFence, LoadedExecutable};

use crate::arrays::metadata::OutputArrayMetadata;
use crate::arrays::retained::SessionConstant;
use crate::compilation::CompilationError;
use crate::compilation::analysis::CompilationAnalysis;
use crate::compilation::keys::canonical_boundary_types;
use crate::compilation::options::FeedbackDirectedProfile;
use crate::compilation::profiling::{ProfileGuidedOptimizationOptions, ProfileGuidedProgram};
use crate::execution::{ExecutionMetadata, validate_input_reduction};
use crate::lowering::programs::{BoundaryMapping, MlirProgram};
use crate::sessions::targets::TargetIdentity;
use crate::{Array, Error, KernelRuntime, RetainedArray, RuntimeRequirement, Session, Target, Type};

/// StableHLO lowering and metadata of the call boundary produced before PJRT compilation. A [`Session`] lowers a
/// staged program into this artifact with its effective compilation options and the mapping between logical values and
/// executable slots. PJRT compilation produces a [`CompiledProgram`] retaining the same invocation contract. Native
/// compilation and remote eager dispatch share this artifact. A program that is lowered for a device of another
/// process, whose kind the local target does not know, has no target identity, so this process can only describe its
/// outputs and cannot compile it. Through [`TypedProgram`], this flat artifact exposes its input types, which start
/// with its captures as that trait specifies, and its public output types. Typed function handles in
/// [`functions`](crate::compilation::functions) also retain the Rust input and output container structures. Hidden
/// final reference states remain in the internal metadata but are excluded from the public output types.
#[derive(Clone, Debug)]
pub struct LoweredProgram {
    /// [`MlirProgram`] that lowering produced, shared by cloned handles of this program.
    program: Arc<MlirProgram>,

    /// Invocation contract prior to native compilation.
    invocation_metadata: InvocationMetadata,

    /// Binding for each session constant of the program in hidden input order, following the staged capture table.
    session_constants: Arc<[SessionConstantBinding]>,

    /// Identity of the target and of the compiler that this program was lowered for, or [`None`] for a program that
    /// is lowered for a device of another process.
    target_identity: Option<Arc<TargetIdentity>>,

    /// Profile-guided optimization policy of the options of the staged program that this program was lowered from,
    /// if any. Refer to [`Self::profile_guided_optimization`] for more information.
    profile_guided_optimization: Option<ProfileGuidedOptimizationOptions>,
}

impl LoweredProgram {
    /// Combines the MLIR `program` that lowering produced with its invocation contract and with the bindings of its
    /// session constants to the arrays that execution passes as captures. The result has no target identity until
    /// [`Self::with_target_identity`] adds one, and no profile-guided optimization policy until
    /// [`Self::with_profile_guided_optimization`] adds one.
    #[inline]
    pub(crate) fn new(
        program: MlirProgram,
        invocation_metadata: InvocationMetadata,
        session_constants: Arc<[SessionConstantBinding]>,
    ) -> Self {
        Self {
            program: Arc::new(program),
            invocation_metadata,
            session_constants,
            target_identity: None,
            profile_guided_optimization: None,
        }
    }

    /// Returns this lowering with an opaque feedback-directed profile installed in its exact PJRT compilation options.
    /// The StableHLO and runtime signature are unchanged. Because canonical compilation identity includes the complete
    /// PJRT options, the returned lowering receives a distinct in-memory, persistent, and distributed cache key from
    /// the baseline executable.
    pub fn with_feedback_directed_profile(mut self, profile: FeedbackDirectedProfile) -> Self {
        self.invocation_metadata
            .pjrt_compilation_options
            .executable_build_options
            .get_or_insert_with(ExecutableCompilationOptions::default)
            .fdo_profile = profile.bytes().to_vec();
        self.invocation_metadata.pjrt_compilation_options.profile_version = profile.version();
        self
    }

    /// Returns this program with `options` as its profile-guided optimization policy, which leaves its cache key
    /// unchanged. Refer to [`Self::profile_guided_optimization`] for more information.
    pub(crate) fn with_profile_guided_optimization(
        mut self,
        options: Option<ProfileGuidedOptimizationOptions>,
    ) -> Self {
        self.profile_guided_optimization = options;
        self
    }

    /// Returns this program with the identity of `target` and of this build and process, which compiling this program
    /// and reusing its executable need.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError::UnknownTargetDevice`] when `target` does not know a device of the mesh of this
    /// program.
    pub fn with_target_identity(mut self, target: &Target) -> Result<Self, Error> {
        self.target_identity = Some(Arc::new(TargetIdentity::new(target, self.invocation_metadata.mesh())?));
        Ok(self)
    }

    /// Returns the rendered StableHLO and Shardy module for the underlying [`MlirProgram`].
    #[inline]
    pub fn stable_hlo(&self) -> &str {
        self.program.stable_hlo()
    }

    /// Returns the SHA-256 digest of the textual module without debug information, which is the digest of
    /// [`Self::stable_hlo`] itself unless the program has provenance. Locations only feed the metadata of the compiled
    /// executable, not its code, so the persistent compilation key uses this digest, and a persistent hit keeps the
    /// locations of the lowering that first wrote it.
    #[inline]
    pub(super) fn digest(&self) -> &[u8; 32] {
        self.program.digest()
    }

    /// Returns, for each public input, whether lowering ignored its requested donation, or an empty slice when no
    /// public input was donated. Both an explicit alias and a buffer offered to XLA for compiler-chosen sharding or
    /// layout count as usable. Refer to [`MlirProgram::unusable_donations`] for eligibility and to
    /// [`CompilationOptions::with_keep_unused`](crate::CompilationOptions::with_keep_unused) for how unused inputs
    /// retain an executable slot.
    #[inline]
    pub fn unusable_donations(&self) -> &[bool] {
        self.program.unusable_donations()
    }

    /// Returns the [`InvocationMetadata`] of this [`LoweredProgram`], including the public output types, runtime
    /// requirements, target mesh, compilation options, and public input donation flags.
    #[inline]
    pub fn invocation(&self) -> &InvocationMetadata {
        &self.invocation_metadata
    }

    /// Returns the sharding with which the executable receives each public input, in logical order, including the
    /// placement over auto mesh axes that input types never record (e.g., that of an input sharding override). An input
    /// that the executable never reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero
    /// data type) has the sharding of its declared type, or replication when its type records none.
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        let invocation = self.invocation();
        invocation.logical_input_shardings().split_off(invocation.capture_count())
    }

    /// Returns the placement of each public output over all mesh axes, including the auto mesh axes that output types
    /// never record, or [`None`] for an output whose placement over auto mesh axes the compiler chooses. The compiled
    /// program reports the placement that the compiler chose for such an output (refer to
    /// [`CompiledProgram::output_shardings`]).
    pub fn output_shardings(&self) -> Vec<Option<Sharding>> {
        let invocation = self.invocation();
        invocation.logical_output_shardings()[..invocation.output_count()]
            .iter()
            .zip(invocation.logical_open_outputs().unwrap())
            .map(|(sharding, is_open)| (!is_open).then(|| sharding.clone()))
            .collect()
    }

    /// Returns the bindings of the session constants after the staged capture table, in hidden input order.
    #[inline]
    pub(crate) fn session_constants(&self) -> &[SessionConstantBinding] {
        &self.session_constants
    }

    /// Returns the identity of the target and of the compiler that this program was lowered for, or [`None`]
    /// for a program that is lowered for a device of another process.
    #[inline]
    pub(crate) fn target_identity(&self) -> Option<&TargetIdentity> {
        self.target_identity.as_deref()
    }

    /// Returns whether the PJRT compilation options of this lowering carry a feedback-directed profile.
    /// Refer to [`Self::with_feedback_directed_profile`] for more information.
    #[inline]
    pub(crate) fn has_feedback_directed_profile(&self) -> bool {
        self.invocation_metadata.has_feedback_directed_profile()
    }

    /// Returns the policy with which the session that compiles this program for a function gives the compiled program
    /// its own profiling and recompilation lifecycle, if any. Lowering copies it from the options of the staged
    /// program. It is not part of the PJRT compilation options, so it is not part of any cache key. Refer to
    /// [`CompilationOptions::with_profile_guided_optimization`](crate::CompilationOptions) for more information.
    #[inline]
    pub fn profile_guided_optimization(&self) -> Option<ProfileGuidedOptimizationOptions> {
        self.profile_guided_optimization
    }

    /// Returns the identity of the target and of the compiler that this program was lowered for, which compiling it
    /// and reusing or restoring its executable need.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] for a program that is lowered for a device of another process,
    /// which has no target identity, so this process cannot compile it.
    pub(super) fn required_identity(&self) -> Result<&TargetIdentity, Error> {
        self.target_identity().ok_or_else(|| {
            ProgramError::UnsupportedOperation {
                message: "a program lowered for a device of another process has no target identity, so this process \
                          cannot compile it"
                    .to_string(),
            }
            .into()
        })
    }
}

impl TypedProgram for LoweredProgram {
    type Type = Type;

    #[inline]
    fn input_count(&self) -> usize {
        self.invocation().logical_input_types().len()
    }

    #[inline]
    fn input_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.invocation().logical_input_types().iter().cloned().map(Into::into).collect())
    }

    #[inline]
    fn output_count(&self) -> usize {
        self.invocation().output_count()
    }

    #[inline]
    fn output_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.invocation().output_types().iter().cloned().map(Into::into).collect())
    }
}

/// Loaded PJRT executable plus the metadata required to invoke it safely. Compilation retains the [`LoweredProgram`]'s
/// input and output types, captures, reference bindings, and executable boundary mapping alongside reusable execution
/// metadata. Through [`TypedProgram`], this flat artifact exposes its input types, which start with its captures as
/// that trait specifies, and its public output types, which exclude the hidden final reference states. Typed function
/// handles in [`functions`](crate::compilation::functions) retain the Rust container structures separately. Reused and
/// replacement executables must preserve the complete invocation contract before execution. The invoking [`Session`]
/// validates inputs, resolves placement and runtime resources, materializes bounded dynamic inputs, and reconstructs
/// logical outputs. Ordinary calls carry completion through their outputs. Calls that bind external references
/// coordinate them through [`ryft_core::Execution`], publishing mutations only after submission and tracking
/// completion of the whole invocation.
#[derive(Clone)]
pub struct CompiledProgram {
    /// Loaded PJRT executable, shared by cloned program handles.
    executable: Arc<LoadedExecutable<'static>>,

    /// Invocation contract with output shardings resolved by the executable.
    invocation_metadata: InvocationMetadata,

    /// Logical output types with the layouts chosen for this executable, including hidden outputs. This is present
    /// only if the executable output requested an automatic layout.
    resolved_logical_output_types: Option<Arc<[ArrayType]>>,

    /// Identity of the target and of the compiler that this program was compiled for.
    target_identity: Arc<TargetIdentity>,

    /// Wall-clock duration of the PJRT compilation request, if retained by the artifact.
    compilation_duration: Option<Duration>,

    /// Shared lazy compilation analysis result, retaining both successful queries and their original failures.
    compilation_analysis: Arc<OnceLock<Result<CompilationAnalysis, Error>>>,

    /// Execution metadata that does not depend on runtime values, computed once when the program is compiled
    /// or loaded.
    execution_metadata: Arc<ExecutionMetadata>,

    /// Profiling and recompilation lifecycle that executions of this handle follow, if any. Refer to
    /// [`Self::profile_guidance`] for more information.
    profile_guidance: Option<ProfileGuidedProgram>,
}

impl CompiledProgram {
    /// Creates a [`CompiledProgram`] for `program` from the `executable` that the backend compiled for it. The
    /// invocation contract is shared with `program`.
    ///
    /// # Parameters
    ///
    ///   - `program`: Lowered program that `executable` was compiled from.
    ///   - `executable`: Loaded PJRT executable.
    ///   - `logical_output_shardings`: Resolved sharding of each logical output, including the placements that the
    ///     compiler chose.
    ///   - `compilation_duration`: Time that the backend compilation took.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] when `program` has no target identity. Errors from reading
    /// or validating the executable's boundary are propagated.
    pub(super) fn new(
        program: &LoweredProgram,
        executable: LoadedExecutable<'static>,
        logical_output_shardings: Arc<[Sharding]>,
        compilation_duration: Duration,
    ) -> Result<Self, Error> {
        program.required_identity()?;
        Self::from_loaded_executable(
            executable,
            InvocationMetadata { logical_output_shardings, logical_open_outputs: None, ..program.invocation().clone() },
            Arc::clone(program.target_identity.as_ref().unwrap()),
            Some(compilation_duration),
        )
    }

    /// Builds the execution metadata for a freshly compiled or restored executable and resolves the requested output
    /// layouts from its physical ABI. The invocation retains the declared types for serialization and cache matching.
    pub(super) fn from_loaded_executable(
        executable: LoadedExecutable<'static>,
        invocation_metadata: InvocationMetadata,
        target_identity: Arc<TargetIdentity>,
        compilation_duration: Option<Duration>,
    ) -> Result<Self, Error> {
        let (execution_metadata, resolved_logical_output_types) =
            ExecutionMetadata::new(&executable, &invocation_metadata)?;
        Ok(Self {
            executable: Arc::new(executable),
            invocation_metadata,
            resolved_logical_output_types,
            target_identity,
            compilation_duration,
            compilation_analysis: Arc::new(OnceLock::new()),
            execution_metadata: Arc::new(execution_metadata),
            profile_guidance: None,
        })
    }

    /// Reuses the native executable with the requesting lowering's boundary and output assignment. Dimension identities
    /// can differ across lowerings of the same executable, and output assignment belongs to each request. When both
    /// already agree, returns the same shared program.
    pub(super) fn rebound_to(mut program: Arc<Self>, lowered: &LoweredProgram) -> Arc<Self> {
        let lowered = lowered.invocation();
        let compiled = &program.invocation_metadata;
        let same_inputs = Arc::ptr_eq(&compiled.logical_input_types, &lowered.logical_input_types)
            || compiled.logical_input_types == lowered.logical_input_types;
        let same_outputs = Arc::ptr_eq(&compiled.logical_output_types, &lowered.logical_output_types)
            || compiled.logical_output_types == lowered.logical_output_types;
        if !same_inputs || !same_outputs || compiled.output_device_assignment != lowered.output_device_assignment {
            let program = Arc::make_mut(&mut program);
            if !same_outputs && let Some(resolved) = &mut program.resolved_logical_output_types {
                // Keep the executable's layouts, but return dimensions belonging to this lowering.
                *resolved = lowered
                    .logical_output_types
                    .iter()
                    .zip(resolved.iter())
                    .map(|(declared, actual)| declared.clone().with_layout(actual.layout().cloned()))
                    .collect();
            }
            let compiled = &mut program.invocation_metadata;
            compiled.logical_input_types = Arc::clone(&lowered.logical_input_types);
            compiled.logical_output_types = Arc::clone(&lowered.logical_output_types);
            compiled.reference_states = Arc::clone(&lowered.reference_states);
            compiled.boundary_mapping = lowered.boundary_mapping.clone();
            compiled.output_device_assignment = lowered.output_device_assignment;
        }
        program
    }

    /// Returns this program with `platform_index` as the index of the target platform that executes it, which an
    /// executable of a module lowered for several platforms takes as its last input. Executions of such a program
    /// without an index fail. The index is uploaded once through the PJRT client of `session`, which must own the
    /// executable.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError::IncompatibleExecutable`] when the executable takes no platform index, or when the
    /// execution metadata of this program is shared with a clone of it, and the PJRT errors of uploading the index.
    pub(crate) fn with_platform_index(mut self, session: &Session, platform_index: i32) -> Result<Self, Error> {
        if self.invocation_metadata.boundary_mapping.platform_index_input_index().is_none() {
            return Err(CompilationError::IncompatibleExecutable {
                reason: "the executable takes no platform index".to_string(),
            }
            .into());
        }
        let metadata =
            Arc::into_inner(self.execution_metadata).ok_or_else(|| CompilationError::IncompatibleExecutable {
                reason: "the execution metadata of a shared compiled program cannot take a platform index".to_string(),
            })?;
        self.execution_metadata = Arc::new(metadata.with_platform_index(session.client(), platform_index)?);
        Ok(self)
    }

    /// Returns a handle of this program whose executions follow `profile_guidance`, which must be the lifecycle of
    /// this program, so that it is the baseline that the lifecycle profiles. Refer to [`Self::profile_guidance`] for
    /// more information.
    pub(crate) fn with_profile_guidance(mut self, profile_guidance: ProfileGuidedProgram) -> Self {
        self.profile_guidance = Some(profile_guidance);
        self
    }

    /// Returns the loaded PJRT executable.
    #[inline]
    pub fn executable(&self) -> &LoadedExecutable<'static> {
        &self.executable
    }

    /// Returns the [`InvocationMetadata`] of this [`CompiledProgram`], including its declared output types
    /// and the shardings chosen by the executable. Use [`Self::output_types`] for output types with resolved layouts.
    #[inline]
    pub fn invocation(&self) -> &InvocationMetadata {
        &self.invocation_metadata
    }

    /// Returns the effective types of the flattened public inputs, including unread and bufferless inputs.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.invocation_metadata.logical_input_types()[self.invocation_metadata.capture_count()..]
    }

    /// Returns the types of the flattened public outputs, including erased zero-space leaves. Each output that
    /// requested an automatic layout and has an executable buffer records the layout selected for that buffer.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        &self.logical_output_types()[..self.invocation_metadata.output_count()]
    }

    /// Returns the resolved logical output types, including hidden final reference states.
    #[inline]
    pub(crate) fn logical_output_types(&self) -> &[ArrayType] {
        self.resolved_logical_output_types
            .as_deref()
            .unwrap_or_else(|| self.invocation_metadata.logical_output_types())
    }

    /// Returns the sharding with which the executable receives each public input, in logical order, including the
    /// placement over auto mesh axes that input types never record (e.g., that of an input sharding override). An input
    /// that the executable never reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero
    /// data type) has the sharding of its declared type, or replication when its type records none.
    #[inline]
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.invocation_metadata
            .logical_input_shardings()
            .split_off(self.invocation_metadata.capture_count())
    }

    /// Returns the placement of each public output over all mesh axes, including the auto mesh axes that output types
    /// never record and the placements that the compiler chose for the outputs that lowering left open. The hidden
    /// final reference states are excluded.
    #[inline]
    pub fn output_shardings(&self) -> &[Sharding] {
        &self.invocation_metadata.logical_output_shardings()[..self.invocation_metadata.output_count()]
    }

    /// Returns the identity of the target and of the compiler that this program was compiled for.
    #[inline]
    pub(crate) fn target_identity(&self) -> &TargetIdentity {
        &self.target_identity
    }

    /// Returns the wall-clock duration of the PJRT compilation request, if retained by the artifact.
    #[inline]
    pub fn compilation_duration(&self) -> Option<Duration> {
        self.compilation_duration
    }

    /// Returns the shared lazy analysis result, retaining both successful queries and their original failures.
    #[inline]
    pub fn compilation_analysis(&self) -> &Arc<OnceLock<Result<CompilationAnalysis, Error>>> {
        &self.compilation_analysis
    }

    /// Returns the execution metadata that was derived once when this program was compiled or loaded.
    #[inline]
    pub(crate) fn execution_metadata(&self) -> &ExecutionMetadata {
        &self.execution_metadata
    }

    /// Returns the profiling and recompilation lifecycle that executions of this handle follow, if any. Only the
    /// [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute) of the session follows it, by executing
    /// the program that the lifecycle selects (i.e., the executable of this handle while it is the baseline, and the
    /// one that was recompiled with the aggregated profile afterwards) in place of the executable of this handle. Every
    /// other description and execution of this handle is of its own executable. The lifecycle executes and recompiles
    /// through the session handle that created it, whichever handle is asked to execute this one. Only the handles that
    /// the session compiles for a lowering with a policy and the handle inside a
    /// [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided) carry a lifecycle.
    /// The programs in the compilation cache and the ones that a lifecycle executes never do.
    #[inline]
    pub(crate) fn profile_guidance(&self) -> Option<&ProfileGuidedProgram> {
        self.profile_guidance.as_ref()
    }

    /// Returns the backend's optimized program.
    #[inline]
    pub fn optimized(&self) -> Result<OptimizedProgram, Error> {
        Ok(OptimizedProgram::new(self.executable.executable()?.optimized_program()?))
    }

    /// Returns whether this executable requires a stateful reference invocation boundary.
    #[inline]
    pub(crate) fn requires_stateful_call(&self) -> bool {
        !self.invocation_metadata.reference_states.is_empty()
    }

    /// Returns whether this compiled program's PJRT compilation options carry a feedback-directed profile.
    #[inline]
    pub(crate) fn has_feedback_directed_profile(&self) -> bool {
        self.invocation_metadata.has_feedback_directed_profile()
    }

    /// Validates the count and types of the public `outputs`, including their shardings.
    pub(crate) fn validate_output_types(&self, outputs: &[Array]) -> Result<(), Error> {
        let declared = self.output_types();
        check_count!("output", outputs, declared.len(), ProgramError);
        for (declared, actual) in declared.iter().zip(outputs.iter().map(Typed::r#type)) {
            if declared != actual.as_ref() && !declared.is_refined_by(actual.as_ref()) {
                return Err(ProgramError::InvalidArgument {
                    message: format!("runtime output type `{actual}` does not refine declared type `{declared}`"),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Validates the reconstructed `outputs` against runtime input refinements. `declared_output_types` supplies the
    /// corresponding public or full logical output types. Dimension identities come from the full signature in either
    /// case.
    pub(crate) fn validate_output_refinements(
        &self,
        input_refinements: &<ArrayType as CoreType>::Refinements,
        declared_output_types: &[ArrayType],
        outputs: &[Array],
    ) -> Result<(), Error> {
        let mut closed_identities = Vec::new();
        for (_, identity) in self
            .invocation()
            .logical_input_types()
            .iter()
            .chain(self.logical_output_types().iter())
            .flat_map(CoreType::identities)
        {
            if !closed_identities.contains(identity) {
                closed_identities.push(identity.clone());
            }
        }

        input_refinements
            .validate_refinement(
                declared_output_types.iter(),
                outputs.iter().map(|output| output.r#type().into_owned()),
                closed_identities.as_slice(),
            )
            .map_err(ProgramError::from)
            .map_err(Into::into)
    }

    /// Returns whether this executable has no captures, needs no stateful call, and has a public boundary that matches
    /// `inputs` and `outputs`. It is checked before an independently loaded executable is exposed.
    pub(crate) fn matches_stateless_signature(&self, inputs: &[ArrayType], outputs: &[ArrayType]) -> bool {
        // An independently loaded executable recreates its dimension variables, and `ArrayType` equality compares
        // their identities, so boundaries that are not equal are compared through their canonical encoding.
        let input_types = self.invocation_metadata.logical_input_types.as_ref();
        let output_types = self.invocation_metadata.output_types();
        self.invocation_metadata.capture_count == 0
            && !self.requires_stateful_call()
            && ((input_types == inputs && output_types == outputs)
                || canonical_boundary_types(input_types, output_types) == canonical_boundary_types(inputs, outputs))
    }
}

impl TypedProgram for CompiledProgram {
    // The inputs start with the captures, as the trait specifies. The outputs are the public ones, which exclude the
    // hidden final state output suffix appended by reference discharge, like the inherent `output_types` function.

    type Type = Type;

    fn input_count(&self) -> usize {
        self.invocation_metadata.logical_input_types.len()
    }

    fn input_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.invocation_metadata.logical_input_types.iter().cloned().map(Into::into).collect())
    }

    fn output_count(&self) -> usize {
        self.invocation_metadata.output_count
    }

    fn output_types(&self) -> Cow<'_, [Type]> {
        Cow::Owned(self.output_types().iter().cloned().map(Into::into).collect())
    }
}

/// Format of the optimized program bytes reported by a PJRT executable.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OptimizedProgramFormat {
    /// MLIR bytecode.
    Mlir,

    /// Serialized XLA `HloModuleProto`.
    Hlo,

    /// Serialized XLA `HloModuleProtoWithConfig`.
    HloWithConfig,
}

/// Optimized compiler program returned on explicit inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizedProgram {
    /// Encoding of the optimized program bytes.
    format: OptimizedProgramFormat,

    /// Optimized program bytes owned by the backend.
    bytes: Vec<u8>,
}

impl OptimizedProgram {
    /// Creates an [`OptimizedProgram`] from the program that a PJRT executable reports as its optimized form.
    pub(crate) fn new(program: ryft_pjrt::Program) -> Self {
        match program {
            ryft_pjrt::Program::Mlir { bytecode } => Self { format: OptimizedProgramFormat::Mlir, bytes: bytecode },
            ryft_pjrt::Program::Hlo { proto } => Self { format: OptimizedProgramFormat::Hlo, bytes: proto },
            ryft_pjrt::Program::HloWithConfig { proto } => {
                Self { format: OptimizedProgramFormat::HloWithConfig, bytes: proto }
            }
        }
    }

    /// Returns the format of the optimized program bytes.
    #[inline]
    pub fn format(&self) -> OptimizedProgramFormat {
        self.format
    }

    /// Returns the optimized program bytes owned by the backend.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Owned invocation contract shared by lowered and compiled artifacts. The logical boundary of a program is larger than
/// its public one. Its logical inputs are the captures followed by the public inputs, and its logical outputs are the
/// public outputs followed by the hidden final reference states. A bare name in this contract (e.g.,
/// [`Self::output_types`] or [`Self::donation_flags`]) covers only the public part, a name that starts with `logical_`
/// covers the whole logical boundary, and a name that starts with `executable_` follows the order of the executable.
/// A compiled artifact can also be loaded independently of its source, so StableHLO text and live constant bindings
/// belong only to the lowering.
#[derive(Clone, Debug)]
pub struct InvocationMetadata {
    /// Effective PJRT compilation options, including the Single Program Multiple Data (SPMD) partition count.
    pjrt_compilation_options: PjrtCompilationOptions,

    /// Concrete mesh against which the module was lowered.
    mesh: DeviceMesh,

    /// Effective types of all logical inputs, with the captures first and the public inputs after them.
    logical_input_types: Arc<[ArrayType]>,

    /// Effective types of all logical outputs after applying output sharding overrides, with the public outputs first
    /// and the hidden final reference states after them.
    logical_output_types: Arc<[ArrayType]>,

    /// Runtime placement of every logical output over all mesh axes, including the auto mesh axes that output types
    /// never record. It also covers the hidden final reference states after the public outputs. The placement of an
    /// output flagged in [`Self::logical_open_outputs`] is only the placement that its type records. Compilation
    /// resolves its placement over auto mesh axes from the executable.
    logical_output_shardings: Arc<[Sharding]>,

    /// Whether lowering left each logical output open over auto mesh axes, so that the compiler chooses its placement
    /// over them, as JAX does for outputs without `out_shardings`. Compiled programs have `None` here.
    logical_open_outputs: Option<Arc<[bool]>>,

    /// Whether executions commit each logical output to its devices whatever the commitment of their inputs (refer to
    /// [`Self::logical_committed_outputs`]).
    logical_committed_outputs: Arc<[bool]>,

    /// Number of leading logical inputs supplied by the staged capture table and [`LoweredProgram::session_constants`].
    capture_count: usize,

    /// Number of leading logical outputs exposed through the structured public function output.
    output_count: usize,

    /// Binding recipes for external reference states in canonical source order. Flat input positions are derived from
    /// each binding's source and [`Self::capture_count`].
    reference_states: Arc<[ExternalReferenceBinding]>,

    /// Mapping from the logical boundary to the executable boundary shared by StableHLO and PJRT.
    boundary_mapping: BoundaryMapping,

    /// Canonical runtime contracts resolved against the invoking session.
    runtime_requirements: Arc<[RuntimeRequirement]>,

    /// Private providers in identifier order. Decoding an invocation never reconstructs them from its requirements.
    kernel_runtimes: Vec<KernelRuntime>,

    /// Donation declaration of each public input. Captures are never donatable.
    donation_flags: Arc<[bool]>,

    /// Whether the executable chooses the layout of each public input, or empty for no requests.
    automatic_input_layouts: Arc<[bool]>,

    /// Whether the runtime type of each public output exposes the layout chosen by the executable,
    /// or empty for no requests.
    automatic_output_layouts: Arc<[bool]>,

    /// Effective sharding expected for each executable array input, in executable order, with the materialized
    /// captures first.
    executable_input_shardings: Arc<[Sharding]>,

    /// Whether this invocation takes output assignment from the caller or names its devices explicitly.
    output_device_assignment: OutputDeviceAssignment,

    /// Execution key of the devices for which the selected kernels were compiled. Lowering records it only when the
    /// module embeds a kernel (i.e., a custom call that carries the `ryft.kernel.schema` attribute). The key identifies
    /// the machine by its capabilities. Its bytes are the JSON encoding that
    /// [`KernelExecutionFacts::execution_key`](crate::kernels::KernelExecutionFacts::execution_key) produces from the
    /// live PJRT client and the devices of [`Self::mesh`]. It holds a format version, the platform name and version,
    /// the PJRT C API version, whether the plugin has the FFI extension, the attributes of the client, and the kind and
    /// attributes of each mesh device in mesh order. Each attribute is a name paired with its variant and value. For
    /// example, a kernel compiled for a mesh of one CUDA device could record the following, which is shown here with
    /// spaces and placeholders for the version and device kind:
    ///
    /// ```text
    /// [1, "cuda", "<version>", 0, 115, true, [], [["<kind>", [["compute_capability", ["string", "12.1"]]]]]]
    /// ```
    ///
    /// The execution key contributes to the compilation key. Loading a stored executable or replacing a live one
    /// requires an exact match. When this key is present, each execution validates the kernel participants of the mesh
    /// before submission and export rejects the program.
    kernel_execution_key: Option<KernelExecutionKey>,

    /// Whether the module embeds a call of a [`PeerKernelBinding`](crate::PeerKernelBinding), whose devices access the
    /// buffers of each other directly. Each execution then copies inputs that share a buffer with an earlier input.
    has_native_peer_call: bool,
}

impl InvocationMetadata {
    /// Creates a new [`InvocationMetadata`] instance.
    ///
    /// # Parameters
    ///
    ///   - `pjrt_compilation_options`: Exact options that PJRT compiles the module with.
    ///   - `mesh`: Device mesh that the program is compiled for and executes on.
    ///   - `logical_input_types`: Effective flat input types, starting with the lowered captures.
    ///   - `logical_output_types`: Flat output types, including the hidden final reference states.
    ///   - `logical_output_shardings`: Runtime placement of each output.
    ///   - `logical_open_outputs`: Whether the compiler chooses the placement of each output over auto mesh axes, for a
    ///     lowering, or [`None`] for a compiled program, whose output shardings are resolved.
    ///   - `logical_committed_outputs`: Whether executions commit each output whatever the commitment of their inputs.
    ///   - `capture_count`: Number of leading inputs that are lowered captures.
    ///   - `output_count`: Number of public outputs.
    ///   - `reference_states`: External reference states of the program.
    ///   - `boundary_mapping`: Mapping between the logical boundary and the executable's input and output slots.
    ///   - `runtime_requirements`: Runtime contracts that executions of the program need.
    ///   - `donation_flags`: Donation declaration of each public input.
    ///   - `executable_input_shardings`: Sharding that each executable array input must have at the call boundary.
    ///   - `output_device_assignment`: Whether this invocation takes output assignment from the caller.
    ///   - `kernel_execution_key`: Execution key for the mesh when the module embeds kernels.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn new(
        pjrt_compilation_options: PjrtCompilationOptions,
        mesh: DeviceMesh,
        logical_input_types: Arc<[ArrayType]>,
        logical_output_types: Arc<[ArrayType]>,
        logical_output_shardings: Arc<[Sharding]>,
        logical_open_outputs: Option<Arc<[bool]>>,
        logical_committed_outputs: Arc<[bool]>,
        capture_count: usize,
        output_count: usize,
        reference_states: Arc<[ExternalReferenceBinding]>,
        boundary_mapping: BoundaryMapping,
        runtime_requirements: Arc<[RuntimeRequirement]>,
        donation_flags: Arc<[bool]>,
        executable_input_shardings: Arc<[Sharding]>,
        output_device_assignment: OutputDeviceAssignment,
        kernel_execution_key: Option<KernelExecutionKey>,
    ) -> Self {
        Self {
            pjrt_compilation_options,
            mesh,
            logical_input_types,
            logical_output_types,
            logical_output_shardings,
            logical_open_outputs,
            logical_committed_outputs,
            capture_count,
            output_count,
            reference_states,
            boundary_mapping,
            runtime_requirements,
            kernel_runtimes: Vec::new(),
            donation_flags,
            automatic_input_layouts: Arc::default(),
            automatic_output_layouts: Arc::default(),
            executable_input_shardings,
            output_device_assignment,
            kernel_execution_key,
            has_native_peer_call: false,
        }
    }

    /// Records whether the module embeds a native peer call.
    pub(crate) fn with_native_peer_call(mut self, has_native_peer_call: bool) -> Self {
        self.has_native_peer_call = has_native_peer_call;
        self
    }

    /// Carries locally selected runtimes through compilation without changing the portable contract.
    pub(crate) fn with_kernel_runtimes(mut self, runtimes: Vec<KernelRuntime>) -> Self {
        self.kernel_runtimes = runtimes;
        self
    }

    /// Records validated automatic layout requests in flat public boundary order.
    pub(crate) fn with_automatic_layouts(mut self, inputs: Arc<[bool]>, outputs: Arc<[bool]>) -> Self {
        self.automatic_input_layouts = if inputs.contains(&true) { inputs } else { Arc::default() };
        self.automatic_output_layouts = if outputs.contains(&true) { outputs } else { Arc::default() };
        self
    }

    /// Returns the effective PJRT compilation options of the program.
    #[inline]
    pub fn pjrt_compilation_options(&self) -> &PjrtCompilationOptions {
        &self.pjrt_compilation_options
    }

    /// Returns whether the PJRT compilation options of this invocation carry a feedback-directed profile.
    #[inline]
    pub(crate) fn has_feedback_directed_profile(&self) -> bool {
        self.pjrt_compilation_options
            .executable_build_options
            .as_ref()
            .is_some_and(|build_options| !build_options.fdo_profile.is_empty())
    }

    /// Returns the device mesh that the program is compiled for and executes on.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Returns the declared types of the flattened public outputs, including leaves of zero size erased from the
    /// executable ABI and excluding the hidden final state outputs appended by reference discharge. After compilation,
    /// [`CompiledProgram::output_types`] reports the layouts the executable chose for automatic layout requests.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        &self.logical_output_types[..self.output_count]
    }

    /// Returns the effective types of all logical inputs, with the captures first and the public inputs after them.
    #[inline]
    pub fn logical_input_types(&self) -> &[ArrayType] {
        &self.logical_input_types
    }

    /// Returns the types of the flattened logical outputs of the program, which are the public outputs from
    /// [`Self::output_types`] followed by the hidden final state outputs appended by reference discharge.
    #[inline]
    pub fn logical_output_types(&self) -> &[ArrayType] {
        &self.logical_output_types
    }

    /// Returns the runtime placement of every logical output over all mesh axes, including the auto mesh axes that
    /// output types never record. It also covers the hidden final reference states after the public outputs. The
    /// placement of an output flagged in [`Self::logical_open_outputs`] is only the placement that its type records,
    /// and compilation resolves its placement over auto mesh axes from the executable.
    #[inline]
    pub fn logical_output_shardings(&self) -> &[Sharding] {
        &self.logical_output_shardings
    }

    /// Returns whether lowering left each program output open over auto mesh axes, so that the compiler chooses its
    /// placement over them, or [`None`] for a compiled program.
    #[inline]
    pub fn logical_open_outputs(&self) -> Option<&[bool]> {
        self.logical_open_outputs.as_deref()
    }

    /// Returns whether executions of the program commit each program output to its devices whatever the commitment of
    /// their inputs. This is the case for every public output of a lowering that requests a placement explicitly
    /// anywhere (i.e., through an input or output sharding override, or through a `place` with a target or a
    /// `constrain_sharding` in any region that it emits). It is also the case for every output, including the hidden
    /// final reference states, of a lowering for a mesh of more than one device. The arrays that a lowering captures
    /// never commit its outputs, as JAX ignores the commitment of the arrays that a `jit` function closes over.
    /// Lowerings of the same module can differ in these flags (e.g., the identity and a placement onto the memory that
    /// a device array is already in, which lowers to nothing), so they are part of the compilation key, and a cached
    /// program serves only lowerings that commit the same outputs.
    #[inline]
    pub fn logical_committed_outputs(&self) -> &[bool] {
        &self.logical_committed_outputs
    }

    /// Returns the number of leading [logical inputs](Self::logical_input_types) reserved for captures. These
    /// include values from the staged capture table followed by hidden inputs for session constants.
    #[inline]
    pub fn capture_count(&self) -> usize {
        self.capture_count
    }

    /// Returns the number of leading program outputs exposed through the structured public function output.
    #[inline]
    pub fn output_count(&self) -> usize {
        self.output_count
    }

    /// Returns the binding recipes for external reference states in canonical source order, whose final states are
    /// the hidden outputs of the executable. Flat input positions are derived from each binding's source and
    /// [`Self::capture_count`].
    #[inline]
    pub fn reference_states(&self) -> &[ExternalReferenceBinding] {
        &self.reference_states
    }

    /// Returns the mapping between the logical boundary of the program and the slots of its executable.
    #[inline]
    pub fn boundary_mapping(&self) -> &BoundaryMapping {
        &self.boundary_mapping
    }

    /// Returns the runtime contracts that the invoking session must provide before compilation or execution.
    #[inline]
    pub fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        &self.runtime_requirements
    }

    /// Returns the first private kernel runtime in [identifier order](Self::kernel_runtimes), if any.
    #[inline]
    pub fn kernel_runtime(&self) -> Option<&KernelRuntime> {
        self.kernel_runtimes.first()
    }

    /// Returns the invocation's private kernel runtimes in provider identifier order. Providers installed explicitly in
    /// the session are excluded.
    #[inline]
    pub fn kernel_runtimes(&self) -> &[KernelRuntime] {
        &self.kernel_runtimes
    }

    /// Returns the default donation flag of each public input.
    #[inline]
    pub fn donation_flags(&self) -> &[bool] {
        &self.donation_flags
    }

    /// Returns the public input flags requesting a compiler-selected layout, or an empty slice for no requests.
    #[inline]
    pub fn automatic_input_layouts(&self) -> &[bool] {
        &self.automatic_input_layouts
    }

    /// Returns the public output flags requesting a compiler-selected layout, or an empty slice for no requests.
    #[inline]
    pub fn automatic_output_layouts(&self) -> &[bool] {
        &self.automatic_output_layouts
    }

    /// Returns the effective sharding expected for each executable array input, in executable order, with the
    /// materialized captures first.
    #[inline]
    pub fn executable_input_shardings(&self) -> &[Sharding] {
        &self.executable_input_shardings
    }

    /// Returns the sharding with which the program receives each of its inputs, in logical order with captures first,
    /// including the placement over auto mesh axes that input types never record. An input that the executable never
    /// reads has [`None`], and an input that it reads without a buffer (e.g., one of the zero data type) has the
    /// sharding of its declared type, or replication when its type records none.
    pub fn logical_input_shardings(&self) -> Vec<Option<Sharding>> {
        self.boundary_mapping
            .input_mapping()
            .iter()
            .zip(self.logical_input_types.iter())
            .enumerate()
            .map(|(index, (executable_index, input_type))| {
                if self.boundary_mapping.is_unread_input(index) {
                    return None;
                }
                Some(match executable_index {
                    Some(index) => self.executable_input_shardings[*index].clone(),
                    None => CallOperation::declared_input_sharding(input_type, self.mesh.logical_mesh()),
                })
            })
            .collect()
    }

    /// Returns how an invocation assigns its output devices.
    #[inline]
    pub(crate) fn output_device_assignment(&self) -> OutputDeviceAssignment {
        self.output_device_assignment
    }

    /// Returns the [`KernelExecutionKey`] recorded during lowering, or [`None`] if the program embeds no kernels.
    /// [`KernelExecutionFacts::execution_key`](crate::kernels::KernelExecutionFacts::execution_key) identifies the
    /// platform, plugin and capabilities of each device in [`Self::mesh`] order.
    #[inline]
    pub fn kernel_execution_key(&self) -> Option<&KernelExecutionKey> {
        self.kernel_execution_key.as_ref()
    }

    /// Returns whether the module embeds a call of a [`PeerKernelBinding`](crate::PeerKernelBinding).
    #[inline]
    pub(crate) fn has_native_peer_call(&self) -> bool {
        self.has_native_peer_call
    }

    /// Returns the logical input index of each of the external `reference_states` of a program, after validating the
    /// states against the logical boundary of the program.
    ///
    /// A reference state is a [`Reference`](ryft_core::Reference) that the caller owns and that the program reads or
    /// updates (e.g., the parameters that a training step updates in place). An executable has no references, so
    /// reference discharge turns each of them into array values at the boundary of the program. The current value of
    /// the reference enters through an ordinary input. When the program updates the reference, its final value leaves
    /// through a hidden output after the public ones, and the session publishes it to the reference once the execution
    /// is submitted. Each [`ExternalReferenceBinding`] records where its reference enters the program, which is either
    /// a capture or a public input, and the logical output that holds its final value, if the program updates it.
    ///
    /// For example, consider a function that closes over a `step` reference and takes a `parameters` reference and
    /// a `batch` array. It reads `step`, updates `parameters`, and returns a `loss`. After discharge, its logical
    /// boundary and its reference states are the following:
    ///
    /// ```text
    /// logical inputs:   [step, parameters, batch]     1 capture followed by 2 public inputs
    /// logical outputs:  [loss, final_parameters]      1 public output followed by 1 hidden final state
    ///
    /// reference states: [{ source: Capture { index: 0 }, output_index: None },
    ///                    { source: Input { index: 0 }, output_index: Some(1) }]
    /// ```
    ///
    /// This function returns `[0, 1]` for it, because `step` is logical input `0` and `parameters`, which is public
    /// input `0`, follows the capture and is thus logical input `1`. An execution uses these indices to tell which of
    /// its inputs must be references rather than arrays.
    ///
    /// The states must follow strictly increasing logical input order, and the updated ones must name the hidden
    /// outputs (i.e., the logical outputs from `output_count` to `logical_output_count`) exactly once and in order.
    /// The input of each state must also have a type that the stateful ABI of the executable supports, which the errors
    /// below list. Lowering admits reference states by these rules, and loading a persisted executable checks them
    /// again, because executions trust them.
    ///
    /// # Parameters
    ///
    ///   - `reference_states`: External reference states of the program.
    ///   - `logical_input_types`: Effective logical input types of the program, starting with its lowered captures.
    ///   - `capture_count`: Number of leading inputs that are lowered captures.
    ///   - `output_count`: Number of public outputs.
    ///   - `logical_output_count`: Number of outputs, including the hidden final reference states.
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
        logical_input_types: &[ArrayType],
        capture_count: usize,
        output_count: usize,
        logical_output_count: usize,
    ) -> Result<Vec<usize>, Error> {
        if output_count > logical_output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "output count {output_count} exceeds the complete discharged output count {logical_output_count}",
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
            .eq(output_count..logical_output_count)
        {
            return Err(ProgramError::MalformedProgram(
                "hidden discharged outputs must be covered exactly once by mutated external state".to_string(),
            )
            .into());
        }

        for (state, &input_index) in reference_states.iter().zip(&input_indices) {
            let input_type = logical_input_types.get(input_index).ok_or_else(|| {
                ProgramError::MalformedProgram(format!("external state logical input {input_index} is out of range"))
            })?;

            if input_type.data_type().is_zero() {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!(
                        "external reference state at logical input {input_index} cannot use a zero-space type \
                         because it has no executable buffer",
                    ),
                }));
            }

            if input_type.memory() != Memory::Device {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!("external reference state at logical input {input_index} must use device memory"),
                }));
            }

            if input_type
                .shape()
                .dimensions()
                .iter()
                .any(|dimension| dimension.value().is_none() && dimension.upper_bound().is_none())
            {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!(
                        "external reference state at logical input {input_index} has an unbounded dynamic dimension",
                    ),
                }));
            }

            if input_type.static_shape().is_none() && state.output_index().is_some() {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!(
                        "mutated bounded dynamic external state input {input_index} is unsupported because backend \
                         alias compatibility has not been verified",
                    ),
                }));
            }
        }

        Ok(input_indices)
    }

    /// Returns the first field of the invocation metadata on which the two programs disagree, if any. Output placements
    /// are compared for the outputs that neither program leaves to the compiler, because the placement of an open
    /// output is only known once the compiler has chosen it, and they are not compared when neither program is a
    /// lowering, because a compiled program does not record which of its outputs were open. Output types do not record
    /// placements along auto mesh axes, so this comparison is what distinguishes executables that place an output along
    /// different auto axes of the same size, whose buffers have the same shapes.
    pub(super) fn incompatible_field(&self, other: &Self) -> Option<&'static str> {
        // Structurally equal boundary types have equal canonical encodings, so only unequal ones pay for encoding both.
        let equal_boundary_types = self.logical_input_types == other.logical_input_types
            && self.logical_output_types == other.logical_output_types;

        if self.mesh != other.mesh {
            Some("device mesh")
        } else if !equal_boundary_types
            && canonical_boundary_types(&self.logical_input_types, &self.logical_output_types)
                != canonical_boundary_types(&other.logical_input_types, &other.logical_output_types)
        {
            Some("boundary types")
        } else if self.capture_count != other.capture_count {
            Some("capture count")
        } else if self.output_count != other.output_count {
            Some("output count")
        } else if self.reference_states != other.reference_states {
            Some("reference-state signature")
        } else if self.boundary_mapping != other.boundary_mapping {
            Some("executable signature")
        } else if self.runtime_requirements != other.runtime_requirements {
            Some("runtime requirements")
        } else if self
            .kernel_runtimes()
            .iter()
            .map(|runtime| runtime.provider().identifier())
            .ne(other.kernel_runtimes().iter().map(|runtime| runtime.provider().identifier()))
        {
            Some("kernel runtime")
        } else if self.donation_flags != other.donation_flags {
            Some("donation flags")
        } else if self.automatic_input_layouts != other.automatic_input_layouts {
            Some("automatic input layouts")
        } else if self.executable_input_shardings != other.executable_input_shardings {
            Some("input shardings")
        } else if self.automatic_output_layouts != other.automatic_output_layouts {
            Some("automatic output layouts")
        } else if (self.logical_open_outputs.is_some() || other.logical_open_outputs.is_some())
            && (self.logical_output_shardings.len() != other.logical_output_shardings.len()
                || self.logical_output_shardings.iter().zip(other.logical_output_shardings.iter()).enumerate().any(
                    |(index, (sharding, other_sharding))| {
                        sharding != other_sharding
                            && self.logical_open_outputs.as_ref().is_none_or(|open| open.get(index) != Some(&true))
                            && other.logical_open_outputs.as_ref().is_none_or(|open| open.get(index) != Some(&true))
                    },
                ))
        {
            // The two programs place an output that neither of them leaves open differently, and at least one
            // of them is a lowering.
            Some("output shardings")
        } else if self.logical_committed_outputs != other.logical_committed_outputs {
            Some("committed outputs")
        } else if self.kernel_execution_key != other.kernel_execution_key {
            Some("kernel execution key")
        } else if self.has_native_peer_call != other.has_native_peer_call {
            Some("native peer call")
        } else {
            None
        }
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

/// A hidden input that binds an original IR constant to the array supplied to the executable.
#[derive(Clone, Debug)]
pub(crate) struct SessionConstantBinding {
    /// Original constant as it appears in the IR. A retained array is kept without its storage, so that it is
    /// independent of its buffers and cached placements, and a host constant is kept whole, because exporting the
    /// program reads its host value.
    source: SessionConstant,

    /// Retained array at the placement where the executable receives this input.
    input: RetainedArray,
}

impl SessionConstantBinding {
    /// Binds `source` to the retained array `input` that supplies its executable buffers.
    #[inline]
    pub(super) fn new(source: &SessionConstant, input: RetainedArray) -> Self {
        let source = match source {
            SessionConstant::Retained(_) => source.without_storage(),
            SessionConstant::Host(_) => source.clone(),
        };
        Self { source, input }
    }

    /// Returns the original constant as it appears in the IR (refer to [`Self::new`]).
    #[inline]
    pub(crate) fn source(&self) -> &SessionConstant {
        &self.source
    }

    /// Returns the array that supplies the executable buffers.
    #[inline]
    pub(crate) fn input(&self) -> &RetainedArray {
        &self.input
    }
}

/// How an invocation resolves the ownership of its fixed execution mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OutputDeviceAssignment {
    /// The staged function names its devices, which every process shares.
    Fixed,

    /// The applying session and its inputs determine whether the execution mesh is assigned locally.
    FromCaller,
}

/// Describes how this process participates in an eager program execution.
#[derive(Clone)]
pub(crate) enum EagerDispatch {
    /// This process loads an executable and submits it to its local devices.
    Local(Arc<CompiledProgram>),

    /// This process reconstructs remote outputs of a singleton without submitting device work.
    Remote(Arc<RemoteEagerOutputs>),
}

impl EagerDispatch {
    /// Returns the outputs committed by the lowering independently of the actual inputs.
    pub(crate) fn logical_committed_outputs(&self) -> &[bool] {
        match self {
            Self::Local(program) => program.invocation().logical_committed_outputs(),
            Self::Remote(program) => &program.logical_committed_outputs,
        }
    }
}

/// Describes the outputs of a pure, statically shaped eager operation on a process that owns no device of its
/// singleton mesh. Such a process submits nothing and only reconstructs the outputs as arrays without local buffers.
pub(crate) struct RemoteEagerOutputs {
    /// Expected runtime sharding for each logical input, with `None` for unread inputs.
    logical_input_shardings: Vec<Option<Sharding>>,

    /// Number of leading inputs sourced from session constants.
    capture_count: usize,

    /// Metadata of the outputs in program output order, with no local buffer positions.
    outputs: Vec<OutputArrayMetadata>,

    /// Whether each logical output's lowering commits it independently of its inputs.
    logical_committed_outputs: Arc<[bool]>,
}

impl RemoteEagerOutputs {
    /// Builds a description using the same invocation contract that the owner compiles.
    pub(super) fn new(lowered: &LoweredProgram) -> Result<Self, Error> {
        let program = lowered.invocation();
        let boundary_mapping = &program.boundary_mapping;
        let output_types = program.output_types();
        if boundary_mapping.has_effects() || output_types.iter().any(|r#type| r#type.static_shape().is_none()) {
            return Err(ProgramError::UnsupportedOperation {
                message: "eager operations on a remote singleton require static outputs and no effects".to_string(),
            }
            .into());
        }

        // Erased zero arrays have a sharding and can carry a failed producer. Only unread inputs have no dependency.
        let logical_input_shardings = program.logical_input_shardings();
        let outputs = output_types
            .iter()
            .zip(program.logical_output_shardings.iter())
            .map(|(r#type, sharding)| {
                OutputArrayMetadata::new(r#type.clone(), Some(sharding.clone()), &program.mesh, &[])
            })
            .collect::<Result<_, _>>()?;

        Ok(Self {
            logical_input_shardings,
            capture_count: program.capture_count,
            outputs,
            logical_committed_outputs: Arc::clone(&program.logical_committed_outputs),
        })
    }

    /// Reconstructs outputs with no local buffers, preserving producer dependencies of the admitted inputs.
    pub(crate) fn reconstruct(&self, session: &Session, inputs: &[Array]) -> Result<Vec<Array>, Error> {
        debug_assert_eq!(inputs.len(), self.logical_input_shardings.len());

        let mut fences = Vec::new();
        for (index, (input, sharding)) in inputs.iter().zip(&self.logical_input_shardings).enumerate() {
            if let Some(sharding) = sharding {
                validate_input_reduction(input.sharding(), sharding, index, self.capture_count)?;
                fences.extend(input.execution_fence().cloned());
            }
        }

        let fence = ExecutionFence::join(fences);

        Ok(self
            .outputs
            .iter()
            .map(|metadata| Array::from_execution_output(session, metadata, Vec::new(), fence.clone()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    use ryft_core::{
        ArrayType, CompilationCacheDomain, CompiledFunction, DataType, Dimension, DimensionBounds, DimensionVariable,
        DiskCache, ExternalReferenceBinding, LoweredFunction, MeshAxisType, ReferenceAddUpdate, ReferenceRead,
        ReferenceSource, ReferenceType, Shape, ShardingDimension, Sin,
    };

    use crate::compilation::authentication::{CacheKey, Purpose};
    use crate::compilation::functions::{compile_statefully, stage};
    use crate::lowering::programs::BoundaryMapping;
    use crate::operations::assertions::assertion_runtime_provider;
    use crate::sessions::tests::{domain_mesh, f32_vector, two_device_mesh};
    use crate::tests::{cpu_client, device_mesh_2x2, execution_client};
    use crate::{
        Array, CompilationOptions, Error, ProfileGuidedOptimizationOptions, Session, StagedFunction,
        ordered_io_runtime_provider,
    };

    use super::*;

    impl LoweredProgram {
        /// Returns this program with `stable_hlo` in place of its lowered module, for tests that compile a module
        /// which lowering itself would never produce. The persistent compilation key uses `stable_hlo` as well.
        pub(crate) fn with_stable_hlo(mut self, stable_hlo: impl Into<String>) -> Self {
            self.program = Arc::new(Arc::unwrap_or_clone(self.program).with_stable_hlo(stable_hlo.into()));
            self
        }

        /// Returns this program with `pjrt_compilation_options` in place of its effective PJRT compilation options,
        /// for tests that force a compilation mode which lowering would not select.
        pub(crate) fn with_pjrt_compilation_options(
            mut self,
            pjrt_compilation_options: PjrtCompilationOptions,
        ) -> Self {
            self.invocation_metadata.pjrt_compilation_options = pjrt_compilation_options;
            self
        }

        /// Replaces the invocation mesh for tests that simulate process ownership without compiling on remote devices.
        pub(crate) fn with_mesh(mut self, mesh: DeviceMesh) -> Self {
            self.invocation_metadata.mesh = mesh;
            self
        }
    }

    impl CompiledProgram {
        /// Records a native peer call for tests of input preparation without a kernel compiler.
        pub(crate) fn with_native_peer_call(mut self, has_native_peer_call: bool) -> Self {
            self.invocation_metadata.has_native_peer_call = has_native_peer_call;
            self
        }

        /// Replaces the recorded execution key for tests of execution admission without a kernel compiler.
        pub(crate) fn with_kernel_execution_key(mut self, kernel_execution_key: Option<KernelExecutionKey>) -> Self {
            self.invocation_metadata.kernel_execution_key = kernel_execution_key;
            self
        }

        /// Returns this program with `mesh` in place of the mesh that it was compiled for, for tests of execution
        /// admission against a changed topology.
        pub(crate) fn with_mesh(mut self, mesh: DeviceMesh) -> Self {
            self.invocation_metadata.mesh = mesh;
            self
        }
    }

    /// Returns the invocation metadata of a program on `mesh` that has no inputs and no outputs, for tests that change
    /// one of its fields at a time.
    fn empty_invocation_metadata(mesh: DeviceMesh) -> InvocationMetadata {
        InvocationMetadata {
            pjrt_compilation_options: PjrtCompilationOptions::default(),
            mesh,
            logical_input_types: [].into(),
            logical_output_types: [].into(),
            logical_output_shardings: [].into(),
            logical_open_outputs: None,
            logical_committed_outputs: [].into(),
            capture_count: 0,
            output_count: 0,
            reference_states: [].into(),
            boundary_mapping: BoundaryMapping::new(&[], &[]),
            runtime_requirements: [].into(),
            kernel_runtimes: Vec::new(),
            donation_flags: [].into(),
            automatic_input_layouts: [].into(),
            automatic_output_layouts: [].into(),
            executable_input_shardings: [].into(),
            output_device_assignment: OutputDeviceAssignment::Fixed,
            kernel_execution_key: None,
            has_native_peer_call: false,
        }
    }

    /// Lowers `f(x, z, u) = (sin(x), x, z)` on a mesh of two devices with an auto axis `x`, whose input override splits
    /// `x` along that axis, which its type does not record, and replicates the bufferless `z` of the zero data type and
    /// the `u` that the function never reads. Returns the lowered function and the split sharding.
    fn lower_auto_axis_function(
        session: &Session,
        mesh: &DeviceMesh,
    ) -> (LoweredFunction<Session, (Type, Type, Type), (Type, Type, Type)>, Sharding) {
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_types = (
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::scalar(DataType::Zero),
            ArrayType::scalar(DataType::F32),
        );
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![
            split.clone(),
            replicated.clone(),
            replicated,
        ]);
        let staged = stage::<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType), _>(
            |(x, z, _)| (x.sin().unwrap(), x, z),
            input_types,
            options,
        )
        .unwrap()
        .into_inner();
        (staged.lower(session).unwrap(), split)
    }

    #[test]
    fn test_session_deserialize_disk_entry_private_runtime() {
        let client = cpu_client(1);
        let directory = tempdir().unwrap();
        let disk = || DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
        let session = || Session::builder().client(client).disk_cache(disk()).build().unwrap();
        let writer = session();
        let staged = stage::<ArrayType, ArrayType, _>(
            |x| x.sin().unwrap(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(domain_mesh(client, "x", 1)),
        )
        .unwrap()
        .into_inner();
        let lowered = staged.lower(&writer).unwrap();
        let ordinary = lowered.lowered_program();
        let managed = || {
            let mut program = ordinary.clone();
            // SAFETY: This CPU program has no custom calls. The providers only identify private runtimes, and neither
            // unit type can compile kernels or produce a custom call.
            program.invocation_metadata.kernel_runtimes = unsafe {
                vec![
                    KernelRuntime::new::<(), ()>(assertion_runtime_provider()),
                    KernelRuntime::new::<(), ()>(ordered_io_runtime_provider(["cpu"])),
                ]
            };
            program
        };

        let source = managed();
        let mut single = source.clone();
        single.invocation_metadata.kernel_runtimes.truncate(1);
        assert!(writer.supports_artifact_exchange(ordinary));
        assert!(!writer.supports_artifact_exchange(&source));
        assert_ne!(single.compilation_key().unwrap(), ordinary.compilation_key().unwrap());
        assert_ne!(source.compilation_key().unwrap(), single.compilation_key().unwrap());
        assert_ne!(source.persistent_compilation_key().unwrap(), single.persistent_compilation_key().unwrap());
        assert_eq!(source.invocation().incompatible_field(single.invocation()), Some("kernel runtime"));

        let compiled = writer.compilation_cache().compile(&writer, &source).unwrap();
        assert_eq!(writer.compilation_cache().statistics().compilations, 1);

        // A fresh session can recover the executable but must use its own providers.
        let reader = session();
        let request = managed();
        let restored = reader.compilation_cache().compile(&reader, &request).unwrap();
        let statistics = reader.compilation_cache().statistics();
        assert_eq!((statistics.persistent_hits, statistics.compilations), (1, 0));
        let runtimes = restored.invocation().kernel_runtimes();
        assert_eq!(runtimes.len(), 2);
        for (index, runtime) in runtimes.iter().enumerate() {
            assert!(Arc::ptr_eq(runtime.provider(), request.invocation().kernel_runtimes()[index].provider()));
            assert!(!Arc::ptr_eq(runtime.provider(), source.invocation().kernel_runtimes()[index].provider()));
        }

        // An external envelope, a valid record for another request and a modified executable must all miss.
        let bytes = writer.serialize_program(&compiled).unwrap().unwrap();
        assert!(reader.deserialize_program(&request, &bytes).unwrap().is_none());
        let cache = disk();
        let miss = |bytes: &[u8]| reader.deserialize_disk_entry(&request, &cache, bytes).unwrap().is_none();
        assert!(miss(&bytes));
        let key = CacheKey::for_test();
        let digest = Sha256::digest(ordinary.persistent_compilation_key().unwrap());
        assert!(miss(&key.seal(Purpose::Executable, &digest, &bytes)));
        let digest = Sha256::digest(request.persistent_compilation_key().unwrap());
        let mut entry = key.seal(Purpose::Executable, &digest, &bytes);
        *entry.last_mut().unwrap() ^= 1;
        assert!(miss(&entry));
    }

    #[test]
    fn test_lowered_program_with_feedback_directed_profile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, _) = lower_auto_axis_function(&session, &mesh);
        let lowered = lowered.lowered_program();
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3, 4]).with_version(7);
        let profiled = lowered.clone().with_feedback_directed_profile(profile);

        // The profile and its version are installed in the compilation options, and the module is unchanged.
        let compilation_options = profiled.invocation().pjrt_compilation_options();
        assert_eq!(compilation_options.executable_build_options.as_ref().unwrap().fdo_profile, vec![1, 2, 3, 4]);
        assert_eq!(compilation_options.profile_version, 7);
        assert_eq!(profiled.stable_hlo(), lowered.stable_hlo());
    }

    #[test]
    fn test_lowered_program_has_feedback_directed_profile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, _) = lower_auto_axis_function(&session, &mesh);
        let lowered = lowered.lowered_program();
        assert!(!lowered.has_feedback_directed_profile());
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3, 4]);
        assert!(lowered.clone().with_feedback_directed_profile(profile).has_feedback_directed_profile());
    }

    #[test]
    fn test_lowered_program_with_profile_guided_optimization() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, _) = lower_auto_axis_function(&session, &mesh);
        let lowered = lowered.lowered_program();
        assert_eq!(lowered.profile_guided_optimization(), None);

        // The policy is not part of the compilation key, so it does not change which executable the program reuses.
        let policy = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let guided = lowered.clone().with_profile_guided_optimization(Some(policy));
        assert_eq!(guided.profile_guided_optimization(), Some(policy));
        assert_eq!(guided.compilation_key().unwrap(), lowered.compilation_key().unwrap());
        assert_eq!(guided.with_profile_guided_optimization(None).profile_guided_optimization(), None);
    }

    #[test]
    fn test_lowered_program_input_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);

        // The split input keeps the placement of its override over the auto axis, the bufferless input, which has no
        // executable slot, reports the sharding of its declared type, and the input that is never read has none.
        assert_eq!(
            lowered.lowered_program().input_shardings(),
            vec![Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0)), None],
        );
    }

    #[test]
    fn test_lowered_program_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);

        // The compiler chooses the placement of `sin(x)` over the auto axis, while the output that returns `x` is
        // placed where `x` enters the executable.
        assert_eq!(
            lowered.lowered_program().output_shardings(),
            vec![None, Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0))],
        );
    }

    #[test]
    fn test_lowered_program_required_identity() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, _) = lower_auto_axis_function(&session, &mesh);
        let lowered = lowered.lowered_program();
        assert_eq!(lowered.required_identity(), Ok(&TargetIdentity::new(session.target().unwrap(), &mesh).unwrap()));

        // A program that is lowered for a device of another process has no target identity.
        let remote = LoweredProgram { target_identity: None, ..lowered.clone() };
        assert_eq!(
            remote.required_identity(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: "a program lowered for a device of another process has no target identity, so this process \
                          cannot compile it"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_compiled_program_with_platform_index_rejects_shared_metadata() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let platforms = ["cuda".to_string(), "cpu".to_string()];
        let lowered = session.lower_staged_program(staged.staged_program(), Some(&platforms)).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The index is uploaded into the execution metadata of one program, so a program whose metadata is shared with
        // a clone cannot take one.
        let shared = compiled.clone();
        assert!(matches!(
            shared.with_platform_index(&session, 1),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "the execution metadata of a shared compiled program cannot take a platform index",
        ));
    }

    #[test]
    fn test_compiled_program_with_platform_index_rejects_executables_without_platform_index() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let lowered = session.lower_staged_program(staged.staged_program(), None).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The executable of a module lowered for a single platform takes no platform index.
        assert_eq!(compiled.invocation().boundary_mapping().platform_index_input_index(), None);
        assert!(matches!(
            compiled.with_platform_index(&session, 0),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "the executable takes no platform index",
        ));
    }

    #[test]
    fn test_compiled_program_with_profile_guidance() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, _) = lower_auto_axis_function(&session, &mesh);
        let lowered = lowered.lowered_program();
        let compiled = session.compilation_cache().compile(&session, lowered).unwrap();
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let guidance =
            ProfileGuidedProgram::new(session.clone(), Arc::clone(&compiled), lowered.clone(), options).unwrap();

        // Only the handle that was given the lifecycle carries it, and clones of that handle share it.
        assert!(compiled.profile_guidance().is_none());
        let guided = compiled.as_ref().clone().with_profile_guidance(guidance);
        assert_eq!(guided.profile_guidance().map(ProfileGuidedProgram::options), Some(options));
        assert_eq!(guided.clone().profile_guidance().map(ProfileGuidedProgram::options), Some(options));
        assert!(std::ptr::eq(guided.executable(), compiled.executable()));
    }

    #[test]
    fn test_compiled_program_input_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::scalar(DataType::F32);
        let zero_type = ArrayType::scalar(DataType::Zero);
        let unread_type = ArrayType::scalar(DataType::I32);
        let capture =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 7f32.to_ne_bytes()).unwrap();
        let staged = StagedFunction::<_, (ArrayType, ArrayType)>::stage(
            |_, captures, (input, zero, _)| Ok((input + captures[0].clone(), zero)),
            vec![capture],
            (input_type.clone(), zero_type.clone(), unread_type.clone()),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let compiled = staged.into_inner().lower(&session).unwrap().compile(&session).unwrap();

        assert_eq!(compiled.program().invocation().capture_count(), 1);
        assert_eq!(compiled.program().input_types(), &[input_type, zero_type, unread_type]);
    }

    #[test]
    fn test_compiled_program_input_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);
        let compiled: CompiledFunction<Session, (Type, Type, Type), (Type, Type, Type)> =
            lowered.compile(&session).unwrap();

        // The compiled program reports the input placements of its lowering.
        assert_eq!(
            compiled.program().input_shardings(),
            vec![Some(split), Some(Sharding::replicated(mesh.logical_mesh().clone(), 0)), None],
        );
    }

    #[test]
    fn test_compiled_program_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let (lowered, split) = lower_auto_axis_function(&session, &mesh);
        let compiled: CompiledFunction<Session, (Type, Type, Type), (Type, Type, Type)> =
            lowered.compile(&session).unwrap();

        // The compiled program reports the placement that the compiler chose for the output that lowering left open.
        assert_eq!(
            compiled.program().output_shardings(),
            &[split.clone(), split, Sharding::replicated(mesh.logical_mesh().clone(), 0)],
        );

        // The hidden final state of a mutated reference is not a public output.
        let state_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))
            .unwrap();
        let stateful = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(state_type.clone())), Type::Array(state_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let program = stateful.executable().compiled_program();
        assert_eq!(program.invocation().logical_output_shardings().len(), 2);
        assert_eq!(program.output_shardings(), &program.invocation().logical_output_shardings()[..1]);
    }

    #[test]
    fn test_compiled_program_validate_output_types() {
        let compile_identity = |session: &Session, mesh: &DeviceMesh, input_type: ArrayType| {
            let staged =
                stage::<ArrayType, ArrayType, _>(|input| input, input_type, CompilationOptions::new(mesh.clone()))
                    .unwrap();
            let lowered = session.lower_staged_program(staged.staged_program(), None).unwrap();
            session.compile_program(&lowered).unwrap()
        };
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let output = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let outputs = std::slice::from_ref(&output);
        let program = compile_identity(&session, &mesh, output.r#type().into_owned());
        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(9)).unwrap());
        let bounded_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))
            .with_sharding(output.sharding().clone())
            .unwrap();
        let bounded = compile_identity(&session, &mesh, bounded_type);

        // The public result can have its declared type or refine a dynamic extent within its bound.
        assert_eq!(program.validate_output_types(outputs), Ok(()));
        assert_eq!(bounded.validate_output_types(outputs), Ok(()));

        assert_eq!(
            program.validate_output_types(&[]),
            Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }.into()),
        );
        let wrong_shape = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let rejection = |program: &CompiledProgram, output: &Array| {
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "runtime output type `{}` does not refine declared type `{}`",
                    output.r#type(),
                    program.output_types()[0],
                ),
            }))
        };
        assert_eq!(
            program.validate_output_types(std::slice::from_ref(&wrong_shape)),
            rejection(&program, &wrong_shape),
        );

        // The public result must have the declared sharding over explicit mesh axes.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let declared = ArrayType::new_static(DataType::F32, [2]).with_sharding(split).unwrap();
        let sharded = compile_identity(&session, &mesh, declared);
        let outputs = std::slice::from_ref(&replicated);
        assert_eq!(sharded.validate_output_types(outputs), rejection(&sharded, &replicated));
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
            let staged = stage::<ArrayType, ArrayType, _>(
                |input| input.clone() + input,
                input_type,
                CompilationOptions::new(mesh.clone()),
            )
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
        let (first, second, other) = (first.program(), second.program(), other.program());
        assert_ne!(first.invocation().logical_input_types(), second.invocation().logical_input_types());
        assert!(first.matches_stateless_signature(first.invocation().logical_input_types(), first.output_types()));
        assert!(first.matches_stateless_signature(second.invocation().logical_input_types(), second.output_types()));
        assert!(!first.matches_stateless_signature(other.invocation().logical_input_types(), other.output_types()));

        // A program that needs a stateful call does not match, not even against its own boundary.
        let state_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))
            .unwrap();
        let stateful = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(state_type.clone())), Type::Array(state_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let stateful = stateful.executable().compiled_program();
        assert!(
            !stateful.matches_stateless_signature(stateful.invocation().logical_input_types(), stateful.output_types())
        );
    }

    #[test]
    fn test_optimized_program() {
        let program = OptimizedProgram::new(ryft_pjrt::Program::Mlir { bytecode: vec![1, 2] });
        assert_eq!(program.format(), OptimizedProgramFormat::Mlir);
        assert_eq!(program.bytes(), &[1, 2]);
        let program = OptimizedProgram::new(ryft_pjrt::Program::Hlo { proto: vec![3] });
        assert_eq!(program.format(), OptimizedProgramFormat::Hlo);
        assert_eq!(program.bytes(), &[3]);
        let program = OptimizedProgram::new(ryft_pjrt::Program::HloWithConfig { proto: vec![4] });
        assert_eq!(program.format(), OptimizedProgramFormat::HloWithConfig);
        assert_eq!(program.bytes(), &[4]);
    }

    #[test]
    fn test_invocation_metadata_with_automatic_layouts() {
        let client = execution_client();
        let metadata = empty_invocation_metadata(domain_mesh(client, "x", 1));
        let requested = metadata.clone().with_automatic_layouts([true, false].into(), [false, true].into());
        assert_eq!(requested.automatic_input_layouts(), &[true, false]);
        assert_eq!(requested.automatic_output_layouts(), &[false, true]);

        // Flags that request no automatic layout are recorded as no flags at all, so that they compare equal to the
        // metadata of a program that never mentions automatic layouts.
        let unrequested = metadata.with_automatic_layouts([false, false].into(), [false].into());
        assert_eq!(unrequested.automatic_input_layouts(), &[] as &[bool]);
        assert_eq!(unrequested.automatic_output_layouts(), &[] as &[bool]);
    }

    #[test]
    fn test_invocation_metadata_kernel_execution_key() {
        let mut metadata = empty_invocation_metadata(domain_mesh(execution_client(), "x", 1));
        assert_eq!(metadata.kernel_execution_key(), None);
        let key = KernelExecutionKey::new(b"runtime".as_slice()).unwrap();
        metadata.kernel_execution_key = Some(key.clone());
        assert_eq!(metadata.kernel_execution_key(), Some(&key));
    }

    #[test]
    fn test_invocation_metadata_with_native_peer_call() {
        let metadata = empty_invocation_metadata(domain_mesh(execution_client(), "x", 1));
        assert!(!metadata.has_native_peer_call());

        // A replacement without the fact would skip the copies of repeated inputs.
        let peers = metadata.clone().with_native_peer_call(true);
        assert!(peers.has_native_peer_call());
        assert_eq!(peers.incompatible_field(&metadata), Some("native peer call"));
        assert_eq!(peers.incompatible_field(&peers), None);
    }

    #[test]
    fn test_invocation_metadata_reference_state_input_indices() {
        let scalar = ArrayType::scalar(DataType::F32);
        let types = [scalar.clone(), scalar.clone()];
        let capture = |output_index| ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, output_index);
        let input = |output_index| ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, output_index);

        // A read state has no hidden output, and each mutated state has the next one after the public outputs.
        assert_eq!(InvocationMetadata::reference_state_input_indices(&[], &types, 1, 1, 1), Ok(Vec::new()));
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(None), input(Some(1))], &types, 1, 1, 2),
            Ok(vec![0, 1]),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(Some(1)), input(Some(2))], &types, 1, 1, 3,),
            Ok(vec![0, 1]),
        );

        // The states of a malformed discharge are rejected before any of them is read.
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[], &types, 1, 2, 1),
            Err(Error::from(ProgramError::MalformedProgram(
                "output count 2 exceeds the complete discharged output count 1".to_string(),
            ))),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[input(None), capture(None)], &types, 1, 1, 1),
            Err(Error::from(ProgramError::MalformedProgram(
                "external reference states must follow strictly increasing logical input order".to_string(),
            ))),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(None), input(None)], &types, 1, 1, 2),
            Err(Error::from(ProgramError::MalformedProgram(
                "hidden discharged outputs must be covered exactly once by mutated external state".to_string(),
            ))),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(Some(2)), input(Some(1))], &types, 1, 1, 3,),
            Err(Error::from(ProgramError::MalformedProgram(
                "hidden discharged outputs must be covered exactly once by mutated external state".to_string(),
            ))),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[input(None)], &types[..1], 1, 1, 1),
            Err(Error::from(ProgramError::MalformedProgram(
                "external state logical input 1 is out of range".to_string(),
            ))),
        );

        // The inputs of the states must have buffers on the device.
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(
                &[capture(None)],
                &[ArrayType::scalar(DataType::Zero), scalar.clone()],
                1,
                1,
                1,
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference state at logical input 0 cannot use a zero-space type because it has no \
                         executable buffer"
                    .to_string(),
            })),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(
                &[input(None)],
                &[scalar.clone(), scalar.clone().with_memory(Memory::Host { pinned: false })],
                1,
                1,
                1,
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference state at logical input 1 must use device memory".to_string(),
            })),
        );

        // A state with a dynamic extent must be bounded, and it can only be read.
        let unbounded = DimensionVariable::new("n", DimensionBounds::new(0, None).unwrap());
        let unbounded = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(unbounded)]));
        let bounded = DimensionVariable::new("n", DimensionBounds::new(0, Some(4)).unwrap());
        let bounded = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(bounded)]));
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(None)], &[unbounded, scalar.clone()], 1, 1, 1,),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference state at logical input 0 has an unbounded dynamic dimension".to_string(),
            })),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(
                &[capture(None)],
                &[bounded.clone(), scalar.clone()],
                1,
                1,
                1,
            ),
            Ok(vec![0]),
        );
        assert_eq!(
            InvocationMetadata::reference_state_input_indices(&[capture(Some(1))], &[bounded, scalar], 1, 1, 2),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "mutated bounded dynamic external state input 0 is unsupported because backend alias \
                         compatibility has not been verified"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_invocation_metadata_incompatible_field() {
        let client = execution_client();
        let current = empty_invocation_metadata(domain_mesh(client, "x", 1));
        let sharding = Sharding::replicated(current.mesh.logical_mesh().clone(), 0);
        assert_eq!(current.incompatible_field(&current), None);

        // Each field is reported when it is the only one on which the two programs disagree.
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { mesh: device_mesh_2x2(), ..current.clone() }),
            Some("device mesh"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { capture_count: 1, ..current.clone() }),
            Some("capture count"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { output_count: 1, ..current.clone() }),
            Some("output count"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                reference_states: [ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)].into(),
                ..current.clone()
            }),
            Some("reference-state signature"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                boundary_mapping: BoundaryMapping::new(&[ArrayType::scalar(DataType::F32)], &[]),
                ..current.clone()
            }),
            Some("executable signature"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                runtime_requirements: [RuntimeRequirement::builtin("test.runtime")].into(),
                ..current.clone()
            }),
            Some("runtime requirements"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata { donation_flags: [true].into(), ..current.clone() }),
            Some("donation flags"),
        );
        assert_eq!(
            current.incompatible_field(&current.clone().with_automatic_layouts([true].into(), [].into())),
            Some("automatic input layouts"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                executable_input_shardings: [sharding.clone()].into(),
                ..current.clone()
            }),
            Some("input shardings"),
        );
        assert_eq!(
            current.incompatible_field(&current.clone().with_automatic_layouts([].into(), [true].into())),
            Some("automatic output layouts"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                logical_committed_outputs: [true].into(),
                ..current.clone()
            }),
            Some("committed outputs"),
        );
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                kernel_execution_key: Some(KernelExecutionKey::new(b"changed".as_slice()).unwrap()),
                ..current.clone()
            }),
            Some("kernel execution key"),
        );

        // Whether an executable requires the runtime assertion handler is part of its boundary mapping.
        assert_eq!(
            current.incompatible_field(&InvocationMetadata {
                boundary_mapping: current.boundary_mapping.clone().with_effects(false, false, true, false),
                ..current.clone()
            }),
            Some("executable signature"),
        );

        // Boundary types compare through the persistent encoding, which numbers dimension variables canonically.
        // Structurally identical bounded dynamic boundaries built from fresh dimension variables must be compatible
        // even though `ArrayType` equality compares dimension variables by identity, while a genuinely different
        // boundary must be rejected.
        let bounds = DimensionBounds::new(0, Some(8)).unwrap();
        let dynamic = Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", bounds))]);
        let other_dynamic = Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", bounds))]);
        let dynamic = InvocationMetadata {
            logical_input_types: [ArrayType::new(DataType::F32, dynamic)].into(),
            ..current.clone()
        };
        let other_dynamic = InvocationMetadata {
            logical_input_types: [ArrayType::new(DataType::F32, other_dynamic)].into(),
            ..current.clone()
        };
        assert_ne!(dynamic.logical_input_types, other_dynamic.logical_input_types);
        assert_eq!(dynamic.incompatible_field(&other_dynamic), None);
        assert_eq!(
            dynamic.incompatible_field(&InvocationMetadata {
                logical_input_types: [ArrayType::scalar(DataType::F32)].into(),
                ..current.clone()
            }),
            Some("boundary types"),
        );

        // Output placements are compared for the outputs that a lowering leaves closed, because a compiled program
        // records the placement that the compiler chose for an open output and does not record which outputs were open.
        let other_sharding = Sharding::replicated(current.mesh.logical_mesh().clone(), 1);
        let lowered = InvocationMetadata {
            logical_output_shardings: [sharding].into(),
            logical_open_outputs: Some([false].into()),
            ..current.clone()
        };
        let compiled = InvocationMetadata {
            logical_output_shardings: [other_sharding].into(),
            logical_open_outputs: None,
            ..current.clone()
        };
        assert_eq!(lowered.incompatible_field(&lowered), None);
        assert_eq!(lowered.incompatible_field(&compiled), Some("output shardings"));
        assert_eq!(compiled.incompatible_field(&lowered), Some("output shardings"));
        assert_eq!(
            InvocationMetadata { logical_open_outputs: Some([true].into()), ..lowered.clone() }
                .incompatible_field(&compiled),
            None,
        );
        assert_eq!(
            compiled.incompatible_field(&InvocationMetadata { logical_open_outputs: None, ..lowered.clone() }),
            None,
        );
    }

    #[test]
    fn test_invocation_metadata_validate_replacement() {
        let client = execution_client();
        let current = empty_invocation_metadata(domain_mesh(client, "x", 1));
        assert_eq!(current.validate_replacement(&current), Ok(()));

        // A replacement that disagrees on a field of the invocation contract is rejected with the name of that field.
        let replacement = InvocationMetadata {
            kernel_execution_key: Some(KernelExecutionKey::new(b"changed".as_slice()).unwrap()),
            ..current.clone()
        };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible kernel execution key",
        ));

        // A replacement must also assign its output devices as the program that it replaces does.
        let replacement =
            InvocationMetadata { output_device_assignment: OutputDeviceAssignment::FromCaller, ..current.clone() };
        assert!(matches!(
            current.validate_replacement(&replacement),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible output device assignment",
        ));
    }

    #[test]
    fn test_remote_eager_outputs_new() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            input_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let lowered: LoweredFunction<Session, Type, Type> = staged.lower(&session).unwrap();
        let outputs = RemoteEagerOutputs::new(lowered.lowered_program()).unwrap();
        assert_eq!(outputs.logical_input_shardings, vec![Some(sharding.clone())]);
        assert_eq!(outputs.capture_count, 0);
        assert_eq!(outputs.outputs.len(), 1);
        assert_eq!(outputs.logical_committed_outputs.as_ref(), &[true]);

        // The outputs of a program with a dynamic output cannot be described without executing it.
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(sharding)
            .unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            input_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let lowered: LoweredFunction<Session, Type, Type> = staged.lower(&session).unwrap();
        assert_eq!(
            RemoteEagerOutputs::new(lowered.lowered_program()).err(),
            Some(Error::from(ProgramError::UnsupportedOperation {
                message: "eager operations on a remote singleton require static outputs and no effects".to_string(),
            })),
        );
    }
}
