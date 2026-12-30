//! Verifies kernel definitions and defines how compilers admit and compile them.
//!
//! A kernel compiler (e.g., Mosaic GPU, Triton, or cuTile) defines its target, options, errors and keys once in
//! [`KernelCompilerConfiguration`]. It implements [`KernelCompiler`] for each supported extension to check and compile
//! verified kernels. Execution integrations load the resulting artifacts and manage executables and caches through
//! their compilation domains.
//!
//! # Verification
//!
//! Compilation requires a [`VerifiedKernel`]. [`KernelDefinition::verify`] calls
//! [`RegionRefKernelInitializationExtension::validate_kernel_initialization`] to check reference accesses, definite
//! initialization, window bounds, full output coverage and races between grid points. The returned [`VerifiedKernel`]
//! borrows its definition immutably. Its body and call metadata cannot change while a compiler holds it, and a semantic
//! rewrite requires a new definition and verification. Support for a kernel on a particular compiler, target or device
//! remains a separate check.
//!
//! # Compiler Contract
//!
//! Before looking up a cached artifact, call [`KernelCompiler::admit`] to check semantic support, target compatibility,
//! the compiler installation, and the options and schedule. Each compiler converts its errors into
//! [`KernelCompilationError`]. For unsupported operations, [`KernelCompilationError::unsupported`] records which
//! compiler or target capability the operation requires. A compiler rejecting a specific instruction should include its
//! [location](KernelInstructionLocation) and underlying cause in [`KernelCompilationError::Unsupported`]. Preserve the
//! innermost failing instruction when unwinding through control flow, since its enclosing operation and other
//! instructions with the same name may have different source locations.
//!
//! To identify reusable artifacts, execution integrations combine [`KernelDefinition::semantic_key`],
//! [`KernelDefinition::loop_pipeline_stages`], [`KernelCompilerConfiguration::configuration_key`] and their own
//! execution requirements. A compiler can include the digest computed by [`sources_sha256!`] in its configuration
//! key to invalidate cached artifacts when its lowering changes.
//!
//! [`VerifiedKernel::compile`] delegates to [`KernelCompiler::compile`], which checks admission as part of compilation.
//! This lets a compiler reuse the plan it builds during admission. Callers that bypass the cache can compile directly
//! without a separate admission check. Compilation never falls back to another compiler implicitly.
//!
//! # Schedules
//!
//! A [`KernelSchedule`] can specify pipeline stages, buffering depth, producer warps, persistent workers and a
//! scratch budget. These may influence performance and resource use but never kernel results. A compiler may ignore
//! a performance hint or reject an unavailable resource budget. A schedule cannot change execution agent membership,
//! synchronization, atomics, or numerical precision, which remain semantic operations of the body. Schedules take no
//! part in the semantic key.
//!
//! Inspect [`KernelCompiler::report`] before selecting a candidate. For example, a kernel requiring native copy groups
//! can check `report.require_applied("buffering_depth")?` after requesting a depth. The effective schedule records what
//! the compiler uses. It does not measure how many transfers the hardware executes concurrently.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::num::NonZeroUsize;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, Atom, AtomId, ComparisonDirection, Concretizable, DataType, EffectClass,
    EffectClasses, Effects, EffectsSummary, Instruction, InstructionId, ProgramError, Provenance, RegionId, Typed,
    ValueId,
};
use ryft_macros::sources_sha256;

use crate::calls::KernelDefinition;
use crate::initialization::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelInitializationError, RegionRefKernelInitializationExtension,
};
use crate::mappings::BoundaryPolicy;
use crate::memory::ScratchOperation;
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::validation::KernelParameterAccess;

/// Hexadecimal SHA-256 digest of the production Rust tokens for the shared kernel analyses. It covers
/// [`VerifiedKernel::private_scratch`], [`VerifiedKernel::loop_bounds`], [`VerifiedKernel::loop_induction`],
/// [`VerifiedKernel::counted_loop`], [`VerifiedKernel::producers`], [block mapping proofs](crate::BlockMapping),
/// [peer staging](crate::PeerStaging) and their indexing, grid, call, memory, reference and initialization contracts.
/// In Rust mode, [`sources_sha256!`] ignores comments and whitespace between tokens. Compilers should include this
/// digest and their lowering revision in the [configuration key](KernelCompilerConfiguration::configuration_key).
pub const KERNEL_ANALYSIS_SHA256: &str = sources_sha256!(
    rust,
    include_str!("compilation.rs"),
    include_str!("memory.rs"),
    include_str!("operations.rs"),
    include_str!("validation.rs"),
    include_str!("initialization.rs"),
    include_str!("mappings.rs"),
    include_str!("peers.rs"),
    include_str!("indexing.rs"),
    include_str!("grids.rs"),
    include_str!("calls.rs"),
);

/// Compiler admission and invocation failures, distinct from invalid core semantics. Rejections distinguish unsupported
/// semantic contracts in [`Self::Unsupported`], missing compiler installations in [`Self::Unavailable`], version or
/// calling convention mismatches in [`Self::Incompatible`], and concrete tool, lowering, or artifact failures in
/// [`Self::Compiler`], which transparently preserves the compiler's own error and source chain.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelCompilationError<E: std::error::Error> {
    #[error(
        "kernel compiler `{owner}` cannot implement `{operation}` contract `{requested}`: missing {capability}{}",
        .location.as_ref().map(|location| format!(" at {location}")).unwrap_or_default()
    )]
    Unsupported {
        owner: String,
        operation: &'static str,
        requested: String,
        capability: String,
        location: Option<Box<KernelInstructionLocation>>,
        #[source]
        source: Option<Box<E>>,
    },

    #[error("kernel compiler is unavailable: {message}")]
    Unavailable { message: String },

    #[error("kernel compiler is incompatible: {message}")]
    Incompatible { message: String },

    #[error(transparent)]
    Compiler(E),
}

impl<E: std::error::Error> KernelCompilationError<E> {
    /// Constructs a [`Self::Unsupported`] error for an operation whose contract the compiler cannot implement.
    ///
    /// # Parameters
    ///
    ///   - `owner`: Name of the compiler reporting the failure.
    ///   - `operation`: Canonical name of the operation requiring the capability.
    ///   - `requested`: Exact behavior requested by the kernel.
    ///   - `capability`: Compiler or target capability needed to implement that behavior.
    #[inline]
    pub fn unsupported(
        owner: impl Into<String>,
        operation: &'static str,
        requested: impl Into<String>,
        capability: impl Into<String>,
    ) -> Self {
        Self::Unsupported {
            owner: owner.into(),
            operation,
            requested: requested.into(),
            capability: capability.into(),
            location: None,
            source: None,
        }
    }
}

/// Identifies an instruction in the submitted kernel body. Its [provenance](Provenance) can include the outer
/// call sites of an inline helper or several origins fused by a transformation. These details appear in compiler
/// reports and diagnostics. They never participate in a kernel's [semantic key](KernelDefinition::semantic_key).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelInstructionLocation {
    /// Region and position within the region.
    instruction: InstructionId,

    /// Source scopes, possibly unknown.
    provenance: Provenance,
}

impl KernelInstructionLocation {
    /// Records the identity and provenance of an instruction for a compiler report or diagnostic.
    #[inline]
    pub fn new(instruction: InstructionId, provenance: Provenance) -> Self {
        Self { instruction, provenance }
    }

    /// Returns the instruction's identity, even when no source information was recorded.
    #[inline]
    pub fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns all source scopes recorded on the instruction, outermost first.
    #[inline]
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }
}

impl Display for KernelInstructionLocation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.instruction)?;
        if !self.provenance.is_unknown() {
            write!(formatter, " ({})", self.provenance)?;
        }
        Ok(())
    }
}

/// Optional compilation hints that preserve kernel results. Absence leaves the choice to the compiler. These hints
/// never define execution agent membership, synchronization, atomics, or numerical precision. Those remain semantic
/// operations and cannot be erased with a schedule. Compilers may ignore a performance hint or reject an unavailable
/// resource budget, but must not change kernel results. Layouts specific to a target belong to compiler options.
/// Portable [`Layout`](ryft_core::Layout) and [`Memory`](ryft_core::Memory) constraints use the existing
/// [`ArrayType`](ryft_core::ArrayType) metadata, including scratch types, so no parallel placement or layout descriptor
/// is introduced. Those type constraints retain their ordinary meaning when hints are erased.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelSchedule {
    /// Requested number of overlapping pipeline stages.
    pipeline_stages: Option<NonZeroUsize>,

    /// Requested number of reusable buffers within a pipeline.
    buffering_depth: Option<NonZeroUsize>,

    /// Whole warps dedicated to issuing copies in a matrix pipeline.
    producer_warps: Option<NonZeroUsize>,

    /// Requested upper bound on the number of physical workers per launch.
    persistent_workers: Option<NonZeroUsize>,

    /// Maximum scratch bytes available to the compiler, with zero explicitly forbidding scratch.
    maximum_scratch_bytes: Option<usize>,
}

impl KernelSchedule {
    /// Creates an empty schedule that leaves all choices to the compiler.
    pub const fn new() -> Self {
        Self {
            pipeline_stages: None,
            buffering_depth: None,
            producer_warps: None,
            persistent_workers: None,
            maximum_scratch_bytes: None,
        }
    }

    /// Requests a non-zero pipeline stage count for the kernel. Compilers that support a
    /// [loop's own stage count](ryft_core::WhileOperation::pipeline_stages) use it in preference to this default.
    pub const fn with_pipeline_stages(self, stages: NonZeroUsize) -> Self {
        Self { pipeline_stages: Some(stages), ..self }
    }

    /// Removes the kernel's default pipeline stage count. Explicit hints on individual loops remain in the body.
    pub const fn without_pipeline_stages(self) -> Self {
        Self { pipeline_stages: None, ..self }
    }

    /// Requests a non-zero buffering depth without changing the semantic definition.
    pub const fn with_buffering_depth(self, depth: NonZeroUsize) -> Self {
        Self { buffering_depth: Some(depth), ..self }
    }

    /// Returns this schedule without an explicit buffering depth, leaving the choice to the compiler.
    pub const fn without_buffering_depth(self) -> Self {
        Self { buffering_depth: None, ..self }
    }

    /// Requests a count of whole warps dedicated to issuing copies while a separate warp issues matrix operations in a
    /// supported pipeline. The compiler assigns these roles within the existing thread block. To require the requested
    /// count, call [`KernelCompilerReport::require_applied`] with `"producer_warps"`.
    pub const fn with_producer_warps(self, warps: NonZeroUsize) -> Self {
        Self { producer_warps: Some(warps), ..self }
    }

    /// Returns this schedule without an explicit producer warp count, leaving the choice to the compiler.
    pub const fn without_producer_warps(self) -> Self {
        Self { producer_warps: None, ..self }
    }

    /// Requests at most `workers` physical workers per launch. A compiler can ignore this hint or statically distribute
    /// independent logical programs across the workers. Each program runs once with its original grid coordinates. A
    /// compiler can also apply the limit to workers that share the transfers of a single program between devices. The
    /// request does not guarantee simultaneous residency or provide synchronization between workers.
    ///
    /// Check [`KernelCompilerReport::require_applied`] with `"persistent_workers"` to require the requested bound. For
    /// peer compilers without a local report, inspect the artifact's launch dimensions. For example, cuTile launches at
    /// most one worker per eligible tile even when the requested bound is larger.
    pub const fn with_persistent_workers(self, workers: NonZeroUsize) -> Self {
        Self { persistent_workers: Some(workers), ..self }
    }

    /// Returns this schedule without an explicit worker count, leaving the choice to the compiler.
    pub const fn without_persistent_workers(self) -> Self {
        Self { persistent_workers: None, ..self }
    }

    /// Limits compiler scratch allocation. A budget of zero is valid and forbids scratch allocation.
    pub const fn with_maximum_scratch_bytes(self, bytes: usize) -> Self {
        Self { maximum_scratch_bytes: Some(bytes), ..self }
    }

    /// Returns this schedule without an explicit scratch budget, leaving the choice to the compiler.
    pub const fn without_maximum_scratch_bytes(self) -> Self {
        Self { maximum_scratch_bytes: None, ..self }
    }

    /// Returns the optional pipeline stage count.
    pub const fn pipeline_stages(&self) -> Option<NonZeroUsize> {
        self.pipeline_stages
    }

    /// Returns the optional buffering depth.
    pub const fn buffering_depth(&self) -> Option<NonZeroUsize> {
        self.buffering_depth
    }

    /// Returns the requested number of warps dedicated to issuing copies, or [`None`] for the compiler's choice.
    pub const fn producer_warps(&self) -> Option<NonZeroUsize> {
        self.producer_warps
    }

    /// Returns the requested upper bound on persistent workers per launch, or [`None`] for the compiler's choice.
    pub const fn persistent_workers(&self) -> Option<NonZeroUsize> {
        self.persistent_workers
    }

    /// Returns the optional scratch budget in bytes.
    pub const fn maximum_scratch_bytes(&self) -> Option<usize> {
        self.maximum_scratch_bytes
    }
}

/// How a compiler handles one requested setting, conditional on successful [admission](KernelCompiler::admit). Values
/// describe compiler choices. They do not certify a particular machine instruction or measured overlap.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelSetting {
    /// Uses the specified value, including a compiler default if the caller omitted it.
    Applied(String),

    /// The request has no effect on this body or target.
    Ignored(String),

    /// Preserves the semantics through a different implementation.
    Emulated {
        /// Requested operation or value.
        requested: String,

        /// Implementation selected by the compiler.
        effective: String,
    },

    /// The compiler cannot satisfy this requirement.
    Rejected {
        /// Requested operation or value.
        requested: String,

        /// Unsupported constraint.
        reason: String,
    },

    /// The compiler does not report how it handles this request.
    Unreported(String),
}

/// Identity of a tuning trial for one verified kernel. Obtain it from [`KernelCompilerReport::tuning_key`]. Equal keys
/// allow the tuner to measure just one request for the same kernel and execution environment. Artifact reuse still
/// requires [admission](KernelCompiler::admit) and the full
/// [configuration key](KernelCompilerConfiguration::configuration_key).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelTuningKey {
    /// Compiler choices that can affect the generated code for this kernel.
    code_generation_key: Vec<u8>,

    /// Schedule the compiler will use, including defaults and substitutions.
    schedule: KernelSchedule,

    /// Requested scratch budget, including any limit omitted from the effective schedule.
    maximum_scratch_bytes: Option<usize>,
}

/// Decisions from [`KernelCompiler::report`] for one verified kernel, target, set of options and schedule. Check
/// [admission](KernelCompiler::admit) separately for target availability, resource limits and support for the full
/// body. A report alone never authorizes compilation or artifact reuse.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCompilerReport {
    /// Original schedule, including hints that have no effect on this body.
    requested: KernelSchedule,

    /// Settings used by the compiler, including defaults it selects.
    effective: KernelSchedule,

    /// Decisions keyed by setting name in deterministic order.
    settings: BTreeMap<String, KernelSetting>,
}

impl KernelCompilerReport {
    /// Compares the caller's schedule with the one the compiler uses. A missing effective hint is ignored. Compilers
    /// use [`Self::with_setting`] to record unsupported requirements and additional settings.
    pub fn new(requested: KernelSchedule, effective: KernelSchedule) -> Self {
        let mut settings = BTreeMap::new();

        for (name, request, value) in [
            (
                "pipeline_stages",
                requested.pipeline_stages().map(NonZeroUsize::get),
                effective.pipeline_stages().map(NonZeroUsize::get),
            ),
            (
                "buffering_depth",
                requested.buffering_depth().map(NonZeroUsize::get),
                effective.buffering_depth().map(NonZeroUsize::get),
            ),
            (
                "producer_warps",
                requested.producer_warps().map(NonZeroUsize::get),
                effective.producer_warps().map(NonZeroUsize::get),
            ),
            (
                "persistent_workers",
                requested.persistent_workers().map(NonZeroUsize::get),
                effective.persistent_workers().map(NonZeroUsize::get),
            ),
            ("maximum_scratch_bytes", requested.maximum_scratch_bytes(), effective.maximum_scratch_bytes()),
        ] {
            let setting = match (request, value) {
                (None, None) => continue,
                (Some(requested), None) => KernelSetting::Ignored(requested.to_string()),
                (Some(requested), Some(effective)) if requested != effective => {
                    KernelSetting::Emulated { requested: requested.to_string(), effective: effective.to_string() }
                }
                (_, Some(value)) => KernelSetting::Applied(value.to_string()),
            };

            settings.insert(name.to_owned(), setting);
        }
        Self { requested, effective, settings }
    }

    /// Returns this report with the decision for `name` inserted or replaced.
    #[inline]
    pub fn with_setting(mut self, name: impl Into<String>, setting: KernelSetting) -> Self {
        self.settings.insert(name.into(), setting);
        self
    }

    /// Records the Application Binary Interface (ABI) layout and element precision for each input and result of a
    /// compiler requiring contiguous row-major buffers. Records dot precision, accumulation type and compiler-specific
    /// instruction decisions in body traversal order, including nested regions. The compiler can omit operations with
    /// no special handling. Returning [`None`] for a loop with an explicit
    /// [pipeline hint](ryft_core::WhileOperation::pipeline_stages) reports that hint as [`KernelSetting::Ignored`].
    pub fn with_dense_body<Extension: KernelExtension>(
        mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        mut instruction: impl FnMut(InstructionId, &KernelOperation<Extension>) -> Option<KernelSetting>,
    ) -> Self {
        let call = kernel.definition().operation();

        for (index, array) in call.parameter_input_types().chain(call.parameter_output_types()).enumerate() {
            let layout = array.layout().map_or_else(|| "row-major".to_owned(), ToString::to_string);
            let decision = if array.has_contiguous_row_major_layout() {
                KernelSetting::Applied(layout)
            } else {
                KernelSetting::Rejected { requested: layout, reason: "requires contiguous row-major layout".into() }
            };

            self.settings.insert(format!("layout[{index}]"), decision);
            self.settings
                .insert(format!("element_type[{index}]"), KernelSetting::Applied(array.data_type().to_string()));
        }

        let body = kernel.definition().body().entry_region_ref();
        for (index, (id, current)) in body.instructions_in_closure().enumerate() {
            let operation = current.operation();
            let choice = instruction(id, operation).or_else(|| ignored_loop_pipeline(id, current));
            if let Some(choice) = &choice {
                self.settings.insert(format!("instruction[{index}]"), choice.clone());
            }

            let precision = match operation {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) => {
                    let accumulator =
                        dot.accumulation_type().map_or_else(|| "default".into(), |value| value.to_string());
                    format!("{}, accumulator {}", dot.precision(), accumulator)
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(dot))) => {
                    format!("scaled dot, accumulator {}", dot.accumulation_type())
                }
                _ => continue,
            };

            let setting = match choice {
                Some(KernelSetting::Rejected { reason, .. }) => {
                    KernelSetting::Rejected { requested: precision, reason }
                }
                _ => KernelSetting::Applied(precision),
            };

            self.settings.insert(format!("precision[{index}]"), setting);
        }

        self
    }

    /// Reports every explicit [loop pipeline hint](ryft_core::WhileOperation::pipeline_stages) as
    /// [`KernelSetting::Ignored`] at its [instruction location](KernelInstructionLocation). Use this when the
    /// compiler bypasses the body, e.g., for a precompiled kernel. [`Self::with_dense_body`] already records
    /// ignored hints for loops with no compiler decision.
    pub fn with_ignored_loop_pipelines<Extension: KernelExtension>(
        mut self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Self {
        let body = kernel.definition().body().entry_region_ref();
        for (index, (id, instruction)) in body.instructions_in_closure().enumerate() {
            if let Some(setting) = ignored_loop_pipeline(id, instruction) {
                self.settings.insert(format!("instruction[{index}]"), setting);
            }
        }
        self
    }

    /// Returns the original schedule.
    #[inline]
    pub fn requested_schedule(&self) -> KernelSchedule {
        self.requested
    }

    /// Returns the effective schedule, omitting ignored, rejected or unreported hints.
    #[inline]
    pub fn effective_schedule(&self) -> KernelSchedule {
        self.effective
    }

    /// Combines this report with its [code generation key](KernelCompilerConfiguration::code_generation_key). For the
    /// same verified kernel and execution environment, requests with equal [`KernelTuningKey`] values can share one
    /// trial. Ignored hints can produce equal keys, but an explicit scratch limit of zero always differs from an
    /// unspecified limit.
    ///
    /// Returns [`None`] if the compiler rejected a setting or left its treatment unreported. Check each such request
    /// independently, even when both reports return [`None`].
    pub fn tuning_key(&self, code_generation_key: Vec<u8>) -> Option<KernelTuningKey> {
        if self
            .settings
            .values()
            .any(|setting| matches!(setting, KernelSetting::Rejected { .. } | KernelSetting::Unreported(_)))
        {
            return None;
        }

        Some(KernelTuningKey {
            code_generation_key,
            schedule: self.effective,
            maximum_scratch_bytes: self.requested.maximum_scratch_bytes(),
        })
    }

    /// Returns decisions by name. Schedule names match the [`KernelSchedule`] accessors. Other names belong to the
    /// compiler. [`Self::with_dense_body`] uses `layout[i]` and `element_type[i]` for ABI slots and `precision[i]` and
    /// `instruction[i]` for body instructions. [`Self::with_ignored_loop_pipelines`] uses the same instruction keys.
    #[inline]
    pub fn settings(&self) -> &BTreeMap<String, KernelSetting> {
        &self.settings
    }

    /// Requires the compiler to apply a named setting before accepting a candidate for admission.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] for a missing, unreported, ignored, emulated or rejected setting.
    pub fn require_applied(&self, name: &str) -> Result<(), ProgramError> {
        let reason = match self.settings.get(name) {
            Some(KernelSetting::Applied(_)) => return Ok(()),
            Some(KernelSetting::Ignored(_)) => "the compiler ignored it".to_owned(),
            Some(KernelSetting::Emulated { effective, .. }) => format!("the compiler used {effective}"),
            Some(KernelSetting::Rejected { reason, .. }) => reason.clone(),
            Some(KernelSetting::Unreported(_)) | None => "the compiler did not report it".to_owned(),
        };
        Err(ProgramError::UnsupportedOperation { message: format!("kernel requires `{name}` but {reason}") })
    }
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Verifies the body and static launch before compiler admission and returns a [`VerifiedKernel`] that borrows this
    /// definition. Specialize dynamic grid extents and scalar prefetch values first. Verification checks reference
    /// accesses, initialization, bounds, and full output coverage. Overlapping mutable windows require grid ordering or
    /// exclusively atomic accumulation.
    ///
    /// Uses [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`] as the verification budget. A larger grid can still pass
    /// when its windows can be checked without enumeration. Use [`Self::verify_with_limit`] to set the budget.
    ///
    /// # Errors
    ///
    /// Returns [`KernelInitializationError::QualificationLimit`] if verification exceeds the default budget and
    /// propagates all other errors from [`Self::verify_with_limit`].
    #[inline]
    pub fn verify(&self) -> Result<VerifiedKernel<'_, Extension>, KernelInitializationError> {
        self.verify_with_limit(DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS)
    }

    /// Performs the same checks as [`Self::verify`] with an explicit verification budget.
    ///
    /// [Launch qualification](crate::initialization#launch-qualification) can prove separable and mixed-radix tilings
    /// and some affine mappings without enumeration. Other mappings require one check per grid point. Sequential axes
    /// that carry a window may also require separate body checks for the first and later steps. These two checks each
    /// have their own limit of `maximum_programs`. A single body check is always permitted, even at zero. The limit
    /// affects verification only and contributes to neither the semantic key nor the compiler configuration. The
    /// [`VerifiedKernel`] retains it for the kernels that its transforms verify (e.g., [`VerifiedKernel::transpose`]).
    ///
    /// # Parameters
    ///
    ///   - `maximum_programs`: Maximum number of grid points or carry axis case combinations that qualification may
    ///     enumerate before returning [`KernelInitializationError::QualificationLimit`].
    ///
    /// # Errors
    ///
    /// Propagates the [`KernelInitializationError`] returned by
    /// [`RegionRefKernelInitializationExtension::validate_kernel_initialization`].
    #[inline]
    pub fn verify_with_limit(
        &self,
        maximum_programs: usize,
    ) -> Result<VerifiedKernel<'_, Extension>, KernelInitializationError> {
        self.body().entry_region_ref().validate_kernel_initialization(self.operation(), maximum_programs)?;
        Ok(VerifiedKernel { definition: self, maximum_programs })
    }

    /// [Verifies](Self::verify) this definition, calls `schedule` once with the verified kernel and returns the
    /// definition together with the schedule that the function chose. The schedule type belongs to the compiler that
    /// will receive it (e.g., a [`KernelSchedule`]), so any function over a [`VerifiedKernel`] can serve as `schedule`.
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, DataType, ReferenceRead, ReferenceWrite};
    /// # use ryft_kernels::{
    /// #     Grid, KernelCallOperation, KernelDefinition, KernelInitializationError, KernelParameter,
    /// #     KernelParameterAccess, KernelSchedule, VerifiedKernel,
    /// # };
    ///
    /// // Budgets enough scratch for one copy of the first parameter.
    /// fn one_buffer(kernel: &VerifiedKernel<'_>) -> Result<KernelSchedule, KernelInitializationError> {
    ///     let samples = kernel.definition().operation().parameters()[0].referent_type();
    ///     let bytes = samples.dimension(0).value().unwrap() * size_of::<f32>();
    ///     Ok(KernelSchedule::new().with_maximum_scratch_bytes(bytes))
    /// }
    ///
    /// let samples = ArrayType::new_static(DataType::F32, [3]);
    /// let call = KernelCallOperation::new(
    ///     Grid::empty(),
    ///     vec![
    ///         KernelParameter::whole_array(samples.clone(), KernelParameterAccess::ReadOnly).unwrap(),
    ///         KernelParameter::whole_array(samples, KernelParameterAccess::WriteOnly).unwrap(),
    ///     ],
    /// )
    /// .unwrap();
    /// let definition: KernelDefinition =
    ///     KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
    ///
    /// // The same function also accepts `&definition.verify()?` directly. This form keeps the pair together.
    /// let (definition, schedule) = definition.scheduled(one_buffer).unwrap();
    /// assert_eq!(schedule.maximum_scratch_bytes(), Some(12));
    /// assert_eq!(definition.operation().parameters().len(), 2);
    /// ```
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::verify`], converted to the error type of `schedule`, and the errors of
    /// `schedule` itself.
    #[inline]
    pub fn scheduled<S, E: From<KernelInitializationError>>(
        self,
        schedule: impl FnOnce(&VerifiedKernel<'_, Extension>) -> Result<S, E>,
    ) -> Result<(Self, S), E> {
        let chosen = schedule(&self.verify()?)?;
        Ok((self, chosen))
    }

    /// Recognizes the same ranges as [`VerifiedKernel::loop_bounds`] before launch verification. A peer kernel needs
    /// this proof to expose each exchange point in the entry region for that verification.
    pub(crate) fn loop_bounds(&self, instruction: InstructionId) -> Option<(usize, Range<usize>, Option<usize>)> {
        let (position, end, runtime) = self.loop_induction(instruction)?;
        let program = self.body();
        let parent = instruction.region();
        let instruction = program.instruction(instruction).ok()?;
        let input = ValueId::new(parent, *instruction.inputs().get(position)?);
        let r#type = program.region(parent).ok()?.atoms()[input.atom().index()].r#type();
        let data_type = r#type.as_array_type().ok()?.data_type();
        let start = self.loop_constant(input, data_type)?;
        if start != 0 && (runtime.is_some() || data_type == DataType::U32) {
            return None;
        }

        // Clip the trip count before adding it. Even the last increment then fits the counter's type.
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            return None;
        };
        let count = end.saturating_sub(start).min(operation.iteration_bound()?);

        Some((position, start..start + count, runtime))
    }

    /// Identifies the counter and limit without assuming that the initial value is known.
    fn loop_induction(&self, instruction: InstructionId) -> Option<(usize, usize, Option<usize>)> {
        let program = self.body();
        let instruction = program.instruction(instruction).ok()?;
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            return None;
        };

        operation.iteration_bound()?;
        let [condition, body] = instruction.regions() else { return None };
        let condition = program.region_ref(*condition).ok()?;
        let body = program.region_ref(*body).ok()?;
        if !condition.effects().is_pure() {
            return None;
        }

        let producer = |id| {
            let producer = program.instruction(program.producer(id).ok()??).ok()?;
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else {
                return None;
            };
            Some((operation, producer.inputs()))
        };

        let (ArrayOperation::Compare(comparison), [index, limit]) =
            producer(ValueId::new(condition.id(), *condition.output_ids().first()?))?
        else {
            return None;
        };

        if comparison.direction() != ComparisonDirection::LessThan {
            return None;
        }

        // A bounded while loop can capture references or other values before its induction variable.
        let position = condition.input_ids().iter().position(|input| input == index)?;

        let r#type = condition.atoms()[index.index()].r#type();
        let counter = r#type.as_array_type().ok()?;
        if counter.rank() != 0 {
            return None;
        }

        let data_type = counter.data_type();
        let maximum = match data_type {
            DataType::I64 => usize::try_from(i64::MAX).ok(),
            DataType::U32 => usize::try_from(u32::MAX).ok(),
            _ => return None,
        };

        // A compiler can omit the entire predicate. Even an unused instruction might trap, so accept only the
        // comparison and the instruction for the limit when it is not already a constant atom.
        let runtime = condition.input_ids().iter().position(|input| input == limit);
        let literal = runtime.is_none() && condition.atoms()[limit.index()].is_variable();
        if condition.instructions().len() != 1 + usize::from(literal) {
            return None;
        }

        let (ArrayOperation::Add(_), [index, step]) =
            producer(ValueId::new(body.id(), *body.output_ids().get(position)?))?
        else {
            return None;
        };

        if index != body.input_ids().get(position)?
            || self.loop_constant(ValueId::new(body.id(), *step), data_type)? != 1
        {
            return None;
        }

        if let Some(limit_position) = runtime {
            let r#type = condition.atoms()[limit.index()].r#type();
            let array = r#type.as_array_type().ok()?;
            if array.rank() != 0
                || array.data_type() != data_type
                || body.input_ids()[limit_position] != body.output_ids()[limit_position]
            {
                return None;
            }

            return Some((position, maximum?, runtime));
        }

        let limit = self.loop_constant(ValueId::new(condition.id(), *limit), data_type)?;
        Some((position, limit, None))
    }

    /// Replacing the comparison and increment with induction arithmetic bypasses element type promotion.
    /// Only use a non-negative scalar constant of the counter's own type.
    fn loop_constant(&self, id: ValueId, data_type: DataType) -> Option<usize> {
        let program = self.body();
        let array = match &program.region(id.region()).ok()?.atoms()[id.atom().index()] {
            Atom::Constant(ArrayIrValue::Array(array)) => array,
            _ => {
                let producer = program.instruction(program.producer(id).ok()??).ok()?;
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) =
                    producer.operation()
                else {
                    return None;
                };
                constant.value()
            }
        };

        if array.r#type().rank() != 0 || array.r#type().data_type() != data_type {
            return None;
        }

        array.concretize().ok()
    }
}

/// Immutable kernel borrow returned by [`KernelDefinition::verify`] or [`KernelDefinition::verify_with_limit`]. The
/// borrow prevents replacing its body or call metadata while a compiler holds this proof. Semantic rewrites require a
/// new definition and a new validation. This is a core proof only, so compiler admission must still check the exact
/// target and options before artifact lookup or compilation. No hardware capability is implied.
///
/// Verification uses [`KernelExtension::memory_semantics`] to check when extension operations read or write memory. A
/// verified kernel retains the [`KernelExtension`] bound of the definition it borrows. An
/// [`Operation`](ryft_core::Operation) bound alone is insufficient even for callers that only inspect the proof.
///
/// ```compile_fail,E0277
/// # use ryft_core::{ArrayIrType, Operation};
/// # use ryft_kernels::VerifiedKernel;
/// fn inspect<E: Operation<Type = ArrayIrType>>(kernel: &VerifiedKernel<'_, E>) {}
/// ```
#[derive(Debug)]
pub struct VerifiedKernel<'o, Extension: KernelExtension = NoKernelExtension> {
    /// Underlying [`KernelDefinition`].
    definition: &'o KernelDefinition<Extension>,

    /// Limit that the definition was [verified with](KernelDefinition::verify_with_limit). It also applies to kernels
    /// that are derived and verified in one step.
    maximum_programs: usize,
}

impl<'o, Extension: KernelExtension> VerifiedKernel<'o, Extension> {
    /// Returns the exact immutable definition covered by this [`VerifiedKernel`].
    pub const fn definition(&self) -> &'o KernelDefinition<Extension> {
        self.definition
    }

    /// Returns the verification limit that transforms reuse when they verify derived kernels.
    pub(crate) const fn maximum_programs(&self) -> usize {
        self.maximum_programs
    }

    /// Returns the effect classes of the verified [`KernelCallOperation`](crate::KernelCallOperation) itself, excluding
    /// the effects of its body. These classes cover the effects of the mapping programs and any grid or window checks
    /// that can still fail after verification.
    ///
    /// Use this function to check whether a compiler can preserve the call's effects independently of the body. For
    /// example, a compiler that cannot enforce a required window check must reject the call even if it supports
    /// assertions in the body. Use [`Self::effects`] for the complete kernel.
    #[inline]
    pub fn call_effect_classes(&self) -> EffectClasses {
        self.definition.operation().effect_classes(true)
    }

    /// Returns the [`EffectsSummary`] for one application of this verified kernel. It combines the effect classes
    /// returned by [`Self::call_effect_classes`] with all effects of the body, including its assertions, and
    /// distinguishes local reference state from explicitly declared state.
    ///
    /// Use this summary in place of [`KernelDefinition::effects`] when deciding whether to eliminate, replace, or
    /// reorder a verified kernel call. Verification removes only the assertion that the call declares when
    /// qualification might exceed the staging budget. Use [`KernelEffects::from`](crate::KernelEffects::from) to
    /// classify the remaining effects at the call boundary.
    #[inline]
    pub fn effects(&self) -> EffectsSummary {
        Effects::explicit(self.call_effect_classes()).summary().union(self.definition.body().effects())
    }

    /// Returns the allocation at `instruction` if a single program can represent its contents as a local value. The
    /// scratch must be statically shaped and used directly in the entry region through whole reads, writes, or copies
    /// from in-bounds read-only parameter windows. A copy may select static indices and unit-stride slices on the
    /// source. The compiler must apply those selections at issue and publish the snapshot at the matching wait. The
    /// verifier already rules out conflicting accesses and repeated waits.
    ///
    /// Returns [`None`] for other instructions, unproved initialization, aliases, partial scratch accesses, or uses
    /// across regions. The analysis also declines bodies with effects beyond structured reference state. A compiler
    /// must still check the actual type, alignment, resource budget and target support before promoting the allocation.
    /// Include [`KERNEL_ANALYSIS_SHA256`] in its configuration key when relying on this result.
    pub fn private_scratch(&self, instruction: InstructionId) -> Option<&'o ScratchOperation> {
        let body = self.definition.body().entry_region_ref();
        if instruction.region() != body.id() {
            return None;
        }

        let allocation = body.instructions().get(instruction.index())?;
        let KernelOperation::Scratch(scratch) = allocation.operation() else { return None };

        let effects = body.effects();
        if effects.has_explicit_ordered_state() || effects.classes() != EffectClasses::single(EffectClass::OrderedState)
        {
            return None;
        }

        // An alias or a nested region would have to take the allocation as an input. Check every use of the original
        // atom, including forwarding instructions that declare no direct memory access. Track the first complete
        // initialization even for an empty launch, for which verification skips the coverage check.
        let references = self.definition.references();
        let slot = allocation.outputs()[0];
        let mut initialized = false;
        let mut pending = None;

        for (index, access) in body.instructions().iter().enumerate().skip(instruction.index() + 1) {
            let inputs = access.inputs();
            if pending.is_some_and(|token| inputs.contains(&token)) {
                if !matches!(access.operation(), KernelOperation::Wait(_)) {
                    return None;
                }

                initialized = true;
                pending = None;
                continue;
            }

            if !inputs.contains(&slot) {
                continue;
            }

            if pending.is_some() {
                return None;
            }

            let id = InstructionId::new(body.id(), index);
            let position = match access.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) if initialized => 0,
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                    initialized = true;
                    0
                }
                KernelOperation::AsyncCopy(_) if inputs[1] == slot => {
                    let source = body.input_ids().iter().position(|&input| input == inputs[0])?;
                    let parameter = self.definition.operation().parameters().get(source)?;
                    if references.parameter(source)?.access() != KernelParameterAccess::ReadOnly
                        || parameter.mapping().boundary_policy() != BoundaryPolicy::InBounds
                    {
                        return None;
                    }

                    // Verification checks each static selection against its mapped window and requires equal source
                    // and destination shapes. A partial source is safe when the copy fills the entire private slot.
                    for transform in references.path(id, 0)?.transforms() {
                        match transform {
                            ArrayReferenceTransform::Index {
                                index: ArrayReferenceTransformIndex::Static(_), ..
                            } => {}
                            ArrayReferenceTransform::Slice { axes } if axes.iter().all(|axis| axis.stride() == 1) => {}
                            _ => return None,
                        }
                    }

                    pending = Some(access.outputs()[0]);

                    1
                }
                _ => return None,
            };

            if !references.path(id, position)?.is_root() {
                return None;
            }
        }

        (initialized && pending.is_none()).then_some(scratch)
    }

    /// Returns the zero-based position of a counted loop's induction variable and the exact range it visits. The
    /// exclusive end is also the final value of that carry, including for an empty range or a loop shortened by its
    /// iteration bound. Compilers must preserve the other carries and all body effects.
    ///
    /// Recognizes the form emitted by [`for_loop`](crate::KernelContextExtension::for_loop). The selected carry starts
    /// at a non-negative scalar `I64` constant, the pure condition tests it against a non-negative `I64` constant with
    /// a strict less-than comparison, and the body adds `1i64` to it. The condition may only materialize its limit and
    /// perform the comparison. Returns [`None`] for other instructions or when this cannot be proved. Include
    /// [`KERNEL_ANALYSIS_SHA256`] in the compiler's configuration key when relying on this result.
    pub fn counted_loop(&self, instruction: InstructionId) -> Option<(usize, Range<usize>)> {
        let (position, range, runtime) = self.loop_bounds(instruction)?;
        let program = self.definition.body();
        let input = program.instruction(instruction).ok()?.inputs()[position];
        let r#type = program.region(instruction.region()).ok()?.atoms()[input.index()].r#type();
        (runtime.is_none() && r#type.as_array_type().ok()?.data_type() == DataType::I64).then_some((position, range))
    }

    /// Returns the counter position, its bounded range and the optional position of an invariant limit in the loop
    /// state. With a runtime limit, the range starts at zero and ends at the smaller of the bound and the largest
    /// counter value. Clamp the limit to that interval to obtain the actual exclusive end, including for negative
    /// limits. Without a runtime limit the range is exact.
    ///
    /// Accepts the same predicate and increment as [`Self::counted_loop`] on scalar `I64` and `U32` counters. The limit
    /// and increment must have the counter's scalar type. A `U32` counter must start at zero. Compilers can omit the
    /// condition but must preserve all body effects and final carries. Include [`KERNEL_ANALYSIS_SHA256`] in the
    /// compiler's configuration key when relying on this result.
    #[inline]
    pub fn loop_bounds(&self, instruction: InstructionId) -> Option<(usize, Range<usize>, Option<usize>)> {
        self.definition.loop_bounds(instruction)
    }

    /// Returns the scalar counter position, an exclusive upper bound on its values in the body, and the optional
    /// position of an invariant runtime limit. The predicate compares the counter with the limit using strict
    /// less-than, and each iteration adds one. The limit is either the returned constant bound or, for a runtime limit,
    /// a carry of the same type as the counter. In the latter case the bound is the largest value of that type. Returns
    /// [`None`] for other instructions or when this cannot be proved (e.g., for a loop without an iteration bound, a
    /// counter that is not a scalar `I64` or `U32`, or a predicate with effects or extra instructions).
    ///
    /// Unlike [`Self::loop_bounds`], this proof places no restrictions on the initial counter. A compiler must also
    /// respect the loop's iteration bound and preserve the initial counter when the loop takes no steps. Include
    /// [`KERNEL_ANALYSIS_SHA256`] in the compiler's configuration key when relying on this result.
    #[inline]
    pub fn loop_induction(&self, instruction: InstructionId) -> Option<(usize, usize, Option<usize>)> {
        self.definition.loop_induction(instruction)
    }

    /// Indexes the instructions that produce values in `region`. Returns `None` if the region does not exist.
    /// Build the index once per region for repeated lookups. For a single value, use
    /// [`Program::producer`](ryft_core::Program::producer) directly. Include [`KERNEL_ANALYSIS_SHA256`]
    /// in the compiler's configuration key when relying on this result.
    pub fn producers(&self, region: RegionId) -> Option<KernelProducers> {
        let region = self.definition.body().region(region).ok()?;
        let instructions = region.instruction_by_output();
        let additions = region
            .input_ids()
            .iter()
            .zip(region.output_ids())
            .map(|(&input, &output)| {
                let index = instructions.get(output.index()).copied().flatten()?;
                let instruction = &region.instructions()[index];
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) =
                    instruction.operation()
                else {
                    return None;
                };
                match instruction.inputs() {
                    [left, right] if *left == input => Some((index, *right)),
                    [left, right] if *right == input => Some((index, *left)),
                    _ => None,
                }
            })
            .collect();
        Some(KernelProducers { instructions, additions })
    }

    /// Admits and compiles this verified kernel for the requested target, options, and schedule by delegating to
    /// [`KernelCompiler::compile`]. The execution integration handles caching, native loading, and execution.
    ///
    /// # Errors
    ///
    /// Returns the compiler's [`KernelCompilationError`] if admission or compilation fails.
    #[inline]
    pub fn compile<Compiler: KernelCompiler<Extension>>(
        &self,
        compiler: &Compiler,
        target: &Compiler::Target,
        options: &Compiler::Options,
        schedule: &KernelSchedule,
    ) -> Result<Compiler::Output, KernelCompilationError<Compiler::Error>> {
        compiler.compile(self, target, options, schedule)
    }
}

// Copying the proof copies only a reference. Deriving `Copy` would unnecessarily require `Extension: Copy`.
impl<Extension: KernelExtension> Copy for VerifiedKernel<'_, Extension> {}

impl<Extension: KernelExtension> Clone for VerifiedKernel<'_, Extension> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Producers in one region of a [verified kernel](VerifiedKernel). All atom IDs and instruction indices are local
/// to that region. Rebuild the index with [`VerifiedKernel::producers`] after reordering instructions.
#[derive(Debug)]
pub struct KernelProducers {
    /// Producing instruction for each atom.
    instructions: Vec<Option<usize>>,

    /// Direct additions of an input to form the output at the same position.
    additions: Vec<Option<(usize, AtomId)>>,
}

impl KernelProducers {
    /// Returns the index of the instruction that produces `atom`, or `None` for an input, constant atom or unknown ID.
    #[inline]
    pub fn get(&self, atom: AtomId) -> Option<usize> {
        self.instructions.get(atom.index()).copied().flatten()
    }

    /// If the output at `position` directly adds the input at the same position to another value, returns the
    /// addition's instruction index and the other value. Accepts the two values in either order.
    ///
    /// Only in a loop body does this identify an update to a loop carry. The other value can itself depend on the
    /// carry, so this match alone does not justify reassociating additions, reordering work or overlapping iterations.
    #[inline]
    pub fn addition(&self, position: usize) -> Option<(usize, AtomId)> {
        self.additions.get(position).copied().flatten()
    }
}

/// The target, options, error type and keys a [compiler](KernelCompiler) shares across supported
/// [kernel extensions](KernelExtension). Implement this trait once per compiler. Call [`Self::configuration_key`] to
/// identify a request before compilation. To compare tuning candidates, obtain a [report](KernelCompiler::report) for
/// each kernel and schedule and pass it to [`Self::code_generation_key`].
///
/// Both queries can fail while validating options or probing a tool version. Since callers can query either key without
/// selecting an extension, the [error type](Self::Error) must be independent of the extension.
/// [Admission](KernelCompiler::admit) and [compilation](KernelCompiler::compile) use the same type so callers can
/// propagate [`KernelCompilationError`] from any of these steps without converting compiler errors.
pub trait KernelCompilerConfiguration {
    /// Normalized target facts that the compiler owns, including required architecture and compiler compatibility.
    type Target;

    /// Typed compiler options, independent of the portable semantic definition.
    type Options;

    /// Concrete error of a tool, a compiler, or artifact validation.
    type Error: std::error::Error;

    /// Returns the deterministic compiler configuration key used to check artifact compatibility. It covers the
    /// compiler, target, options and schedule independently of any kernel body. Record the lowering and schema
    /// versions, native compiler versions even when selected by default, and every setting that can affect admission
    /// or compilation.
    ///
    /// After [admission](KernelCompiler::admit), combine this key with the kernel's
    /// [semantic key](KernelDefinition::semantic_key), [loop hints](KernelDefinition::loop_pipeline_stages) and the
    /// execution environment's ABI and plugin requirements when looking up a compiled artifact. Different
    /// configurations can generate equivalent code for a particular body. To compare tuning candidates, pass the
    /// result of [`Self::code_generation_key`] to
    /// [`KernelCompilerReport::tuning_key`] for the same request.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCompilationError`] when the compiler, target, options, or schedule cannot produce a valid
    /// configuration identity (e.g., when a required tool version probe fails or an option is invalid).
    fn configuration_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>>;

    /// Identifies the compiler choices that affect generated code for the kernel described by `report`. Supply the
    /// [report](KernelCompiler::report) from this compiler for the same target and options. Record decisions that
    /// depend on the body in that report so this query can omit inactive settings without inspecting the body again.
    /// For example, a kernel without asynchronous copies can ignore the copy depth. The default implementation uses
    /// [`Self::configuration_key`] with the [original schedule](KernelCompilerReport::requested_schedule).
    ///
    /// Equal keys alone do not establish that two requests can share a trial. For example, two scratch budgets may lead
    /// to the same code while only one permits it. Pass the result to [`KernelCompilerReport::tuning_key`] on the same
    /// report to compare candidates. Use [`Self::configuration_key`] for artifact compatibility.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCompilationError`] if the compiler cannot identify its code generation choices, including
    /// errors from [`Self::configuration_key`].
    #[inline]
    fn code_generation_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        report: &KernelCompilerReport,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
        self.configuration_key(target, options, &report.requested_schedule())
    }
}

/// A compiler that checks support for a [`VerifiedKernel`] and compiles it for a specific target.
///
/// The [`KernelExtension`] bound matches the contract that verification requires. Making `Extension` a trait parameter
/// lets each compiler choose which extensions it accepts. For example, Mosaic GPU implements
/// `KernelCompiler<Extension>` for `Extension: GpuExtension`. This sealed trait covers both portable kernels using
/// [`NoKernelExtension`] and kernels using `ryft_mosaic::kernels::gpu::GpuOperation`. If each method were generic over
/// `Extension`, every implementation would have to accept all extensions allowed by the method's bounds. Mosaic GPU
/// could then no longer add its own `GpuExtension` bound.
///
/// Implementations are trusted compiler code. Before looking up a cached artifact, callers must invoke [`Self::admit`]
/// to check that the compiler supports every operation in the kernel, including the exact semantics of any extensions.
/// Compilation never falls back to another compiler implicitly.
///
/// A compiler shares its [configuration](KernelCompilerConfiguration), including its
/// [error type](KernelCompilerConfiguration::Error), across all supported extensions. Only [`Self::compile`] produces
/// an [output](Self::Output). The verified kernel's `Extension` selects the compiler implementation, so each
/// implementation can choose its output type. For example, a compiler can return the same ready-to-load artifact type
/// for every extension or preserve extension-specific operations in versioned input for a later compilation step.
///
/// The execution integration manages runtime buffers, pointers, streams, and synchronization with other work.
///
/// A generic caller must require `E: KernelExtension` when selecting a compiler for `E`. The
/// [`Operation`](ryft_core::Operation) bound alone cannot establish that the kernel can be verified.
///
/// ```compile_fail,E0277
/// # use ryft_core::{ArrayIrType, Operation};
/// # use ryft_kernels::KernelCompiler;
/// fn register<E: Operation<Type = ArrayIrType>, C: KernelCompiler<E>>(compiler: C) {}
/// ```
pub trait KernelCompiler<Extension: KernelExtension = NoKernelExtension>: KernelCompilerConfiguration {
    /// Ready artifact or deferred compiler input, along with its physical argument mapping.
    type Output;

    /// Describes how this compiler handles requested settings without emitting code. The default marks schedule
    /// requests and explicit loop pipeline hints as [`KernelSetting::Unreported`]. Call
    /// [`KernelCompilerReport::require_applied`] for mandatory settings and [`Self::admit`] for semantic, target
    /// and installation checks.
    fn report(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let _ = (target, options);
        let mut report =
            KernelCompilerReport::new(*schedule, KernelSchedule::new()).with_ignored_loop_pipelines(kernel);

        for setting in report.settings.values_mut() {
            if let KernelSetting::Ignored(requested) = setting {
                *setting = KernelSetting::Unreported(std::mem::take(requested));
            }
        }
        report
    }

    /// Checks semantic support, target compatibility, installation, and the requested options and schedule. Use this
    /// before a cache lookup or to check support without compiling.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCompilationError::Unsupported`] for an unsupported semantic contract,
    /// [`KernelCompilationError::Unavailable`] when a required compiler installation is missing,
    /// [`KernelCompilationError::Incompatible`] when installed tool or target versions do not match the compiler
    /// contract, and [`KernelCompilationError::Compiler`] for any other target, option, or lowering failure.
    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Self::Error>>;

    /// Admits and compiles the kernel for the requested target, options, and schedule.
    ///
    /// Implementations must perform the same checks as [`Self::admit`]. They can call that method directly or perform
    /// the checks during lowering so that compilation can reuse the resulting plan. They must validate tool output and
    /// preserve the logical signature, aliases, and effects in the physical argument mapping.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCompilationError`] if admission, lowering, tool invocation, or artifact validation fails.
    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>>;
}

/// A loop without its own hint leaves the decision to the kernel schedule.
fn ignored_loop_pipeline<Extension: KernelExtension>(
    id: InstructionId,
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<KernelSetting> {
    let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else { return None };
    let stages = operation.pipeline_stages()?;
    let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
    let unit = if stages == NonZeroUsize::MIN { "stage" } else { "stages" };
    Some(KernelSetting::Ignored(format!("{stages} pipeline {unit} at {location}")))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as _;
    use std::{io, ptr};

    use pretty_assertions::assert_eq;
    use serde_json::error::Category;

    use ryft_core::{
        AddOperation, Array, ArrayIrType, ArrayType, AssertOperation, CompareOperation, Context, MulOperation,
        NestedTracingContext, PrintOperation, ProgramError, ProvenanceScope, ReferenceRead, ReferenceRoot,
        ReferenceView, ReferenceWrite, WhileOperation,
    };
    use ryft_macros::kernel;

    use crate::authoring::{KernelContextExtension, KernelReferenceTarget, MappingExpression, ParameterWindow};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelCallOperation, KernelError, KernelParameter};
    use crate::grids::{Grid, GridAxis};
    use crate::memory::WAIT_OPERATION_NAME;

    use super::*;

    /// Distinct hints make it possible to detect a builder that changes another field.
    const SCHEDULE: KernelSchedule = KernelSchedule::new()
        .with_pipeline_stages(NonZeroUsize::new(2).unwrap())
        .with_buffering_depth(NonZeroUsize::new(3).unwrap())
        .with_producer_warps(NonZeroUsize::MIN)
        .with_persistent_workers(NonZeroUsize::new(4).unwrap())
        .with_maximum_scratch_bytes(0);

    /// Failure after the compiler has already admitted a kernel.
    #[derive(Debug, PartialEq, Eq, Error)]
    #[error("tool exited with status {0}")]
    struct ToolError(i32);

    /// Records admission and compilation separately so tests can detect repeated or skipped checks.
    #[derive(Default)]
    struct Compiler {
        /// Admission and compilation calls in invocation order.
        events: RefCell<Vec<&'static str>>,
    }

    impl KernelCompilerConfiguration for Compiler {
        type Target = bool;
        type Options = u32;
        type Error = ToolError;

        fn configuration_key(
            &self,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<ToolError>> {
            Ok(format!("test_compiler schema 1 target {target} options {options} schedule {schedule:?}").into_bytes())
        }
    }

    impl KernelCompiler for Compiler {
        type Output = (u32, KernelSchedule, Vec<ArrayIrType>);

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<ToolError>> {
            let _ = (kernel, options, schedule);
            self.events.borrow_mut().push("admit");
            if !target {
                return Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() });
            }
            Ok(())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Self::Output, KernelCompilationError<ToolError>> {
            self.admit(kernel, target, options, schedule)?;
            self.events.borrow_mut().push("compile");
            if *options == 0 {
                return Err(KernelCompilationError::Compiler(ToolError(1)));
            }
            Ok((*options, *schedule, kernel.definition().operation().output_types()))
        }
    }

    /// A single program copies a whole array from a read-only input to a write-only output.
    fn copy_call(r#type: ArrayType) -> KernelCallOperation {
        let input = KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap()
    }

    /// Traces a scalar copy whose only effects are the reference accesses in its body.
    fn copy_definition() -> KernelDefinition {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Only the inner loop requests a pipeline. Its report key counts instructions across region boundaries.
    fn nested_loops() -> (KernelDefinition, String, KernelInstructionLocation) {
        #[kernel(crate = "crate")]
        fn count(#[output(data_type = U32, shape = [])] output: &mut Array) {
            let mut total = 0u32;

            #[bound(2)]
            while true {
                #[bound(4)]
                #[pipeline(stages = 3)]
                while true {
                    total += 1u32;
                }
            }

            output.store(total);
        }

        let definition = count::definition().unwrap();
        let entry = definition.body().entry_region_ref();
        let (index, (id, instruction)) = entry
            .instructions_in_closure()
            .enumerate()
            .find(|(_, (id, instruction))| {
                id.region() != entry.id()
                    && matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
        (definition, format!("instruction[{index}]"), location)
    }

    /// The start `i * (1 - i)` is zero at both grid points. Enumeration verifies the windows, but the inferred bounds
    /// of the mapping alone still require a launch assertion.
    fn checked_definition() -> KernelDefinition {
        let coordinate = MappingExpression::GridCoordinate(0);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_kernel_compilation_error_display() {
        let unsupported = KernelCompilationError::<Infallible>::Unsupported {
            owner: "TestCompiler".to_owned(),
            operation: KERNEL_CALL_OPERATION_NAME,
            requested: "scalar arrays".to_owned(),
            capability: "array support".to_owned(),
            location: None,
            source: None,
        };

        assert_eq!(
            unsupported.to_string(),
            format!(
                "kernel compiler `TestCompiler` cannot implement `{KERNEL_CALL_OPERATION_NAME}` \
                 contract `scalar arrays`: missing array support",
            ),
        );

        let instruction = InstructionId::new(RegionId::new(3), 2);
        let origin = Provenance::scope(ProvenanceScope::new("helper.rs:19:8"), Provenance::unknown());
        let location = KernelInstructionLocation::new(instruction, origin);
        let error = KernelCompilationError::Unsupported {
            owner: "fixture".to_owned(),
            operation: "add",
            requested: "precision".to_owned(),
            capability: "f64".to_owned(),
            location: Some(Box::new(location)),
            source: Some(Box::new(ToolError(7))),
        };

        assert_eq!(
            error.to_string(),
            "kernel compiler `fixture` cannot implement `add` contract `precision`: missing f64 at ^3[2] \
             (\"helper.rs:19:8\")",
        );
        assert_eq!(error.source().unwrap().to_string(), "tool exited with status 7");

        let unavailable = KernelCompilationError::<Infallible>::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(unavailable.to_string(), "kernel compiler is unavailable: tool missing");

        let incompatible = KernelCompilationError::<Infallible>::Incompatible { message: "schema 2".to_owned() };
        assert_eq!(incompatible.to_string(), "kernel compiler is incompatible: schema 2");
        assert_eq!(KernelCompilationError::Compiler(ToolError(1)).to_string(), "tool exited with status 1");
    }

    #[test]
    fn test_kernel_compilation_error_source() {
        /// A compiler failure that wraps the original tool diagnostic.
        #[derive(Debug, Error)]
        #[error("tool invocation failed")]
        struct InvocationError(#[source] io::Error);

        let error = KernelCompilationError::Compiler(InvocationError(io::Error::other("tool missing")));
        assert_eq!(error.to_string(), "tool invocation failed");

        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.to_string(), "tool missing");
        assert!(KernelCompilationError::Compiler(ToolError(1)).source().is_none());
    }

    #[test]
    fn test_kernel_compilation_error_debug_equality_and_hash() {
        let error = KernelCompilationError::<Infallible>::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(format!("{error:?}"), "Unavailable { message: \"tool missing\" }");
        assert_eq!(error.clone(), error);
        assert_ne!(error, KernelCompilationError::Incompatible { message: "tool missing".to_owned() });

        let errors = HashMap::from([(error.clone(), 1)]);
        assert_eq!(errors.get(&error), Some(&1));
        assert_eq!(errors.get(&KernelCompilationError::Unavailable { message: "offline".to_owned() }), None);
    }

    #[test]
    fn test_kernel_compilation_error_unsupported() {
        assert_eq!(
            KernelCompilationError::<Infallible>::unsupported(
                "TestCompiler",
                KERNEL_CALL_OPERATION_NAME,
                "scalar arrays".to_owned(),
                "array support",
            ),
            KernelCompilationError::Unsupported {
                owner: "TestCompiler".to_owned(),
                operation: KERNEL_CALL_OPERATION_NAME,
                requested: "scalar arrays".to_owned(),
                capability: "array support".to_owned(),
                location: None,
                source: None,
            },
        );
    }

    #[test]
    fn test_kernel_instruction_location_new() {
        let instruction = InstructionId::new(RegionId::new(3), 2);
        let unknown = KernelInstructionLocation::new(instruction, Provenance::unknown());
        assert_eq!(unknown.instruction(), instruction);
        assert!(unknown.provenance().is_unknown());
        assert_eq!(unknown.to_string(), "^3[2]");

        let origin = |name| Provenance::scope(ProvenanceScope::new(name), Provenance::unknown());
        let fused = Provenance::fused([origin("first"), origin("second")]);
        let nested = Provenance::scope(ProvenanceScope::new("helper.rs:19:8"), fused);
        let location = KernelInstructionLocation::new(instruction, nested.clone());
        assert_eq!(location.provenance(), &nested);
        assert_eq!(location.to_string(), r#"^3[2] ("helper.rs:19:8"::fused[first, second])"#);
    }

    #[test]
    fn test_kernel_schedule_debug_equality_and_hash() {
        assert_eq!(
            format!("{SCHEDULE:?}"),
            "KernelSchedule { pipeline_stages: Some(2), buffering_depth: Some(3), producer_warps: Some(1), \
             persistent_workers: Some(4), maximum_scratch_bytes: Some(0) }",
        );

        let copied = SCHEDULE;
        assert_eq!(copied, SCHEDULE);
        assert_ne!(copied, KernelSchedule::default());

        let schedules = HashMap::from([(SCHEDULE, 1)]);
        assert_eq!(schedules.get(&copied), Some(&1));
        assert_eq!(schedules.get(&SCHEDULE.without_maximum_scratch_bytes()), None);
    }

    #[test]
    fn test_kernel_schedule_serialization() {
        let empty = r#"{"pipeline_stages":null,"buffering_depth":null,"maximum_scratch_bytes":null}"#;
        let complete = concat!(
            r#"{"pipeline_stages":null,"buffering_depth":null,"producer_warps":null,"#,
            r#""persistent_workers":null,"maximum_scratch_bytes":null}"#,
        );

        assert_eq!(serde_json::to_string(&KernelSchedule::new()).unwrap(), complete);
        assert_eq!(serde_json::from_str::<KernelSchedule>(empty).unwrap(), KernelSchedule::new());
        assert_eq!(serde_json::from_str::<KernelSchedule>("{}").unwrap(), KernelSchedule::new());

        let configured = concat!(
            r#"{"pipeline_stages":2,"buffering_depth":3,"producer_warps":1,"#,
            r#""persistent_workers":4,"maximum_scratch_bytes":0}"#,
        );
        assert_eq!(serde_json::to_string(&SCHEDULE).unwrap(), configured);
        assert_eq!(serde_json::from_str::<KernelSchedule>(configured).unwrap(), SCHEDULE);
    }

    #[test]
    fn test_kernel_schedule_deserialization_rejects_invalid_hints() {
        let unknown = serde_json::from_str::<KernelSchedule>(r#"{"extra":1}"#).unwrap_err();
        assert_eq!(unknown.classify(), Category::Data);

        let stages = serde_json::from_str::<KernelSchedule>(r#"{"pipeline_stages":0}"#).unwrap_err();
        assert_eq!(stages.classify(), Category::Data);

        let depth = serde_json::from_str::<KernelSchedule>(r#"{"buffering_depth":0}"#).unwrap_err();
        assert_eq!(depth.classify(), Category::Data);

        let warps = serde_json::from_str::<KernelSchedule>(r#"{"producer_warps":0}"#).unwrap_err();
        assert_eq!(warps.classify(), Category::Data);

        let workers = serde_json::from_str::<KernelSchedule>(r#"{"persistent_workers":0}"#).unwrap_err();
        assert_eq!(workers.classify(), Category::Data);

        let scratch = serde_json::from_str::<KernelSchedule>(r#"{"maximum_scratch_bytes":-1}"#).unwrap_err();
        assert_eq!(scratch.classify(), Category::Data);
    }

    #[test]
    fn test_kernel_schedule_new() {
        assert_eq!(KernelSchedule::new(), KernelSchedule::default());
    }

    #[test]
    fn test_kernel_schedule_with_pipeline_stages() {
        let stages = NonZeroUsize::new(4).unwrap();
        assert_eq!(SCHEDULE.with_pipeline_stages(stages), KernelSchedule { pipeline_stages: Some(stages), ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_without_pipeline_stages() {
        const CLEARED: KernelSchedule = SCHEDULE.without_pipeline_stages();
        assert_eq!(CLEARED, KernelSchedule { pipeline_stages: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_buffering_depth() {
        let depth = NonZeroUsize::new(4).unwrap();
        assert_eq!(SCHEDULE.with_buffering_depth(depth), KernelSchedule { buffering_depth: Some(depth), ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_without_buffering_depth() {
        const CLEARED: KernelSchedule = SCHEDULE.without_buffering_depth();
        assert_eq!(CLEARED, KernelSchedule { buffering_depth: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_producer_warps() {
        let warps = NonZeroUsize::new(4).unwrap();
        assert_eq!(SCHEDULE.with_producer_warps(warps), KernelSchedule { producer_warps: Some(warps), ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_without_producer_warps() {
        const CLEARED: KernelSchedule = SCHEDULE.without_producer_warps();
        assert_eq!(CLEARED, KernelSchedule { producer_warps: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_persistent_workers() {
        let workers = NonZeroUsize::new(8).unwrap();
        assert_eq!(
            SCHEDULE.with_persistent_workers(workers),
            KernelSchedule { persistent_workers: Some(workers), ..SCHEDULE },
        );
    }

    #[test]
    fn test_kernel_schedule_without_persistent_workers() {
        const CLEARED: KernelSchedule = SCHEDULE.without_persistent_workers();
        assert_eq!(CLEARED, KernelSchedule { persistent_workers: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_maximum_scratch_bytes() {
        assert_eq!(
            SCHEDULE.with_maximum_scratch_bytes(64),
            KernelSchedule { maximum_scratch_bytes: Some(64), ..SCHEDULE },
        );
    }

    #[test]
    fn test_kernel_schedule_without_maximum_scratch_bytes() {
        const CLEARED: KernelSchedule = SCHEDULE.without_maximum_scratch_bytes();
        assert_eq!(CLEARED, KernelSchedule { maximum_scratch_bytes: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_pipeline_stages() {
        const STAGES: Option<NonZeroUsize> = SCHEDULE.pipeline_stages();
        assert_eq!(KernelSchedule::new().pipeline_stages(), None);
        assert_eq!(STAGES, NonZeroUsize::new(2));
    }

    #[test]
    fn test_kernel_schedule_buffering_depth() {
        const DEPTH: Option<NonZeroUsize> = SCHEDULE.buffering_depth();
        assert_eq!(KernelSchedule::new().buffering_depth(), None);
        assert_eq!(DEPTH, NonZeroUsize::new(3));
    }

    #[test]
    fn test_kernel_schedule_producer_warps() {
        const WARPS: Option<NonZeroUsize> = SCHEDULE.producer_warps();
        assert_eq!(KernelSchedule::new().producer_warps(), None);
        assert_eq!(WARPS, Some(NonZeroUsize::MIN));
    }

    #[test]
    fn test_kernel_schedule_persistent_workers() {
        const WORKERS: Option<NonZeroUsize> = SCHEDULE.persistent_workers();
        assert_eq!(KernelSchedule::new().persistent_workers(), None);
        assert_eq!(WORKERS, NonZeroUsize::new(4));
    }

    #[test]
    fn test_kernel_schedule_maximum_scratch_bytes() {
        const BUDGET: Option<usize> = SCHEDULE.maximum_scratch_bytes();
        assert_eq!(KernelSchedule::new().maximum_scratch_bytes(), None);
        assert_eq!(BUDGET, Some(0));
    }

    #[test]
    fn test_kernel_compiler_report_new() {
        let effective = SCHEDULE.without_buffering_depth();
        let report = KernelCompilerReport::new(SCHEDULE, effective);
        assert_eq!(report.requested_schedule(), SCHEDULE);
        assert_eq!(report.effective_schedule(), effective);
        assert_eq!(
            report.settings(),
            &BTreeMap::from([
                ("pipeline_stages".into(), KernelSetting::Applied("2".into())),
                ("buffering_depth".into(), KernelSetting::Ignored("3".into())),
                ("producer_warps".into(), KernelSetting::Applied("1".into())),
                ("persistent_workers".into(), KernelSetting::Applied("4".into())),
                ("maximum_scratch_bytes".into(), KernelSetting::Applied("0".into())),
            ]),
        );

        let bytes = serde_json::to_vec(&report).unwrap();
        assert_eq!(serde_json::from_slice::<KernelCompilerReport>(&bytes).unwrap(), report);
        assert_eq!(
            KernelCompilerReport::default(),
            KernelCompilerReport::new(KernelSchedule::new(), KernelSchedule::new())
        );
    }

    #[test]
    fn test_kernel_compiler_report_with_dense_body() {
        let (definition, key, location) = nested_loops();
        let kernel = definition.verify().unwrap();
        let report = KernelCompilerReport::default().with_dense_body(&kernel, |_, _| None);
        assert_eq!(report.settings()[&key], KernelSetting::Ignored(format!("3 pipeline stages at {location}")));

        let applied = KernelSetting::Applied("3".into());
        let report = KernelCompilerReport::default()
            .with_dense_body(&kernel, |id, _| (id == location.instruction()).then(|| applied.clone()));
        assert_eq!(report.settings()[&key], applied);
    }

    #[test]
    fn test_kernel_compiler_report_with_ignored_loop_pipelines() {
        let (definition, key, location) = nested_loops();
        let kernel = definition.verify().unwrap();
        let report = KernelCompilerReport::default().with_ignored_loop_pipelines(&kernel);
        let ignored = KernelSetting::Ignored(format!("3 pipeline stages at {location}"));
        assert_eq!(report.settings(), &BTreeMap::from([(key, ignored)]));
    }

    #[test]
    fn test_kernel_compiler_report_tuning_key() {
        let effective = SCHEDULE.without_buffering_depth();
        let ignored = KernelCompilerReport::new(SCHEDULE, effective);
        let key = ignored.tuning_key(vec![1]).unwrap();
        assert_eq!(KernelCompilerReport::new(effective, effective).tuning_key(vec![1]).unwrap(), key);
        assert_ne!(KernelCompilerReport::new(SCHEDULE, SCHEDULE).tuning_key(vec![1]).unwrap(), key);
        assert_ne!(ignored.tuning_key(vec![2]).unwrap(), key);

        let shared = KernelCompilerReport::new(effective, effective.without_producer_warps());
        assert_ne!(shared.tuning_key(vec![1]).unwrap(), key);

        let default_workers = effective.without_persistent_workers();
        let automatic = KernelCompilerReport::new(effective, default_workers);
        assert_ne!(automatic.tuning_key(vec![1]).unwrap(), key);
        assert_eq!(
            automatic.tuning_key(vec![1]),
            KernelCompilerReport::new(default_workers, default_workers).tuning_key(vec![1]),
        );

        // Both requests produce the same code and effective schedule. The original scratch budgets still differ.
        let unlimited = effective.without_maximum_scratch_bytes();
        let zero = KernelCompilerReport::new(effective, unlimited);
        assert_ne!(
            zero.tuning_key(vec![1]).unwrap(),
            KernelCompilerReport::new(unlimited, unlimited).tuning_key(vec![1]).unwrap()
        );

        let unknown = ignored.clone().with_setting("layout", KernelSetting::Unreported("packed".into()));
        assert_eq!(unknown.tuning_key(vec![1]), None);

        let rejected = ignored.with_setting(
            "precision",
            KernelSetting::Rejected { requested: "fast".into(), reason: "requires exact arithmetic".into() },
        );
        assert_eq!(rejected.tuning_key(vec![1]), None);
    }

    #[test]
    fn test_kernel_compiler_report_require_applied() {
        let report = KernelCompilerReport::new(SCHEDULE, SCHEDULE.without_buffering_depth())
            .with_setting("copy", KernelSetting::Emulated { requested: "async".into(), effective: "snapshot".into() })
            .with_setting("mma", KernelSetting::Rejected { requested: "native".into(), reason: "target".into() })
            .with_setting("warp_count", KernelSetting::Unreported("4".into()));

        assert_eq!(report.require_applied("pipeline_stages"), Ok(()));
        assert_eq!(report.require_applied("producer_warps"), Ok(()));
        assert_eq!(report.require_applied("persistent_workers"), Ok(()));
        for name in ["buffering_depth", "copy", "mma", "warp_count", "missing"] {
            assert!(matches!(report.require_applied(name),
                Err(ProgramError::UnsupportedOperation { message }) if message.contains(name)));
        }
    }

    #[test]
    fn test_kernel_definition_verify() {
        let definition = copy_definition();
        let verified = definition.verify().unwrap();
        assert_eq!(verified.effects(), definition.effects());

        // The same signature permits a body with a missing write until initialization is checked.
        let incomplete: KernelDefinition = KernelDefinition::trace(definition.operation().clone(), |_| Ok(())).unwrap();
        let error = incomplete.verify().unwrap_err();
        assert_eq!(error, KernelInitializationError::IncompleteBody { parameter: 1 });
        assert_eq!(error.to_string(), "kernel body does not definitely initialize write-only parameter 1");
    }

    #[test]
    fn test_kernel_definition_verify_requires_specialization() {
        let call =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![ArrayType::scalar(DataType::I32)])
                .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();

        assert_eq!(
            definition.verify().unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
        );

        let specialized = definition.specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap();
        assert_eq!(specialized.verify().unwrap().effects(), EffectsSummary::PURE);
    }

    #[test]
    fn test_kernel_definition_verify_with_limit() {
        // A single body check is allowed even at zero when the windows need no enumeration.
        let copy = copy_definition();
        assert_eq!(copy.verify_with_limit(0).unwrap().effects(), copy.effects());

        // The non-linear mapping requires checking both grid points.
        let definition = checked_definition();
        assert_eq!(
            definition.verify_with_limit(1).unwrap_err(),
            KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 },
        );

        let verified = definition.verify_with_limit(2).unwrap();
        assert!(ptr::eq(verified.definition(), &definition));
        assert_eq!(verified.maximum_programs(), 2);
    }

    #[test]
    fn test_verified_kernel_definition() {
        let definition = copy_definition();
        let verified = definition.verify().unwrap();
        let copied = verified;
        assert!(ptr::eq(verified.definition(), &definition));
        assert!(ptr::eq(copied.definition(), &definition));
        assert_eq!(
            format!("{verified:?}"),
            format!(
                "VerifiedKernel {{ definition: {definition:?}, maximum_programs: \
                 {DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS} }}",
            ),
        );
    }

    #[test]
    fn test_verified_kernel_call_effect_classes() {
        let copy = copy_definition();
        assert_eq!(copy.verify().unwrap().call_effect_classes(), EffectClasses::NONE);

        let checked = checked_definition();
        let verified = checked.verify().unwrap();
        assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_verified_kernel_effects() {
        let definition = checked_definition();
        let verified = definition.verify().unwrap();
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        let state = EffectClasses::single(EffectClass::OrderedState);
        assert_eq!(verified.effects().classes(), assertion.union(state));
        assert_eq!(verified.effects(), definition.effects());
        assert!(!verified.effects().has_explicit_ordered_state());
    }

    #[test]
    fn test_verified_kernel_effects_discharges_qualification_limit() {
        // Reversing the windows requires enumeration, even for a read-only input. Staging retains an assertion until
        // verification with a larger budget can rule out a qualification failure.
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        let programs = maximum + 1;
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::U8, [programs]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(maximum) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[0].read()?;
            Ok(())
        })
        .unwrap();
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        let state = EffectClasses::single(EffectClass::OrderedState);

        assert_eq!(definition.effects().classes(), assertion.union(state));
        assert_eq!(
            definition.verify().unwrap_err(),
            KernelInitializationError::QualificationLimit { programs, maximum },
        );

        let verified = definition.verify_with_limit(programs).unwrap();
        assert_eq!(verified.call_effect_classes(), EffectClasses::NONE);
        assert_eq!(verified.effects().classes(), state);
        assert_eq!(verified.effects(), definition.body().effects());
    }

    #[test]
    fn test_verified_kernel_private_scratch() {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let definition: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let scratch = references[0].context().scratch::<f32>([67], 4)?;
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let region = definition.body().entry_region_ref();
        let allocation = InstructionId::new(region.id(), 0);
        assert_eq!(kernel.private_scratch(allocation), Some(&ScratchOperation::new(vector, 4).unwrap()));
        assert_eq!(kernel.private_scratch(InstructionId::new(region.id(), 1)), None);
        assert_eq!(kernel.private_scratch(InstructionId::new(region.id(), region.instructions().len())), None);

        let input = Array::vector((0..67).map(|index| index as f32).collect()).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_verified_kernel_private_scratch_async_copy() {
        // The same source can be read while the copy is pending. A later write can reuse the destination after the wait
        // without changing the value already read from it.
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let definition: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let context = references[0].context();
            let staging = context.scratch::<f32>([67], 16)?;
            let other = context.scratch::<f32>([67], 4)?;
            let token = context.async_copy(&references[0], &staging)?;
            other.write(&references[0].read()?)?;
            context.wait(&token)?;
            let snapshot = staging.read()?;
            staging.write(&context.zeros::<f32>([67])?)?;
            other.write(&snapshot)?;
            references[1].write(&other.read()?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let region = definition.body().entry_region_ref().id();
        let staging = InstructionId::new(region, 0);
        let other = InstructionId::new(region, 1);
        assert_eq!(kernel.private_scratch(staging), Some(&ScratchOperation::new(vector.clone(), 16).unwrap()));
        assert_eq!(kernel.private_scratch(other), Some(&ScratchOperation::new(vector, 4).unwrap()));
        assert_eq!(kernel.private_scratch(InstructionId::new(region, 2)), None);

        let input = Array::vector(vec![3.5f32; 67]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));

        // Even a read-write input that this body leaves unchanged lies outside the copy contract.
        let mutable = definition.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(mutable.verify().unwrap().private_scratch(staging), None);
    }

    #[test]
    fn test_verified_kernel_private_scratch_batched_copy() {
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let definition: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let context = references[0].context();
            let staging = context.scratch::<f32>([3], 16)?;
            let token = context.async_copy(&references[0], &staging)?;
            context.wait(&token)?;
            references[1].write(&staging.read()?)
        })
        .unwrap();

        let expected = ScratchOperation::new(vector, 16).unwrap();
        let leading = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let interior = definition.batched(2, &[Some(1), Some(1)], 10).unwrap();
        let nested = leading.batched(3, &[Some(1), Some(1)], 10).unwrap();
        let empty = definition.batched(0, &[Some(0), Some(0)], 10).unwrap();

        for (batched, shape) in
            [(&leading, vec![2, 3]), (&interior, vec![3, 2]), (&nested, vec![2, 3, 3]), (&empty, vec![0, 3])]
        {
            let slot = InstructionId::new(batched.body().entry_region_ref().id(), 0);
            assert_eq!(batched.verify().unwrap().private_scratch(slot), Some(&expected));

            let values = (0..shape.iter().product::<usize>()).map(|index| index as f32).collect::<Vec<_>>();
            let input = Array::from_elements(ArrayType::new_static(DataType::F32, shape), &values).unwrap();
            assert_eq!(batched.interpret(vec![input.clone()], 10), Ok(vec![input]));
        }

        // An unmapped read-only source can initialize each program's private array independently.
        let shared = definition.batched(2, &[None, Some(0)], 10).unwrap();
        let slot = InstructionId::new(shared.body().entry_region_ref().id(), 0);
        assert_eq!(shared.verify().unwrap().private_scratch(slot), Some(&expected));

        let input = Array::vector(vec![1f32, 3., 5.]).unwrap();
        let output = Array::matrix(2, 3, vec![1f32, 3., 5., 1., 3., 5.]).unwrap();
        assert_eq!(shared.interpret(vec![input], 10), Ok(vec![output]));
    }

    #[test]
    fn test_verified_kernel_private_scratch_static_source() {
        let source =
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [2, 3]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output =
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::WriteOnly)
                .unwrap();

        let call = KernelCallOperation::new(Grid::empty(), vec![source, output]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let staging = context.scratch::<f32>([3], 16)?;
            let row = ReferenceView::new(references[0].clone())?.index(0, 1)?;
            let token = context.async_copy(&row, &staging)?;
            context.wait(&token)?;
            references[1].write(&staging.read()?)
        })
        .unwrap();

        let slot = InstructionId::new(definition.body().entry_region_ref().id(), 0);
        assert!(definition.verify().unwrap().private_scratch(slot).is_some());
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let slot = InstructionId::new(batched.body().entry_region_ref().id(), 0);
        assert!(batched.verify().unwrap().private_scratch(slot).is_some());
    }

    #[test]
    fn test_verified_kernel_private_scratch_views() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let sliced: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let scratch = references[0].context().scratch::<f32>([4], 4)?;
            let tail = scratch.slice_ranges(&[Some(2..4)])?;
            tail.write(&references[0].read()?)?;
            references[1].write(&tail.read()?)
        })
        .unwrap();
        let source_view: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([2], 4)?;
            let source = references[0].slice_ranges(&[Some(0..2)])?;
            let token = context.async_copy(&source, &scratch)?;
            context.wait(&token)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        let destination_view: KernelDefinition = KernelDefinition::trace(copy_call(vector), |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([4], 4)?;
            let destination = scratch.slice_ranges(&[Some(1..3)])?;
            let token = context.async_copy(&references[0], &destination)?;
            context.wait(&token)?;
            references[1].write(&destination.read()?)
        })
        .unwrap();

        for (definition, private) in [(sliced, false), (source_view, true), (destination_view, false)] {
            let region = definition.body().entry_region_ref().id();
            let kernel = definition.verify().unwrap();
            assert_eq!(kernel.private_scratch(InstructionId::new(region, 0)).is_some(), private);

            let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
        }
    }

    #[test]
    fn test_verified_kernel_private_scratch_regions() {
        // Neither the outer slot forwarded into the loop nor the inner allocation is private to the entry region.
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let outer = context.scratch::<i32>([], 4)?;
            outer.write(&references[0].read()?)?;
            context.for_loop(0..2, None, vec![outer.clone()], |index, inputs| {
                let inner = index.context().scratch::<i32>([], 4)?;
                inner.write(&inputs[0].read()?)?;
                inputs[0].write(&inner.read()?)?;
                Ok(inputs)
            })?;
            references[1].write(&outer.read()?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let body = definition.body().entry_region_ref();
        let slots = body
            .instructions_in_closure()
            .filter(|(_, instruction)| matches!(instruction.operation(), KernelOperation::Scratch(_)))
            .map(|(id, _)| id)
            .collect::<Vec<_>>();

        assert_eq!(slots.len(), 2);
        assert_ne!(slots[0].region(), slots[1].region());
        assert_eq!(kernel.private_scratch(slots[0]), None);
        assert_eq!(kernel.private_scratch(slots[1]), None);
    }

    #[test]
    fn test_verified_kernel_private_scratch_other_effects() {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([], 4)?;
            scratch.write(&references[0].read()?)?;
            let snapshot = scratch.read()?;
            context.bind(PrintOperation::new("value"), vec![], std::slice::from_ref(&snapshot))?;
            references[1].write(&snapshot)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        assert!(kernel.effects().classes().contains(EffectClass::OrderedIo));

        let region = definition.body().entry_region_ref().id();
        assert_eq!(kernel.private_scratch(InstructionId::new(region, 0)), None);
    }

    #[test]
    fn test_verified_kernel_private_scratch_requires_initialization() {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let uninitialized: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let scratch = references[0].context().scratch::<i32>([], 4)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();

        let region = uninitialized.body().entry_region_ref().id();
        assert_eq!(
            uninitialized.verify().unwrap_err(),
            KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            },
        );

        let pending: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([], 4)?;
            let token = context.async_copy(&references[0], &scratch)?;
            references[1].write(&scratch.read()?)?;
            context.wait(&token)
        })
        .unwrap();

        let region = pending.body().entry_region_ref().id();
        assert_eq!(
            pending.verify().unwrap_err(),
            KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
            },
        );
    }

    #[test]
    fn test_verified_kernel_private_scratch_empty_launch() {
        // Verification skips coverage when there are no programs, but a compiler still needs a value for a load.
        let grid = Grid::new(vec![GridAxis::parallel(0usize)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let scratch = coordinates[0].context().scratch::<i32>([], 4)?;
            scratch.read()?;
            Ok(())
        })
        .unwrap();

        let region = definition.body().entry_region_ref();
        assert!(matches!(region.instructions()[0].operation(), KernelOperation::Scratch(_)));
        assert_eq!(definition.verify().unwrap().private_scratch(InstructionId::new(region.id(), 0)), None);
    }

    #[test]
    fn test_verified_kernel_private_scratch_requires_one_wait() {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let missing: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([], 4)?;
            context.async_copy(&references[0], &scratch)?;
            references[1].write(&references[0].read()?)
        })
        .unwrap();

        let region = missing.body().entry_region_ref().id();
        assert_eq!(
            missing.verify().unwrap_err(),
            KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
            },
        );

        let repeated = KernelDefinition::<NoKernelExtension>::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([], 4)?;
            let token = context.async_copy(&references[0], &scratch)?;
            context.wait(&token)?;
            context.wait(&token)?;
            references[1].write(&scratch.read()?)
        });

        assert_eq!(
            repeated.unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(format!(
                "`{WAIT_OPERATION_NAME}` consumes a reference whose alias family `{WAIT_OPERATION_NAME}` already \
                 consumed",
            ))),
        );
    }

    #[test]
    fn test_verified_kernel_counted_loop() {
        for range in [2..5, 3..3] {
            let call = copy_call(ArrayType::scalar(DataType::I64));
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let initial = references[0].read()?;
                let values = context.for_loop(range.clone(), None, vec![initial], |index, _| Ok(vec![index]))?;
                references[1].write(&values[0])
            })
            .unwrap();

            let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
            for definition in [&definition, &restored] {
                let kernel = definition.verify().unwrap();
                let entry = definition.body().entry_region_ref();
                let ranges = entry.instructions_in_closure().filter_map(|(id, _)| kernel.counted_loop(id));
                assert_eq!(ranges.collect::<Vec<_>>(), vec![(0, range.clone())]);
                assert_eq!(kernel.counted_loop(InstructionId::new(entry.id(), entry.instructions().len())), None);
            }
        }
    }

    #[test]
    fn test_verified_kernel_counted_loop_bounds() {
        let analyze = |start: Option<i64>, limit: i64, step: i64, direction, checked: bool| {
            let call = copy_call(ArrayType::scalar(DataType::I64));
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let initial = match start {
                    Some(start) => context.lift(ArrayIrValue::Array(Array::scalar(start)?))?,
                    None => references[0].read()?,
                };
                let values = context.while_loop(
                    3,
                    None,
                    vec![references[0].read()?, initial],
                    |condition, inputs| {
                        let limit = condition.lift(ArrayIrValue::Array(Array::scalar(limit)?))?;
                        let compare = ArrayOperation::Compare(CompareOperation::new(direction));
                        let predicate =
                            condition.bind(ArrayIrOperation::from(compare), vec![], &[inputs[1].clone(), limit])?;
                        if checked {
                            condition.bind(AssertOperation::<ArrayIrType>::new("index"), vec![], &predicate)?;
                        }
                        Ok(predicate[0].clone())
                    },
                    |body, inputs| {
                        let step = body.lift(ArrayIrValue::Array(Array::scalar(step)?))?;
                        let next =
                            body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[inputs[1].clone(), step])?;

                        // Use the first carry so that tracing retains it before the induction variable.
                        let total = body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &inputs)?;
                        Ok(vec![total[0].clone(), next[0].clone()])
                    },
                )?;
                references[1].write(&values[0])
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            let (id, _) = entry
                .instructions_in_closure()
                .find(|(_, instruction)| {
                    matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                })
                .unwrap();
            kernel.counted_loop(id).map(|(position, range)| {
                assert_eq!(position, 1);
                range
            })
        };

        let less = ComparisonDirection::LessThan;
        assert_eq!(analyze(Some(2), 12, 1, less, false), Some(2..5));
        assert_eq!(analyze(Some(4), 2, 1, less, false), Some(4..4));
        if let Ok(end) = usize::try_from(i64::MAX) {
            assert_eq!(analyze(Some(i64::MAX - 1), i64::MAX, 1, less, false), Some(end - 1..end));
        }

        assert_eq!(analyze(None, 3, 1, less, false), None);
        assert_eq!(analyze(Some(-1), 3, 1, less, false), None);
        assert_eq!(analyze(Some(0), -1, 1, less, false), None);
        assert_eq!(analyze(Some(0), 3, 2, less, false), None);
        assert_eq!(analyze(Some(0), 3, 1, ComparisonDirection::GreaterThan, false), None);
        assert_eq!(analyze(Some(0), 3, 1, less, true), None);
    }

    #[test]
    fn test_verified_kernel_loop_bounds() {
        // Only the first limit remains unchanged. The second predicate must still run after every increment.
        #[kernel(crate = "crate")]
        fn count(
            #[input(data_type = U32, rank = 0)] length: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let mut limit = length.load();
            let mut first = 0u32;
            #[bound(7)]
            while first < limit {
                first += 1u32;
            }

            let mut second = 0u32;
            #[bound(5)]
            while second < limit {
                second += 1u32;
                limit = second;
            }

            output.store(first + second);
        }

        let definition = count::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let loops = entry
            .instructions_in_closure()
            .filter(|(_, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        assert_eq!(loops.len(), 2);
        let (counter, range, limit) = kernel.loop_bounds(loops[0]).unwrap();
        assert_eq!(range, 0..7);
        assert_ne!(counter, limit.unwrap());
        assert_eq!(kernel.counted_loop(loops[0]), None);
        assert_eq!(kernel.loop_bounds(loops[1]), None);
    }

    #[test]
    fn test_verified_kernel_loop_bounds_mixed_types() {
        // A negative I32 limit compares below zero after promotion to I64. Widening it as U32 would run the body.
        #[kernel(crate = "crate")]
        fn count(
            #[input(data_type = I32, rank = 0)] length: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let limit = length.load();
            let mut first = 0u32;

            #[bound(7)]
            while first < limit {
                first += 1u32;
            }

            let mut second = 0i64;

            #[bound(7)]
            while second < 3i32 {
                second += 1i64;
            }

            let mut third = 0i64;

            #[bound(7)]
            while third < 3i64 {
                third += 1i32;
            }

            output.store(first + (second + third) as u32);
        }

        let definition = count::definition(&ArrayType::scalar(DataType::I32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let bounds = entry
            .instructions_in_closure()
            .filter(|(_, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .map(|(id, _)| kernel.loop_bounds(id));
        assert_eq!(bounds.collect::<Vec<_>>(), [None, None, None]);
    }

    #[test]
    fn test_verified_kernel_loop_induction() {
        /// Both starts come from a parameter. Only the second loop has a runtime limit.
        #[kernel(crate = "crate")]
        fn advance(
            #[input(data_type = U32, rank = 0)] start: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let mut left = start.load();
            let mut right = left;
            let end = limit.load();

            #[bound(3)]
            while left < 7u32 {
                left += 1u32;
            }

            #[bound(3)]
            while right < end {
                right += 1u32;
            }

            output.store(left + right);
        }

        let scalar = ArrayType::scalar(DataType::U32);
        let definition = advance::definition(&scalar, &scalar).unwrap();
        let kernel = definition.verify().unwrap();
        let mut loops = definition.body().entry_region_ref().instructions_in_closure().filter_map(|(id, _)| {
            assert!(kernel.loop_bounds(id).is_none());
            kernel.loop_induction(id)
        });
        assert_eq!(loops.next(), Some((0, 7, None)));
        let (counter, end, limit) = loops.next().unwrap();
        assert_eq!(end, u32::MAX as usize);
        assert_ne!(counter, limit.unwrap());
        assert_eq!(loops.next(), None);
    }

    #[test]
    fn test_verified_kernel_loop_induction_batched_predicate() {
        // The authoring helper requires a scalar predicate, but a body built from ordinary array IR can advance
        // independent counters under a vector predicate.
        let vector = ArrayType::new_static(DataType::U32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let context = references[0].context();
            let types = vec![ArrayIrType::Array(vector)];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| {
                    let context = inputs[0].context();
                    let limit = context.lift(ArrayIrValue::Array(Array::scalar(7u32)?))?;
                    let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                    context.bind(ArrayIrOperation::from(compare), vec![], &[inputs[0].clone(), limit])
                },
                types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| {
                    let context = inputs[0].context();
                    let one = context.lift(ArrayIrValue::Array(Array::scalar(1u32)?))?;
                    context.bind(AddOperation::new(), vec![], &[inputs[0].clone(), one])
                },
                types,
            )?;

            let operation = WhileOperation::new().with_iteration_bound(3)?;
            let values = context.bind(operation, vec![condition, body], &[references[0].read()?])?;
            references[1].write(&values[0])
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        assert_eq!(kernel.loop_induction(id), None);
    }

    #[test]
    fn test_verified_kernel_producers() {
        let definition = copy_definition();
        let kernel = definition.verify().unwrap();
        assert!(kernel.producers(definition.body().entry_region_ref().id()).is_some());
        assert!(kernel.producers(RegionId::new(usize::MAX)).is_none());
    }

    #[test]
    fn test_verified_kernel_compile() {
        let definition = copy_definition();
        let verified = definition.verify().unwrap();
        let compiler = Compiler::default();

        assert_eq!(
            verified.compile(&compiler, &true, &9, &SCHEDULE),
            Ok((9, SCHEDULE, vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))])),
        );
        assert_eq!(compiler.events.take(), ["admit", "compile"]);
        assert_eq!(
            verified.compile(&compiler, &false, &9, &SCHEDULE),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(compiler.events.into_inner(), ["admit"]);
    }

    #[test]
    fn test_kernel_producers_get() {
        let definition = copy_definition();
        let entry = definition.body().entry_region_ref();
        let producers = definition.verify().unwrap().producers(entry.id()).unwrap();
        assert_eq!(producers.get(entry.instructions()[0].outputs()[0]), Some(0));
        assert_eq!(producers.get(entry.input_ids()[0]), None);
        assert_eq!(producers.get(AtomId::new(usize::MAX)), None);
    }

    #[test]
    fn test_kernel_producers_addition() {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let values = context.while_loop(
                3,
                None,
                vec![references[0].read()?; 5],
                |condition, _| condition.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |body, inputs| {
                    let sum = body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &inputs[..2])?;
                    let other = body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &inputs[1..3])?;
                    let product = body.bind(
                        ArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new())),
                        vec![],
                        &inputs[3..],
                    )?;
                    Ok(vec![sum[0].clone(), sum[0].clone(), inputs[2].clone(), other[0].clone(), product[0].clone()])
                },
            )?;
            references[1].write(&values[3])
        })
        .unwrap();

        let entry = definition.body().entry_region_ref();
        let instruction = entry
            .instructions()
            .iter()
            .find(|instruction| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        let body = definition.body().region_ref(instruction.regions()[1]).unwrap();
        let producers = definition.verify().unwrap().producers(body.id()).unwrap();

        // Only the first two carries add to their previous values. They share the same addition.
        assert_eq!(producers.addition(0), Some((0, body.input_ids()[1])));
        assert_eq!(producers.addition(1), Some((0, body.input_ids()[0])));
        assert_eq!(producers.addition(2), None);
        assert_eq!(producers.addition(3), None);
        assert_eq!(producers.addition(4), None);
        assert_eq!(producers.addition(usize::MAX), None);
    }

    #[test]
    fn test_kernel_compiler_configuration_configuration_key() {
        let compiler = Compiler::default();
        let key = compiler.configuration_key(&true, &1, &SCHEDULE).unwrap();
        assert_eq!(compiler.configuration_key(&true, &1, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&false, &1, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &2, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_pipeline_stages()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_buffering_depth()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_producer_warps()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_persistent_workers()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_maximum_scratch_bytes()).unwrap(), key);
        assert!(compiler.events.into_inner().is_empty());
    }

    #[test]
    fn test_kernel_compiler_configuration_code_generation_key() {
        let compiler = Compiler::default();
        let report = KernelCompilerReport::new(SCHEDULE, KernelSchedule::new());
        let requested = compiler.configuration_key(&true, &1, &SCHEDULE).unwrap();
        assert_eq!(compiler.code_generation_key(&true, &1, &report), Ok(requested));
        assert!(compiler.events.into_inner().is_empty());
    }

    #[test]
    fn test_kernel_compiler_report() {
        let (definition, key, location) = nested_loops();
        let kernel = definition.verify().unwrap();
        let compiler = Compiler::default();
        let report = compiler.report(&kernel, &true, &1, &SCHEDULE);

        assert_eq!(report.requested_schedule(), SCHEDULE);
        assert_eq!(report.effective_schedule(), KernelSchedule::new());
        assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Unreported("2".into()));
        assert_eq!(report.settings()[&key], KernelSetting::Unreported(format!("3 pipeline stages at {location}")));
        assert_eq!(report.settings()["producer_warps"], KernelSetting::Unreported("1".into()));
        assert_eq!(report.settings()["persistent_workers"], KernelSetting::Unreported("4".into()));
        assert!(report.require_applied("pipeline_stages").is_err());
        assert!(compiler.events.borrow().is_empty());
    }

    #[test]
    fn test_kernel_compiler_admit() {
        let definition = copy_definition();
        let verified = definition.verify().unwrap();
        let compiler = Compiler::default();
        assert_eq!(compiler.admit(&verified, &true, &1, &SCHEDULE), Ok(()));
        assert_eq!(
            compiler.admit(&verified, &false, &1, &SCHEDULE),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(compiler.events.into_inner(), ["admit", "admit"]);
    }

    #[test]
    fn test_kernel_compiler_compile() {
        let definition = copy_definition();
        let verified = definition.verify().unwrap();
        let compiler = Compiler::default();
        assert_eq!(
            compiler.compile(&verified, &true, &1, &SCHEDULE),
            Ok((1, SCHEDULE, vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))])),
        );
        assert_eq!(compiler.events.take(), ["admit", "compile"]);

        // Rejection prevents compilation. A failure after admission preserves the compiler's concrete error.
        assert_eq!(
            compiler.compile(&verified, &false, &1, &SCHEDULE),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(compiler.events.take(), ["admit"]);
        assert_eq!(
            compiler.compile(&verified, &true, &0, &SCHEDULE),
            Err(KernelCompilationError::Compiler(ToolError(1))),
        );
        assert_eq!(compiler.events.into_inner(), ["admit", "compile"]);
    }
}
