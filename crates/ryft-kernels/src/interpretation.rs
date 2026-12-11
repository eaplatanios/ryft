//! Host interpreter for qualified kernel calls, which executes kernels on host [`Array`]s through canonical references
//! and program replay.
//!
//! The host interpreter is the reference semantics of a kernel. It qualifies a [`KernelCallOperation`] together with
//! its attached body, allocates private reference storage, and then replays the verified body once per grid point.
//! It requires no device and no compiler, so it serves both as the executable specification against which compiled
//! kernels are checked and as a debugger for kernel bodies.
//!
//! # Qualification and Storage
//!
//! Scalar prefetch values are bound through canonical program specialization (i.e.,
//! [`KernelDefinition::specialize_prefetch`]) before qualification or allocation. Grid extents must already be
//! static, so the interpreter never chooses an unresolved dynamic launch extent. Qualification then proves
//! initialization, coverage, and disjointness before any storage is created, and it produces the validated
//! [`KernelReferenceSummary`] that replay uses to lower each swap whose old value is never used to a store.
//!
//! Input arrays remain immutable. Every invocation owns one private [`ArrayReference`] root per kernel parameter,
//! which starts from the input array of a read-only or read-write parameter and from uninitialized storage for a
//! write-only parameter. Only the completed roots of writable parameters become results, and a failure never publishes
//! a partially updated array.
//!
//! Uninitialized storage (i.e., write-only roots, the private tiles of masked windows, scratch storage, and local
//! extension allocations) is allocated by [`Array::uninitialized`] with the checked storage size of its type. Its zero
//! bytes are a valid encoding of every [`DataType`], including types that cannot represent the number zero (e.g.,
//! [`DataType::F8E8M0FNU`]), so allocation never requires a numeric zero. Qualification rejects every read that does
//! not follow a definite write, and runtime element initialization tracking enforces the same invariant dynamically
//! across write-only roots, [`ScratchOperation`](crate::memory::ScratchOperation) allocations, and
//! [`KernelExtensionMemorySemantics::Allocation`] outputs, failing with
//! [`KernelInterpretationError::UninitializedRead`] if an uninitialized element is ever read (e.g., through a
//! dynamically bound rule operation). The padding of a masked window is never read or published, and a carried window
//! reloads only the valid elements that the previous step published.
//!
//! # Grid Point Replay
//!
//! For each grid point, the interpreter evaluates every parameter mapping at the point's coordinates and builds the
//! window that the body receives for that parameter.
//!
//!   - An in-bounds window is a view of the root through the window's valid transform, so it aliases the root and
//!     every write to it updates the root directly.
//!   - A masked window is a private uninitialized tile whose type is the referent type of the parameter's body type.
//!     The tile loads the valid region of the root before the body runs and records which of its elements are valid.
//!     Unless its parameter is read-only, it publishes its valid region back to the root after the body completes, so
//!     private padding is never published.
//!
//! The body then receives these windows followed by the grid point's coordinates. Masked loads, stores, swaps, and
//! atomic additive updates on a masked window intersect their explicit mask with the validity of the elements that
//! they select. Any other access that reads a selection of a masked window containing invalid elements fails with
//! [`KernelMemoryError::UnmaskedWindowAccess`]. A swap whose old value is never used is lowered to a store by
//! qualification, so replay executes it as the equivalent [`ReferenceWriteOperation`] or [`MaskedStoreOperation`],
//! which reads nothing. Its trace entry records a write, and its unused result is uninitialized storage that the
//! numerical checks never inspect. A [`WindowMaskOperation`](crate::memory::WindowMaskOperation) returns the validity
//! of the elements that its reference selects without accessing storage, and every element of a window without recorded
//! validity (e.g., an in-bounds window) is valid. A `scratch` instruction allocates fresh uninitialized storage on
//! every binding.
//!
//! An [`AsyncCopyOperation`](crate::memory::AsyncCopyOperation) captures the initialized source elements when it is
//! issued, reserves its source against mutation and its destination against any access, and records a pending copy
//! scoped to the active region scope under a fresh completion token. Conflicting source and destination views of the
//! same root fail with [`KernelInterpretationError::OverlappingCopy`], and any runtime access that conflicts with an
//! active reservation fails with [`KernelInterpretationError::PendingCopyAccess`]. The matching
//! [`WaitOperation`](crate::memory::WaitOperation) removes that pending copy in the same region and only then writes
//! its destination. A wait on an unknown or consumed token fails with [`KernelInterpretationError::UnknownCopyToken`],
//! and a region or grid point that exits with pending copies started in its scope fails with
//! [`KernelInterpretationError::PendingCopies`] before any of its windows are published. The token of an asynchronous
//! extension operation must be a fresh storage root reference and is pending under the protocol declared in
//! [`KernelExtensionMemorySemantics::Asynchronous`], together with its declared access reservations, until
//! an extension wait of the same protocol in the same region consumes it, while the interpretation rules of the
//! extension perform its data movement. Retiring reservations are lifted before an extension wait runs its rule so
//! deferred writes bound through its driver succeed, and are restored if that rule fails. A commit or wait that does
//! not follow the protocol or region scope of the producer of its token, including a portable wait of an extension
//! token and an extension commit or wait of a portable copy, fails with
//! [`KernelInterpretationError::IncompatibleCompletion`] before it runs, and a failing extension commit or wait leaves
//! its pending token intact, so no deferred write is published. Ordinary reference effects retain their existing
//! semantics. The host traversal chooses one admitted order for parallel atomic updates, and it does not promise
//! bitwise agreement across other valid floating-point orders. [`KernelDefinition::interpret_interleavings`] and
//! [`KernelDefinition::interpret_random_interleavings`] explore the other orders of admitted kernels.
//!
//! Replay binds every operation through a private qualified context. That context records a trace entry when tracing,
//! charges one replay step, applies the optional numerical checks, and handles the kernel memory operations above. It
//! interprets every other operation through its canonical eager rule, and replays the regions that such a rule enters
//! through [`RegionInterpreter`] in the same context, so nested operations undergo the same checks and every region
//! entry also consumes a replay step.
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::interpret`] interprets a definition with no step limit, because kernel bodies admit only
//!     bounded loops. Its `maximum_programs` argument bounds the work of qualification, which is grid enumeration and
//!     the first and later cases of carried axes. After scalar prefetch specialization, qualification evaluates a
//!     parameter's mapping at every grid point when
//!     [`BlockMapping::tiling_axes`](crate::mappings::BlockMapping::tiling_axes) cannot recognize it or when multiple
//!     block axes use the same grid coordinate. A parameter that is not write-only and whose starts are affine in at
//!     most one input, such as diagonal element starts `(i, i)`, is instead qualified without enumeration at every
//!     budget, under the conditions of [launch qualification](crate::initialization). Qualification also analyzes
//!     the body once for every combination of a first and a later case of the sequential grid axes that carry a
//!     window, and a launch with more than one such case and more cases than `maximum_programs` is rejected even when
//!     no parameter is enumerated. Ordinary [`Program::interpret`](ryft_core::Program::interpret) of a `kernel_call`
//!     takes the same path with [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`].
//!   - [`KernelDefinition::interpret_with_options`] applies the grid point limit, optional step limit, and numerical
//!     checks of [`KernelDebugOptions`], which [`KernelDebugOptions::with_maximum_programs`],
//!     [`KernelDebugOptions::with_maximum_steps`], [`KernelDebugOptions::without_maximum_steps`],
//!     [`KernelDebugOptions::with_nan_checks`], and [`KernelDebugOptions::with_infinity_checks`] configure, without
//!     allocating or formatting trace entries. Exceeding `maximum_programs` fails before qualification with
//!     [`KernelInterpretationError::ProgramLimit`], whether or not qualification would enumerate the grid.
//!   - [`KernelDefinition::interpret_with_trace`] applies the same [`KernelDebugOptions`] and additionally records a
//!     [`KernelTraceEntry`] for every attempted operation binding, restricted to the grid point selected by
//!     [`KernelDebugOptions::with_coordinate_filter`] when configured, with a [`KernelTraceAccess`] for each of its
//!     reference accesses.
//!
//! Trace entries precede the effects of their operations and the resolution of their reference views, so the trace
//! retains the failing binding of a failed invocation, even when its view cannot be resolved (e.g., a dynamic index
//! into an empty axis). Such an entry lists the accesses resolved before the failure, and the binding still consumes
//! its replay step. To investigate a failure, retain the trace before propagating the execution result. Optional NaN
//! and infinity checks inspect ordinary operation inputs and outputs, as well as the updated elements of in-place
//! additive reference updates, including complex components and low-precision floating-point formats. They never read
//! other reference storage, so they never read uninitialized scratch merely to inspect its contents. Precision and
//! rounding remain those of the canonical operations, and diagnostics do not substitute an execution model with wider
//! precision.
//!
//! ```rust
//! use ryft_core::{Array, ProgramError};
//! use ryft_kernels::{KernelDebugOptions, KernelDefinition};
//!
//! # fn inspect(definition: &KernelDefinition, inputs: Vec<Array>) -> Result<(), ProgramError> {
//! let options = KernelDebugOptions::new().with_maximum_steps(10_000).with_nan_checks(true);
//! let mut trace = Vec::new();
//! let result = definition.interpret_with_trace(inputs, &options, &mut trace);
//! for entry in trace {
//!     eprintln!("{entry}");
//! }
//! let outputs = result?;
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Display, Formatter};
use std::rc::Rc;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReference, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, AttachedRegions, Complex, Context, DataType,
    DimensionValue, Domain, EagerContext, EagerInterpretationDriver, InstructionId, InterpretableOperation,
    InterpretationDriver, Operation, ProgramError, Provenance, ProvenanceScope, ProvenanceState, ReferenceAccessMode,
    ReferenceError, ReferenceId, ReferenceWriteOperation, RegionDriver, RegionInterpreter, RegionRef, TypeError, Typed,
    TypedProgram, ValueResolution, WeakReference, validated_reference_access_descriptors,
};
use thiserror::Error;

use crate::calls::{KernelCallOperation, KernelDefinition};
use crate::initialization::{
    KernelInitializationError, is_unsupported_portable_operation, validated_kernel_references,
};
use crate::mappings::BoundaryPolicy;
use crate::memory::{KernelMemoryError, MaskedStoreOperation, WINDOW_MASK_OPERATION_NAME};
use crate::operations::{
    KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics, KernelOperation,
    is_completion_compatible,
};
use crate::scheduling::KernelSchedulingError;
use crate::validation::{
    KernelParameterAccess, KernelParameterSummary, KernelReferenceOperation, KernelReferenceSummary, KernelSwapLowering,
};

// TODO(eaplatanios): Review this module.

/// Failure of the host interpreter while it replays a qualified kernel body. The replay fails when an enabled
/// numerical check finds a NaN or infinity, when the asynchronous copy protocol or definite initialization contract is
/// violated at runtime, or when a debug entry point exceeds its grid point or replay step limit. Qualification
/// failures are reported separately as [`KernelInitializationError`]s. The debugging limits and checks never alter the
/// device semantics of the kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelInterpretationError {
    #[error(
        "nan in `{operation}` {position} {value} element {element} of type `{data_type}` at grid point {coordinate:?}"
    )]
    Nan {
        operation: &'static str,

        /// Whether the value is an operation `input` or `output`.
        position: &'static str,

        /// Position in that operation's input or output list, or `0` for an in-place additive reference update.
        value: usize,

        /// Logical row-major element index, where either complex component may be NaN.
        element: usize,

        data_type: DataType,

        coordinate: Vec<usize>,

        provenance: Provenance,
    },

    #[error(
        "infinity in `{operation}` {position} {value} element {element} of type `{data_type}` at grid point \
         {coordinate:?}"
    )]
    Infinity {
        operation: &'static str,

        /// Whether the value is an operation `input` or `output`.
        position: &'static str,

        /// Position in that operation's input or output list, or `0` for an in-place additive reference update.
        value: usize,

        /// Logical row-major element index, where either complex component may be infinite.
        element: usize,

        data_type: DataType,

        coordinate: Vec<usize>,

        provenance: Provenance,
    },

    #[error("async copy completion token is unknown or already consumed")]
    UnknownCopyToken { token: ReferenceId },

    #[error("`{operation}` does not follow the completion protocol of the producer of its token")]
    IncompatibleCompletion { operation: &'static str, token: ReferenceId },

    #[error("`{operation}` has overlapping source and destination views")]
    OverlappingCopy { operation: &'static str },

    #[error("`{operation}` conflicts with a pending async copy")]
    PendingCopyAccess { operation: &'static str, token: ReferenceId },

    #[error("kernel grid point {coordinate:?} has {count} copies without a wait")]
    PendingCopies { count: usize, coordinate: Vec<usize> },

    #[error("`{operation}` reads uninitialized reference elements")]
    UninitializedRead { operation: &'static str },

    #[error("kernel execution requires {programs} grid points, exceeding the limit {maximum}")]
    ProgramLimit { programs: usize, maximum: usize },

    #[error("kernel interpretation exceeded {maximum_steps} steps at grid point {coordinate:?} in `{operation}`")]
    StepLimit { maximum_steps: usize, coordinate: Vec<usize>, operation: &'static str, provenance: Provenance },
}

/// Default host replay budget of [`KernelDebugOptions`], counting operation bindings and region entries across the
/// entire grid. Counting region entries also bounds loops with constant conditions and empty bodies. Only the debug
/// entry points [`KernelDefinition::interpret_with_options`], [`KernelDefinition::interpret_with_trace`],
/// [`KernelDefinition::interpret_interleavings`], and [`KernelDefinition::interpret_random_interleavings`] apply a
/// step limit when [`KernelDebugOptions::maximum_steps`] is [`Some`]. [`KernelDefinition::interpret`],
/// [`KernelCall`](crate::authoring::KernelCall) for host arrays, and ordinary program interpretation of a
/// `kernel_call` replay without one, because kernel bodies admit only bounded loops. This limit is excluded from
/// semantic identity.
pub const DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS: usize = 1_000_000;

/// Default qualification budget used by [`VerifiedKernel::new`](crate::compilation::VerifiedKernel::new). Ordinary
/// [`Program::interpret`](ryft_core::Program::interpret) of a `kernel_call` and
/// [`KernelCall`](crate::authoring::KernelCall) for host arrays qualify with it. So does everything that decides a call
/// before it runs (e.g., staging or batching a call and the partial evaluation of a call), and a call whose
/// qualification may exceed it declares an assertion on [`KernelCallOperation`]. [`KernelDebugOptions`] also uses the
/// bound as a hard cap on grid points for [`KernelDefinition::interpret_with_options`],
/// [`KernelDefinition::interpret_with_trace`], [`KernelDefinition::interpret_interleavings`], and
/// [`KernelDefinition::interpret_random_interleavings`], whereas [`KernelDefinition::interpret`] accepts an explicit
/// qualification bound instead. This host resource limit has no effect on a kernel's semantic identity or its device
/// launch limits.
pub const DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS: usize = 10_000;

/// Debugging choices that affect only host interpretation through [`KernelDefinition::interpret_with_options`],
/// [`KernelDefinition::interpret_with_trace`], [`KernelDefinition::interpret_interleavings`], and
/// [`KernelDefinition::interpret_random_interleavings`]. Mandatory bounds, race, and initialization validation cannot
/// be disabled. Numerical checking observes ordinary values and updated elements of in-place additive reference
/// accumulations without changing their data type, rounding, or accumulator behavior, which remain properties of
/// canonical operations. These options are excluded from kernel and compiler identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelDebugOptions {
    /// Maximum logical grid size admitted before storage is allocated.
    maximum_programs: usize,

    /// Maximum operation bindings and region entries across the invocation, or [`None`] when unbounded.
    maximum_steps: Option<usize>,

    /// Rejects NaNs in ordinary floating-point or complex operation inputs and outputs and in updated elements of
    /// in-place additive reference accumulations.
    nan_checks: bool,

    /// Rejects infinities in ordinary floating-point or complex operation inputs and outputs and in updated elements
    /// of in-place additive reference accumulations.
    infinity_checks: bool,

    /// Optional logical grid coordinate to which trace entry collection is restricted.
    coordinate_filter: Option<Vec<usize>>,
}

impl KernelDebugOptions {
    /// Creates default host debugging options with [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`],
    /// `Some(`[`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`]`)`, numerical checks disabled, and no trace coordinate
    /// filter.
    #[inline]
    pub const fn new() -> Self {
        Self {
            maximum_programs: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            maximum_steps: Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS),
            nan_checks: false,
            infinity_checks: false,
            coordinate_filter: None,
        }
    }

    /// Returns these options with `maximum_programs` as the maximum logical grid size admitted before qualification
    /// or storage allocation. A launch with more grid points fails with [`KernelInterpretationError::ProgramLimit`],
    /// even when qualification would not enumerate them. The default is
    /// [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`].
    #[inline]
    pub const fn with_maximum_programs(mut self, maximum_programs: usize) -> Self {
        self.maximum_programs = maximum_programs;
        self
    }

    /// Returns these options with `maximum_steps` as the maximum number of operation bindings and region entries
    /// across the invocation. Zero permits an empty grid but rejects the first body entry of a non-empty launch. The
    /// default is `Some(`[`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`]`)`.
    #[inline]
    pub const fn with_maximum_steps(mut self, maximum_steps: usize) -> Self {
        self.maximum_steps = Some(maximum_steps);
        self
    }

    /// Returns these options without a replay step limit so that bounded kernel loops and grid traversals run to
    /// completion while retaining [`Self::maximum_programs`] and any enabled numerical checks.
    #[inline]
    pub const fn without_maximum_steps(mut self) -> Self {
        self.maximum_steps = None;
        self
    }

    /// Returns these options with NaN checking enabled when `nan_checks` is `true` and disabled otherwise. While it is
    /// enabled, every operation binding inspects its ordinary floating-point and complex array inputs before the
    /// operation runs and its array outputs and any updated elements of an in-place additive reference accumulation
    /// after it, and the interpretation fails with [`KernelInterpretationError::Nan`] at the first element that is
    /// NaN, or whose real or imaginary component is NaN. Infinities are allowed unless [`Self::with_infinity_checks`]
    /// is also enabled. Other reference storage is never read for this check, and the check never changes data types,
    /// rounding, or accumulation. NaN checking is disabled by default.
    #[inline]
    pub const fn with_nan_checks(mut self, nan_checks: bool) -> Self {
        self.nan_checks = nan_checks;
        self
    }

    /// Returns these options with infinity checking enabled when `infinity_checks` is `true` and disabled otherwise.
    /// While it is enabled, every operation binding inspects its ordinary floating-point and complex array inputs
    /// before the operation runs and its array outputs and any updated elements of an in-place additive reference
    /// accumulation after it, and the interpretation fails with [`KernelInterpretationError::Infinity`] at the first
    /// element that is positive or negative infinity, or whose real or imaginary component is infinite. Other
    /// reference storage is never read for this check, and the check never changes data types, rounding, or
    /// accumulation. Infinity checking is disabled by default.
    #[inline]
    pub const fn with_infinity_checks(mut self, infinity_checks: bool) -> Self {
        self.infinity_checks = infinity_checks;
        self
    }

    /// Returns these options restricted to recording [`KernelTraceEntry`] items only at `coordinate` during
    /// [`KernelDefinition::interpret_with_trace`], [`KernelDefinition::interpret_interleavings`], and
    /// [`KernelDefinition::interpret_random_interleavings`]. Replay step budgets, qualification, and numerical checks
    /// still execute across the complete grid.
    #[inline]
    pub fn with_coordinate_filter(mut self, coordinate: Vec<usize>) -> Self {
        self.coordinate_filter = Some(coordinate);
        self
    }

    /// Returns these options with any trace coordinate filter cleared so that traced execution records entries across
    /// every grid point.
    #[inline]
    pub fn without_coordinate_filter(mut self) -> Self {
        self.coordinate_filter = None;
        self
    }

    /// Returns the maximum logical grid size admitted before storage is allocated.
    #[inline]
    pub const fn maximum_programs(&self) -> usize {
        self.maximum_programs
    }

    /// Returns the maximum number of operation bindings and region entries across the invocation, or [`None`] when
    /// replay steps are unbounded.
    #[inline]
    pub const fn maximum_steps(&self) -> Option<usize> {
        self.maximum_steps
    }

    /// Returns whether interpretation rejects NaNs in ordinary floating-point or complex operation inputs and outputs
    /// and in updated elements of in-place additive reference accumulations.
    #[inline]
    pub const fn nan_checks(&self) -> bool {
        self.nan_checks
    }

    /// Returns whether interpretation rejects infinities in ordinary floating-point or complex operation inputs and
    /// outputs and in updated elements of in-place additive reference accumulations.
    #[inline]
    pub const fn infinity_checks(&self) -> bool {
        self.infinity_checks
    }

    /// Returns the logical grid coordinate to which trace recording is restricted, or [`None`] when all grid points
    /// are traced.
    #[inline]
    pub fn coordinate_filter(&self) -> Option<&[usize]> {
        self.coordinate_filter.as_deref()
    }
}

impl Default for KernelDebugOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// One attempted operation binding during host replay, which [`KernelDefinition::interpret_with_trace`],
/// [`KernelDefinition::interpret_interleavings`], and [`KernelDefinition::interpret_random_interleavings`] record.
/// Entries precede effects and the resolution of reference views, so the final entry is retained when its operation
/// fails, with the accesses whose views were resolved before the failure. Reference identities are numbered by first
/// observation within this invocation, independent of the [`ReferenceId`]s of the process. Budget checks for region
/// entries do not create operation entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelTraceEntry {
    /// Logical program coordinate in the declared grid order.
    coordinate: Vec<usize>,

    /// Canonical operation name.
    operation: &'static str,

    /// Canonical [`Provenance`] active at this binding.
    provenance: Provenance,

    /// Input reference accesses in the operation's declared effect order.
    accesses: Vec<KernelTraceAccess>,

    /// Identities of the copies pending in this grid point's program before this operation starts, numbered within
    /// this invocation in ascending order.
    pending_copies: Vec<usize>,
}

impl KernelTraceEntry {
    /// Returns the logical program coordinate in the declared grid order.
    #[inline]
    pub fn coordinate(&self) -> &[usize] {
        &self.coordinate
    }

    /// Returns the canonical operation name.
    #[inline]
    pub fn operation(&self) -> &'static str {
        self.operation
    }

    /// Returns the canonical [`Provenance`] active at this binding.
    #[inline]
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    /// Returns the input reference accesses in the operation's declared effect order.
    #[inline]
    pub fn accesses(&self) -> &[KernelTraceAccess] {
        &self.accesses
    }

    /// Returns the identities of the copies pending in this grid point's program before this operation starts,
    /// numbered within this invocation in ascending order.
    #[inline]
    pub fn pending_copies(&self) -> &[usize] {
        &self.pending_copies
    }
}

impl Display for KernelTraceEntry {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?} {}", self.coordinate, self.operation)?;
        for access in &self.accesses {
            write!(formatter, " {access}")?;
        }
        write!(formatter, " pending={:?}", self.pending_copies)?;
        if !self.provenance.is_unknown() {
            write!(formatter, " at {}", self.provenance)?;
        }
        Ok(())
    }
}

/// A reference access in a [`KernelTraceEntry`], with its canonical transform path and the identity of its root within
/// this invocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelTraceAccess {
    /// Input position of the accessed reference.
    input: usize,

    /// Exact canonical [`ReferenceAccessMode`].
    mode: ReferenceAccessMode,

    /// Allocation number assigned on first observation during this invocation.
    root: usize,

    /// Canonical transform path from this allocation to the selected elements, rendered as the [`Display`] form of
    /// each [`ArrayReferenceTransform`] prefixed with `/` (e.g., `/slice(axes=[0:2])`). An empty path selects the
    /// complete allocation.
    path: String,
}

impl KernelTraceAccess {
    /// Returns the input position of the accessed reference.
    #[inline]
    pub fn input(&self) -> usize {
        self.input
    }

    /// Returns the exact canonical [`ReferenceAccessMode`].
    #[inline]
    pub fn mode(&self) -> ReferenceAccessMode {
        self.mode
    }

    /// Returns the allocation number assigned on first observation during this invocation.
    #[inline]
    pub fn root(&self) -> usize {
        self.root
    }

    /// Returns the canonical transform path from the allocation to the selected elements, rendered as the
    /// [`Display`] form of each [`ArrayReferenceTransform`] prefixed with `/` (e.g., `/slice(axes=[0:2])`). An empty
    /// path selects the complete allocation.
    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }
}

impl Display for KernelTraceAccess {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "input[{}]={}(root[{}]{})", self.input, self.mode, self.root, self.path)
    }
}

impl<Extension> KernelDefinition<Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Interprets this definition on host arrays after checking initialization, output coverage, and races. The
    /// inputs and results follow the functional signature, so [`KernelParameterAccess::WriteOnly`] parameters consume
    /// no input and [`KernelParameterAccess::ReadOnly`] parameters produce no result. A failure never publishes a
    /// partially updated array or mutates an input. After scalar prefetch specialization, qualification enumerates
    /// the grid for a parameter only when [`BlockMapping::tiling_axes`](crate::mappings::BlockMapping::tiling_axes)
    /// cannot recognize its mapping or when multiple block axes use the same grid coordinate. Even then, a grid larger
    /// than `maximum_programs` is not enumerated for a parameter that is not write-only and whose starts are affine in
    /// at most one input, under the conditions of [launch qualification](crate::initialization). For example, with
    /// unit blocks and diagonal element starts `(i, i)`, both block axes use `i`. A read-only parameter with that
    /// mapping qualifies with any `maximum_programs`, while a write-only one requires enumerating the grid, because
    /// the union of its windows must cover the output. Grid points are not capped when no parameter requires
    /// enumeration, and replay has no step limit because kernel bodies admit only bounded loops. Use
    /// [`Self::interpret_with_options`] to bound both.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `maximum_programs`: Maximum grid size that qualification enumerates, and maximum number of first and later
    ///     cases that it analyzes the body in when sequential grid axes carry a window. Qualification rejects a larger
    ///     grid that it must enumerate, and a launch with more than one such case and more cases than this, before
    ///     allocating reference storage or replaying a body. It accepts a grid of any size that it need not enumerate
    ///     and whose cases fit.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when the inputs do not match the functional signature, when scalar prefetch
    /// specialization or qualification fails (e.g., with a [`KernelInitializationError`] for an uninitialized read, a
    /// dynamic grid extent, a grid larger than `maximum_programs` that must be enumerated, or more first and later
    /// cases than `maximum_programs`), or when replay fails. Replay fails when a canonical operation fails, when an
    /// access reads the padding of a masked window (i.e., [`KernelMemoryError::UnmaskedWindowAccess`]), when a dynamic
    /// binding reads uninitialized storage (i.e., [`KernelInterpretationError::UninitializedRead`]), or when the
    /// asynchronous copy protocol is violated (e.g., [`KernelInterpretationError::UnknownCopyToken`],
    /// [`KernelInterpretationError::PendingCopyAccess`], or [`KernelInterpretationError::PendingCopies`]). Errors that
    /// this crate defines are wrapped with [`ProgramError::custom`] and recovered with
    /// [`ProgramError::downcast_custom`].
    pub fn interpret(&self, inputs: Vec<Array>, maximum_programs: usize) -> Result<Vec<Array>, ProgramError> {
        self.interpret_recorded(
            inputs,
            KernelExecutionOptions {
                qualification_budget: maximum_programs,
                maximum_programs: None,
                maximum_steps: None,
                nan_checks: false,
                infinity_checks: false,
                trace: None,
                scheduled: None,
            },
        )
    }

    /// Interprets this definition under the grid point limit, optional replay step limit, and numerical checks of
    /// `options` without allocating or formatting operation trace entries. A replay step is an operation binding or
    /// region entry, so empty loop bodies still consume the budget when [`KernelDebugOptions::maximum_steps`] is
    /// [`Some`]. All grid points share one step counter, and nested region replay preserves the original instruction
    /// [`Provenance`]. Limit failures discard private output storage. Any [`KernelDebugOptions::coordinate_filter`] on
    /// `options` affects only trace collection and does not restrict replay or numerical checks.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Host grid and replay limits and optional NaN and infinity checks.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::interpret`], a [`KernelInterpretationError::ProgramLimit`] when the grid has more
    /// than [`KernelDebugOptions::maximum_programs`] points, a [`KernelInterpretationError::StepLimit`] when
    /// [`KernelDebugOptions::maximum_steps`] is [`Some`] and replay exceeds it, a [`KernelInterpretationError::Nan`]
    /// when NaN checks are enabled and an inspected value or in-place additive reference update contains a NaN, and a
    /// [`KernelInterpretationError::Infinity`] when infinity checks are enabled and an inspected value or in-place
    /// additive reference update contains positive or negative infinity.
    pub fn interpret_with_options(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
    ) -> Result<Vec<Array>, ProgramError> {
        self.interpret_recorded(
            inputs,
            KernelExecutionOptions {
                qualification_budget: options.maximum_programs,
                maximum_programs: Some(options.maximum_programs),
                maximum_steps: options.maximum_steps,
                nan_checks: options.nan_checks,
                infinity_checks: options.infinity_checks,
                trace: None,
                scheduled: None,
            },
        )
    }

    /// Interprets this definition with an operation trace retained on success or failure. Existing entries are cleared
    /// before qualification, so a grid point limit or qualification failure leaves an empty trace. The trace records
    /// attempted bindings, exact reference accesses, pending copy tokens, and original source [`Provenance`],
    /// restricted to [`KernelDebugOptions::coordinate_filter`] when set. No array contents are recorded. Host limits
    /// and numerical checks have the same meaning as in [`Self::interpret_with_options`].
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Host grid and replay limits, optional NaN and infinity checks, and optional coordinate filter.
    ///   - `trace`: Collector that receives a [`KernelTraceEntry`] for every recorded operation binding.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::interpret_with_options`] for `options`.
    pub fn interpret_with_trace(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        trace: &mut Vec<KernelTraceEntry>,
    ) -> Result<Vec<Array>, ProgramError> {
        self.interpret_in_order(inputs, options, None, trace)
    }

    /// Shares ordinary replay with the bounded orders that the scheduler selects. Only the scheduler supplies a
    /// [`ScheduledReplay`], which carries the instruction order, the [`KernelReferenceSummary`] of the qualification
    /// that it performed once for every order, and the precomputed windows of every grid point after verifying that
    /// the body is a flat region and generating every instruction occurrence exactly once. Each order still replays
    /// with fresh storage and runtime state.
    pub(crate) fn interpret_in_order(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        scheduled: Option<ScheduledReplay<'_>>,
        trace: &mut Vec<KernelTraceEntry>,
    ) -> Result<Vec<Array>, ProgramError> {
        trace.clear();
        let state = Rc::new(RefCell::new(KernelTraceState {
            coordinate_filter: options.coordinate_filter.clone(),
            ..Default::default()
        }));
        let result = self.interpret_recorded(
            inputs,
            KernelExecutionOptions {
                qualification_budget: options.maximum_programs,
                maximum_programs: Some(options.maximum_programs),
                maximum_steps: options.maximum_steps,
                nan_checks: options.nan_checks,
                infinity_checks: options.infinity_checks,
                trace: Some(state.clone()),
                scheduled,
            },
        );
        *trace = std::mem::take(&mut state.borrow_mut().entries);
        result
    }

    /// Validates `inputs` against the outer signature of this definition, infers the result [`ArrayType`]s across all
    /// inputs, including manual axis variation contributed by scalar prefetch inputs, and specializes away any scalar
    /// prefetch inputs so the returned definition consumes only ordinary array inputs.
    pub(crate) fn specialize_for_execution(
        &self,
        mut inputs: Vec<Array>,
    ) -> Result<(Cow<'_, Self>, Vec<Array>, Vec<ArrayType>), ProgramError> {
        let input_types =
            inputs.iter().map(|input| ArrayIrType::Array(input.r#type().into_owned())).collect::<Vec<_>>();
        let output_types = self
            .operation()
            .infer_output_types(&input_types, std::slice::from_ref(self.body().entry_region_ref().interface()))?
            .into_iter()
            .map(|r#type| {
                let ArrayIrType::Array(r#type) = r#type else { unreachable!("kernel results are arrays") };
                r#type
            })
            .collect::<Vec<_>>();

        let prefetch_count = self.operation().prefetch_types().len();
        if prefetch_count == 0 {
            return Ok((Cow::Borrowed(self), inputs, output_types));
        }

        let prefetched = inputs
            .split_off(inputs.len() - prefetch_count)
            .into_iter()
            .zip(self.operation().prefetch_types())
            .map(|(array, r#type)| with_sharding_of(array, r#type))
            .collect::<Result<Vec<_>, _>>()?;
        let specialized = self.specialize_prefetch(&prefetched).map_err(ProgramError::custom)?;
        Ok((Cow::Owned(specialized), inputs, output_types))
    }

    /// Restores `output_types` onto `outputs` over the same backing storage when placement metadata differs (e.g.,
    /// when a specialized call lacks the manual axis variation of a scalar prefetch input).
    pub(crate) fn restore_output_shardings(
        outputs: Vec<Array>,
        output_types: &[ArrayType],
    ) -> Result<Vec<Array>, ProgramError> {
        outputs
            .into_iter()
            .zip(output_types)
            .map(|(array, r#type)| with_sharding_of(array, r#type))
            .collect()
    }

    /// Runs the host interpreter with `options` after specializing any scalar prefetch inputs.
    fn interpret_recorded(
        &self,
        inputs: Vec<Array>,
        options: KernelExecutionOptions<'_>,
    ) -> Result<Vec<Array>, ProgramError> {
        let (specialized, inputs, output_types) = self.specialize_for_execution(inputs)?;
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let regions = AttachedRegions::from(vec![specialized.body().clone()]);
        let driver = EagerInterpretationDriver::new(&regions);
        let value_inputs = inputs.into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>();

        let outputs = specialized
            .operation()
            .interpret_with_budget(&context, &driver, &value_inputs, &options)?
            .into_iter()
            .map(|value| match value {
                ArrayIrValue::Array(array) => Ok(array),
                _ => Err(ProgramError::MalformedProgram("kernel interpreter returned a non-array result".to_owned())),
            })
            .collect::<Result<Vec<_>, _>>()?;

        Self::restore_output_shardings(outputs, &output_types)
    }
}

impl KernelCallOperation {
    /// Evaluates and validates the in-bounds [`ArrayReferenceTransform`]s and grid coordinate [`DimensionValue`]s for
    /// every grid point in `points` once, so schedule exploration can replay many instruction orders without
    /// reinterpreting parameter mapping programs on each order.
    pub(crate) fn prepare_scheduled_windows(&self, points: &[Vec<usize>]) -> Result<ScheduledWindows, ProgramError> {
        let mut transforms = Vec::with_capacity(points.len());
        let mut coordinates = Vec::with_capacity(points.len());

        for coordinate in points {
            let point_transforms = self
                .parameters()
                .iter()
                .map(|parameter| {
                    let mapping_inputs = parameter
                        .mapping()
                        .program()
                        .input_types()
                        .iter()
                        .zip(coordinate)
                        .map(|(r#type, &index)| {
                            let ArrayIrType::Dimension(r#type) = r#type else {
                                unreachable!("validated mappings have only dimension inputs");
                            };
                            DimensionValue::new(r#type.clone(), index).map_err(ProgramError::from)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let shape = parameter.r#type().static_shape().unwrap();
                    let window = parameter
                        .mapping()
                        .evaluate(&mapping_inputs, shape.dimensions())
                        .map_err(ProgramError::custom)?;
                    Ok(window.valid_transform().clone())
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;

            let point_coordinates = self
                .coordinate_types()
                .iter()
                .zip(coordinate)
                .map(|(r#type, &index)| DimensionValue::new(r#type.clone(), index).map(ArrayIrValue::Dimension))
                .collect::<Result<Vec<_>, _>>()?;

            transforms.push(point_transforms);
            coordinates.push(point_coordinates);
        }

        Ok(ScheduledWindows { points: points.to_vec(), transforms, coordinates })
    }

    /// Qualifies and executes an attached body without relying on a previously constructed definition's summary.
    /// Scalar prefetch inputs must already have been specialized away before calling this function.
    fn interpret_with_budget<Extension, D>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
        options: &KernelExecutionOptions<'_>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError>
    where
        EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
        Extension:
            KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
        D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    {
        debug_assert!(self.prefetch_types().is_empty());

        let body = driver.region(0)?;
        let output_types = self.infer_output_types(
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
            std::slice::from_ref(body.interface()),
        )?;

        let mut scheduled_points;
        let mut generated_points;
        let (points, references): (&mut dyn Iterator<Item = Vec<usize>>, _) = match options.scheduled {
            Some(scheduled) => {
                scheduled_points = scheduled.windows.points.iter().cloned();
                (&mut scheduled_points, scheduled.references.clone())
            }
            None => {
                let extents = self.grid().static_extents().ok_or_else(|| {
                    ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })
                })?;
                let points = self.grid().points(&extents).map_err(ProgramError::custom)?;
                if let Some(maximum) = options.maximum_programs
                    && points.len() > maximum
                {
                    return Err(ProgramError::custom(KernelInterpretationError::ProgramLimit {
                        programs: points.len(),
                        maximum,
                    }));
                }
                let references = validated_kernel_references(body, self, options.qualification_budget)
                    .map_err(ProgramError::custom)?;
                generated_points = points;
                (&mut generated_points, Rc::new(references))
            }
        };

        let uninitialized = Rc::new(RefCell::new(BTreeMap::new()));

        let mut input_values = inputs.iter();
        let roots = self
            .parameters()
            .iter()
            .map(|parameter| {
                let array = match parameter.access() {
                    KernelParameterAccess::ReadOnly | KernelParameterAccess::ReadWrite => {
                        let ArrayIrValue::Array(array) = input_values.next().unwrap() else {
                            unreachable!("the validated functional signature contains only arrays");
                        };
                        array.clone()
                    }
                    KernelParameterAccess::WriteOnly => Array::uninitialized(parameter.r#type().into_owned())?,
                };
                // The body sees the physical parameter type. A placed input differs from it only in its sharding and
                // therefore shares its storage.
                let root = ArrayReference::new(with_sharding_of(array, parameter.r#type().as_ref())?);
                if parameter.access() == KernelParameterAccess::WriteOnly {
                    let addressing = ArrayAddressing::new(parameter.r#type().as_ref().clone().with_layout(None))?;
                    let element_count = addressing.element_count();
                    uninitialized.borrow_mut().insert(root.id(), (addressing, vec![false; element_count]));
                }
                Ok(root)
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;

        let seen_roots = Rc::new(RefCell::new(roots.iter().map(ArrayReference::id).collect::<BTreeSet<_>>()));
        let remaining_steps = Rc::new(Cell::new(options.maximum_steps.unwrap_or(0)));
        let provenance = Rc::new(ProvenanceState::new());
        let mut scheduled_contexts = Vec::new();
        let mut scheduled_interpreters = Vec::new();

        for (point_index, coordinate) in points.into_iter().enumerate() {
            let mut validity = BTreeMap::new();
            let mut publications = Vec::new();
            let mut parameter_roots = BTreeMap::new();

            let mut windows = match options.scheduled {
                Some(scheduled) => self
                    .parameters()
                    .iter()
                    .enumerate()
                    .zip(&roots)
                    .zip(&scheduled.windows.transforms[point_index])
                    .map(|(((parameter_index, parameter), root), transform)| {
                        let source = root.with_transform(transform.clone())?;
                        let access = ParameterRootAccess::new(
                            parameter.access(),
                            references.parameter(parameter_index).unwrap(),
                        );
                        parameter_roots.insert(source.id(), access);
                        let value = ArrayIrValue::Reference(source);
                        if value.r#type().as_ref() != &parameter.body_type() {
                            return Err(ProgramError::MalformedProgram(
                                "kernel window type differs from its declared canonical body type".to_owned(),
                            ));
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?,
                None => self
                    .parameters()
                    .iter()
                    .enumerate()
                    .zip(&roots)
                    .map(|((parameter_index, parameter), root)| {
                        let mapping_inputs = parameter
                            .mapping()
                            .program()
                            .input_types()
                            .iter()
                            .zip(&coordinate)
                            .map(|(r#type, &index)| {
                                let ArrayIrType::Dimension(r#type) = r#type else {
                                    unreachable!("validated mappings have only dimension inputs");
                                };
                                DimensionValue::new(r#type.clone(), index).map_err(ProgramError::from)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let shape = parameter.r#type().static_shape().unwrap();
                        let window = parameter
                            .mapping()
                            .evaluate(&mapping_inputs, shape.dimensions())
                            .map_err(ProgramError::custom)?;
                        let source = root.with_transform(window.valid_transform().clone())?;

                        let reference = if parameter.mapping().boundary_policy() == BoundaryPolicy::Masked {
                            let tile_type = parameter.referent_type();
                            let tile = ArrayReference::new(Array::uninitialized(tile_type.clone())?);
                            let valid_shape = source.r#type().referent().static_shape().unwrap();
                            let selected = tile.with_transform(ArrayReferenceTransform::Slice {
                                axes: valid_shape
                                    .dimensions()
                                    .iter()
                                    .map(|&extent| ArraySliceAxis::new(0, extent, 1))
                                    .collect(),
                            })?;
                            // A carried write-only window holds what the previous step along its carry axis published,
                            // so every tile loads its valid elements. The root of a write-only parameter starts with
                            // the zero bytes of uninitialized storage, so the load is deterministic, and qualification
                            // admits no read of any other write-only tile before the body writes the elements it reads.
                            copy_window(&source, &selected)?;
                            if parameter.access() == KernelParameterAccess::WriteOnly {
                                let tile_addressing = ArrayAddressing::new(tile_type.clone().with_layout(None))?;
                                let tile_count = tile_addressing.element_count();
                                uninitialized
                                    .borrow_mut()
                                    .insert(tile.id(), (tile_addressing, vec![false; tile_count]));
                                copy_window_initialization(&uninitialized, &source, &selected)?;
                            }

                            let mask_type = tile_type.clone().with_data_type(DataType::Boolean).with_layout(None);
                            let addressing = ArrayAddressing::new(mask_type.clone())?;
                            let mut index = vec![0; tile_type.rank()];
                            let mut elements = Vec::with_capacity(addressing.element_count());
                            for _ in 0..addressing.element_count() {
                                elements.push(
                                    index.iter().zip(valid_shape.dimensions()).all(|(&index, &extent)| index < extent),
                                );
                                addressing.advance_index(&mut index);
                            }
                            validity
                                .insert(tile.id(), ArrayReference::new(Array::from_elements(mask_type, &elements)?));
                            if parameter.access() != KernelParameterAccess::ReadOnly {
                                publications.push((selected, source));
                            }
                            tile
                        } else {
                            source
                        };

                        let access = ParameterRootAccess::new(
                            parameter.access(),
                            references.parameter(parameter_index).unwrap(),
                        );
                        parameter_roots.insert(reference.id(), access);
                        let value = ArrayIrValue::Reference(reference);
                        if value.r#type().as_ref() != &parameter.body_type() {
                            return Err(ProgramError::MalformedProgram(
                                "kernel window type differs from its declared canonical body type".to_owned(),
                            ));
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?,
            };

            match options.scheduled {
                Some(scheduled) => windows.extend(scheduled.windows.coordinates[point_index].iter().cloned()),
                None => windows.extend(
                    self.coordinate_types()
                        .iter()
                        .zip(&coordinate)
                        .map(|(r#type, &index)| DimensionValue::new(r#type.clone(), index).map(ArrayIrValue::Dimension))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            }

            seen_roots.borrow_mut().extend(parameter_roots.keys().copied());
            let qualified = QualifiedKernelContext {
                eager: *context,
                state: Rc::new(QualifiedKernelContextState {
                    validity,
                    parameter_roots,
                    seen_roots: seen_roots.clone(),
                    uninitialized: uninitialized.clone(),
                    references: references.clone(),
                    instruction: Cell::new(None),
                    region_scope: Cell::new(0),
                    next_region_scope: Cell::new(0),
                    region_allocations: RefCell::new(Vec::new()),
                    coordinate,
                    scheduled: options.scheduled.is_some(),
                    maximum_steps: options.maximum_steps,
                    remaining_steps: remaining_steps.clone(),
                    nan_checks: options.nan_checks,
                    infinity_checks: options.infinity_checks,
                    provenance: provenance.clone(),
                    pending_copies: RefCell::new(BTreeMap::new()),
                    trace: options.trace.clone(),
                }),
            };

            if options.scheduled.is_some() {
                debug_assert!(publications.is_empty());
                scheduled_contexts.push(qualified.clone());
                scheduled_interpreters.push(Some(RegionInterpreter::new(qualified, body, windows)?));
                continue;
            }

            qualified.validate_step(self.name())?;
            qualified.replay_region(body, windows, true)?;
            let pending = qualified.state.pending_copies.borrow().len();
            if pending != 0 {
                return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                    count: pending,
                    coordinate: qualified.state.coordinate.clone(),
                }));
            }
            for (source, destination) in publications {
                copy_window(&source, &destination)?;
                copy_window_initialization(&uninitialized, &source, &destination)?;
                uninitialized.borrow_mut().remove(&source.id());
            }
        }

        if let Some(scheduled) = options.scheduled {
            let scheduled_result = (|| -> Result<(), ProgramError> {
                let instruction_count = body.instructions().len();
                let mut started = vec![false; scheduled_interpreters.len()];
                let mut positions = vec![0; scheduled_interpreters.len()];

                for &program in scheduled.order {
                    let interpreter = scheduled_interpreters[program].take().unwrap();
                    if !started[program] {
                        interpreter.context().validate_step(self.name())?;
                        started[program] = true;
                    }
                    interpreter
                        .context()
                        .state
                        .instruction
                        .set(Some(InstructionId::new(body.id(), positions[program])));
                    positions[program] += 1;
                    let interpreter = interpreter.step()?;
                    if positions[program] == instruction_count {
                        let point_context = interpreter.context().clone();
                        let pending = point_context.state.pending_copies.borrow().len();
                        if pending != 0 {
                            return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                                count: pending,
                                coordinate: point_context.state.coordinate.clone(),
                            }));
                        }
                        interpreter.finish()?;
                        point_context.release_region_allocations(0, None)?;
                    } else {
                        scheduled_interpreters[program] = Some(interpreter);
                    }
                }

                for (program, interpreter) in scheduled_interpreters.into_iter().enumerate() {
                    let Some(interpreter) = interpreter else {
                        continue;
                    };
                    let point_context = interpreter.context().clone();
                    if !started[program] {
                        point_context.validate_step(self.name())?;
                    }
                    let pending = point_context.state.pending_copies.borrow().len();
                    if pending != 0 {
                        return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                            count: pending,
                            coordinate: point_context.state.coordinate.clone(),
                        }));
                    }
                    interpreter.finish()?;
                    point_context.release_region_allocations(0, None)?;
                }

                Ok(())
            })();

            let mut release_error = None;
            for point_context in &scheduled_contexts {
                if let Err(error) = point_context.release_region_allocations(0, None)
                    && release_error.is_none()
                {
                    release_error = Some(error);
                }
            }
            scheduled_result?;
            if let Some(error) = release_error {
                return Err(error);
            }
        }

        self.parameters()
            .iter()
            .zip(roots)
            .filter(|(parameter, _)| parameter.access() != KernelParameterAccess::ReadOnly)
            .zip(&output_types)
            .map(|((_, root), r#type)| {
                let ArrayIrType::Array(r#type) = r#type else { unreachable!("kernel results are arrays") };
                with_sharding_of(root.freeze()?, r#type).map(ArrayIrValue::Array)
            })
            .collect()
    }
}

impl<Extension> InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>
    for KernelCallOperation
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        self.infer_output_types(
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
            &driver.region_interfaces(),
        )?;

        if !self.prefetch_types().is_empty() {
            let arrays = inputs
                .iter()
                .map(|value| {
                    let ArrayIrValue::Array(array) = value else {
                        unreachable!("the validated outer signature contains only arrays");
                    };
                    array.clone()
                })
                .collect::<Vec<_>>();
            let definition = KernelDefinition::<Extension>::new(self.clone(), driver.region(0)?.to_program())
                .map_err(ProgramError::custom)?;
            return definition
                .interpret(arrays, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS)
                .map(|outputs| outputs.into_iter().map(ArrayIrValue::Array).collect());
        }

        // The body of a staged call is replayed in the simplified form that a definition of it holds, so the
        // interpretation of a program does not depend on whether that program was simplified first.
        let regions = AttachedRegions::from(vec![driver.region(0)?.to_program().into_simplified()?]);
        let driver = EagerInterpretationDriver::new(&regions);
        self.interpret_with_budget(
            context,
            &driver,
            inputs,
            &KernelExecutionOptions {
                qualification_budget: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
                maximum_programs: None,
                maximum_steps: None,
                nan_checks: false,
                infinity_checks: false,
                trace: None,
                scheduled: None,
            },
        )
    }
}

/// Precomputed in-bounds parameter window transforms and body coordinate inputs for every grid point of a launch,
/// shared across all instruction orders explored by [`KernelDefinition::interpret_interleavings`] and
/// [`KernelDefinition::interpret_random_interleavings`].
pub(crate) struct ScheduledWindows {
    /// Logical grid point coordinates in row-major order.
    points: Vec<Vec<usize>>,

    /// Validated parameter window transforms per grid point, in parameter declaration order.
    transforms: Vec<Vec<ArrayReferenceTransform>>,

    /// Checked dimension values passed after parameter references per grid point.
    coordinates: Vec<Vec<ArrayIrValue<Array>>>,
}

/// Prequalified schedule and precomputed windows for each grid point supplied by the schedule explorer for one
/// instruction order.
#[derive(Copy, Clone)]
pub(crate) struct ScheduledReplay<'o> {
    /// Row-major grid point indices scheduled at each body instruction step.
    order: &'o [usize],

    /// Validated reference summary shared across all explored orders.
    references: &'o Rc<KernelReferenceSummary>,

    /// Precomputed parameter window transforms and grid coordinate inputs for each grid point.
    windows: &'o ScheduledWindows,
}

impl<'o> ScheduledReplay<'o> {
    /// Creates a [`ScheduledReplay`] borrowing `order`, `references`, and `windows`.
    #[inline]
    pub(crate) const fn new(
        order: &'o [usize],
        references: &'o Rc<KernelReferenceSummary>,
        windows: &'o ScheduledWindows,
    ) -> Self {
        Self { order, references, windows }
    }
}

/// Internal configuration for one host kernel execution after scalar prefetch specialization.
struct KernelExecutionOptions<'o> {
    /// Qualification budget passed to [`validated_kernel_references`] when `scheduled` is [`None`].
    qualification_budget: usize,

    /// Optional hard cap on total grid points enforced before qualification with
    /// [`KernelInterpretationError::ProgramLimit`].
    maximum_programs: Option<usize>,

    /// Optional cap on operation bindings and region entries across the invocation.
    maximum_steps: Option<usize>,

    /// Whether NaN checking is enabled across bound ordinary values and in-place additive reference updates.
    nan_checks: bool,

    /// Whether infinity checking is enabled across bound ordinary values and in-place additive reference updates.
    infinity_checks: bool,

    /// Optional trace collector shared across all grid points and nested regions of the invocation.
    trace: Option<Rc<RefCell<KernelTraceState>>>,

    /// Optional prequalified instruction order and precomputed windows from the schedule explorer.
    scheduled: Option<ScheduledReplay<'o>>,
}

/// Mutable collection shared only by nested host replay contexts. It never enters semantic identity or compiled IR.
#[derive(Default)]
struct KernelTraceState {
    /// Attempted bindings collected in execution order.
    entries: Vec<KernelTraceEntry>,

    /// Stable local names for observed canonical allocation identities.
    roots: BTreeMap<ReferenceId, usize>,

    /// Optional logical grid coordinate to which recorded trace entries are restricted.
    coordinate_filter: Option<Vec<usize>>,
}

/// Private replay authority created only after the entire attached body passes initialization qualification.
/// Portable eager rules remain unchanged, and their child region driver (i.e., [`QualifiedKernelDriver`]) retains
/// this authority across recursion.
#[derive(Clone)]
struct QualifiedKernelContext<Extension: Operation<Type = ArrayIrType>> {
    /// Canonical eager arithmetic and reference semantics.
    eager: EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Shared configuration and mutable replay state for this logical grid point.
    state: Rc<QualifiedKernelContextState>,
}

impl<Extension: Operation<Type = ArrayIrType>> QualifiedKernelContext<Extension> {
    /// Charges one bounded replay step before any instruction or region entry can perform effects, and fails with a
    /// [`KernelInterpretationError::StepLimit`] when the invocation has no steps left.
    fn validate_step(&self, operation: &'static str) -> Result<(), ProgramError> {
        let Some(maximum_steps) = self.state.maximum_steps else {
            return Ok(());
        };
        let remaining = self.state.remaining_steps.get();
        if remaining == 0 {
            return Err(ProgramError::custom(KernelInterpretationError::StepLimit {
                maximum_steps,
                coordinate: self.state.coordinate.clone(),
                operation,
                provenance: self.state.provenance.current(),
            }));
        }
        self.state.remaining_steps.set(remaining - 1);
        Ok(())
    }

    /// Validates that `values` contain no NaN when `nan_checks` is enabled and no infinity when `infinity_checks` is
    /// enabled, inspecting only elements where `active_mask` is `true` when supplied.
    fn validate_numerical(
        &self,
        operation: &'static str,
        position: &'static str,
        values: &[ArrayIrValue<Array>],
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        if !self.state.nan_checks && !self.state.infinity_checks {
            return Ok(());
        }

        for (value, array) in values.iter().enumerate() {
            let ArrayIrValue::Array(array) = array else {
                continue;
            };
            let data_type = array.r#type().data_type();
            if !data_type.is_floating_point() && !data_type.is_complex() {
                continue;
            }

            // Diagnostic widening must not inherit byte strides sized for a narrower element representation.
            let array =
                Array::from_logical_bytes(array.r#type().into_owned().with_layout(None), &array.logical_bytes())?;
            if data_type.is_floating_point() {
                for (element, scalar) in array.converted_to(DataType::F64)?.elements::<f64>()?.into_iter().enumerate() {
                    if active_mask.is_some_and(|mask| !mask[element]) {
                        continue;
                    }
                    if self.state.nan_checks && scalar.is_nan() {
                        return Err(ProgramError::custom(KernelInterpretationError::Nan {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.state.coordinate.clone(),
                            provenance: self.state.provenance.current(),
                        }));
                    }
                    if self.state.infinity_checks && scalar.is_infinite() {
                        return Err(ProgramError::custom(KernelInterpretationError::Infinity {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.state.coordinate.clone(),
                            provenance: self.state.provenance.current(),
                        }));
                    }
                }
            } else if data_type.is_complex() {
                for (element, scalar) in
                    array.converted_to(DataType::C128)?.elements::<Complex<f64>>()?.into_iter().enumerate()
                {
                    if active_mask.is_some_and(|mask| !mask[element]) {
                        continue;
                    }
                    if self.state.nan_checks && (scalar.re.is_nan() || scalar.im.is_nan()) {
                        return Err(ProgramError::custom(KernelInterpretationError::Nan {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.state.coordinate.clone(),
                            provenance: self.state.provenance.current(),
                        }));
                    }
                    if self.state.infinity_checks && (scalar.re.is_infinite() || scalar.im.is_infinite()) {
                        return Err(ProgramError::custom(KernelInterpretationError::Infinity {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.state.coordinate.clone(),
                            provenance: self.state.provenance.current(),
                        }));
                    }
                }
            }
        }

        Ok(())
    }

    /// Validates that none of the reference accesses of `operation` consume a kernel parameter reference or violate
    /// the [`ParameterRootAccess`] allowance of a read-only, statically unmutated, or statically atomic-only kernel
    /// parameter reference.
    fn validate_parameter_accesses(
        &self,
        operation: &KernelOperation<Extension>,
        reported_name: &'static str,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
    ) -> Result<(), ProgramError> {
        for (input_index, mode) in operation.effects().reference_accesses() {
            let Some(reference) = selected_references.get(&input_index) else {
                continue;
            };
            let Some(&access) = self.state.parameter_roots.get(&reference.id()) else {
                continue;
            };
            if mode.is_consuming() {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{reported_name}` cannot consume a kernel parameter reference",
                )));
            }
            match access {
                ParameterRootAccess::ReadOnly => {
                    if mode != ReferenceAccessMode::Read {
                        return Err(ProgramError::MalformedProgram(format!(
                            "`{reported_name}` cannot mutate a read-only kernel parameter reference",
                        )));
                    }
                }
                ParameterRootAccess::Unmutated => {
                    if mode != ReferenceAccessMode::Read {
                        return Err(ProgramError::MalformedProgram(format!(
                            "`{reported_name}` cannot mutate an unmutated kernel parameter reference",
                        )));
                    }
                }
                ParameterRootAccess::AtomicOnly => {
                    if mode != ReferenceAccessMode::AtomicAccumulate {
                        return Err(ProgramError::MalformedProgram(format!(
                            "`{reported_name}` can only atomically accumulate into an atomic-only kernel parameter \
                             reference",
                        )));
                    }
                }
                ParameterRootAccess::Mutable => {}
            }
        }
        Ok(())
    }

    /// Validates that no unmasked reading or read-modify-write access of `operation` touches invalid padding elements
    /// of a masked parameter tile. Pure writes may fill private padding because only valid coordinates are published.
    fn validate_unmasked_window_accesses(
        &self,
        operation: &KernelOperation<Extension>,
        reported_name: &'static str,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
    ) -> Result<(), ProgramError> {
        for (input_index, mode) in operation.effects().reference_accesses() {
            if mode != ReferenceAccessMode::Write
                && let Some(reference) = selected_references.get(&input_index)
                && let Some(validity) = self.window_validity(reference)?
                && validity.elements::<bool>()?.iter().any(|valid| !valid)
            {
                return Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess { operation: reported_name }));
            }
        }
        Ok(())
    }

    /// Validates that none of the reference inputs of `operation` touch a pending completion token, except at
    /// `completion_input_index`, and none of its reference accesses conflict with any active source or destination
    /// reservation in `pending_copies`.
    fn validate_reservations(
        &self,
        operation: &KernelOperation<Extension>,
        reported_name: &'static str,
        inputs: &[ArrayIrValue<Array>],
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        completion_input_index: Option<usize>,
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        let pending_copies = self.state.pending_copies.borrow();
        if pending_copies.is_empty() {
            return Ok(());
        }

        for (input_index, input) in inputs.iter().enumerate() {
            if completion_input_index == Some(input_index) {
                continue;
            }
            if let ArrayIrValue::Reference(reference) = input
                && pending_copies.contains_key(&reference.id())
            {
                return Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                    operation: reported_name,
                    token: reference.id(),
                }));
            }
        }

        for (input_index, mode) in operation.effects().reference_accesses() {
            if completion_input_index == Some(input_index) {
                continue;
            }
            let Some(reference) = selected_references.get(&input_index) else {
                continue;
            };

            let access_axes = reference.root_slice_axes().unwrap();
            for (&token, pending) in pending_copies.iter() {
                for (reserved_id, reserved_axes, reserved_mode) in &pending.reservations {
                    if *reserved_id != reference.id() {
                        continue;
                    }
                    let conflicts = mode.is_consuming()
                        || ((*reserved_mode != ReferenceAccessMode::Read || mode != ReferenceAccessMode::Read)
                            && access_overlaps_reservation(reference, &access_axes, active_mask, reserved_axes));
                    if conflicts {
                        return Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                            operation: reported_name,
                            token,
                        }));
                    }
                }
            }
        }

        Ok(())
    }

    /// Registers `id` as an initially uninitialized storage root with logical shape taken from `referent`.
    fn register_uninitialized(&self, id: ReferenceId, referent: &ArrayType) -> Result<(), ProgramError> {
        let addressing = ArrayAddressing::new(referent.clone().with_layout(None))?;
        let element_count = addressing.element_count();
        self.state.uninitialized.borrow_mut().insert(id, (addressing, vec![false; element_count]));
        Ok(())
    }

    /// Validates that every element selected by `reference`, restricted to `active_mask` when supplied, has been
    /// initialized, failing with [`KernelInterpretationError::UninitializedRead`] otherwise.
    fn validate_initialized(
        &self,
        operation: &'static str,
        reference: &ArrayReference<Array>,
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        let uninitialized = self.state.uninitialized.borrow();
        let Some((addressing, initialized)) = uninitialized.get(&reference.id()) else {
            return Ok(());
        };

        let axes = reference.root_slice_axes().unwrap();
        let mut mask_offset = 0;
        for range in addressing.ranges(&axes)? {
            for element in range.elements() {
                let active = active_mask.is_none_or(|mask| mask[mask_offset]);
                mask_offset += 1;
                if active && !initialized[element] {
                    return Err(ProgramError::custom(KernelInterpretationError::UninitializedRead { operation }));
                }
            }
        }

        Ok(())
    }

    /// Marks every element selected by `reference`, restricted to `active_mask` when supplied, as initialized.
    fn mark_initialized(
        &self,
        reference: &ArrayReference<Array>,
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        let mut uninitialized = self.state.uninitialized.borrow_mut();
        let Some((addressing, initialized)) = uninitialized.get_mut(&reference.id()) else {
            return Ok(());
        };

        let axes = reference.root_slice_axes().unwrap();
        let mut mask_offset = 0;
        for range in addressing.ranges(&axes)? {
            for element in range.elements() {
                let active = active_mask.is_none_or(|mask| mask[mask_offset]);
                mask_offset += 1;
                if active {
                    initialized[element] = true;
                }
            }
        }

        Ok(())
    }

    /// Marks every element selected by `axes` within root `id` as initialized.
    fn mark_axes_initialized(&self, id: ReferenceId, axes: &[ArraySliceAxis]) -> Result<(), ProgramError> {
        let mut uninitialized = self.state.uninitialized.borrow_mut();
        let Some((addressing, initialized)) = uninitialized.get_mut(&id) else {
            return Ok(());
        };

        for range in addressing.ranges(axes)? {
            for element in range.elements() {
                initialized[element] = true;
            }
        }

        Ok(())
    }

    /// Projects a tile's validity through the same canonical transforms as the accessed reference. This includes
    /// indexed axes and nested slices. The mask has the same shape but owns independent immutable Boolean storage.
    fn window_validity(&self, reference: &ArrayReference<Array>) -> Result<Option<Array>, ProgramError> {
        let Some(validity) = self.state.validity.get(&reference.id()) else {
            return Ok(None);
        };
        let mut selected = validity.clone();
        for transform in reference.path().transforms() {
            selected = selected.with_transform(transform.clone())?;
        }
        selected.read().map(Some)
    }

    /// Validates that `token` is a live root completion reference in `pending_copies` started in the active region
    /// scope that admits a commit when `commit` is `true`, or otherwise a wait of `operation` under `protocol` (i.e.,
    /// [`None`] for the portable wait), without mutating `pending_copies`.
    fn validate_completion(
        &self,
        operation: &'static str,
        token: &ArrayReference<Array>,
        protocol: Option<KernelExtensionCompletionProtocol>,
        commit: bool,
    ) -> Result<(), ProgramError> {
        if !token.is_storage_root() {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation}` completion token must be a storage root reference",
            )));
        }

        let pending_copies = self.state.pending_copies.borrow();
        let pending = pending_copies
            .get(&token.id())
            .ok_or_else(|| ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() }))?;

        if pending.region_scope != self.state.region_scope.get()
            || !is_completion_compatible(pending.protocol, pending.committed, protocol, commit)
        {
            return Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation,
                token: token.id(),
            }));
        }
        drop(pending_copies);

        drop(token.lock_storage()?);
        Ok(())
    }

    /// Applies a commit when `commit` is `true`, or otherwise a wait of `operation` that follows `protocol` (i.e.,
    /// [`None`] for the portable wait), to the pending completion of `token`, after checking that it follows the
    /// protocol and region scope of the producer of the token. A commit only records that it observed the token, and a
    /// wait removes and returns the pending completion so that the caller can publish its deferred writes.
    fn complete(
        &self,
        operation: &'static str,
        token: &ArrayReference<Array>,
        protocol: Option<KernelExtensionCompletionProtocol>,
        commit: bool,
    ) -> Result<Option<PendingCopy>, ProgramError> {
        self.validate_completion(operation, token, protocol, commit)?;
        let mut pending_copies = self.state.pending_copies.borrow_mut();
        if commit {
            pending_copies.get_mut(&token.id()).unwrap().committed = true;
            return Ok(None);
        }
        Ok(pending_copies.remove(&token.id()))
    }

    /// Executes `operation` against `inputs` and `regions` after tracing, step charging, view resolution, and input
    /// numerical checks have succeeded, reporting diagnostics under `reported_name`. `verified_regions` records
    /// whether `regions` belong to the verified body of this invocation rather than a program built by a rule.
    fn execute(
        &self,
        operation: &KernelOperation<Extension>,
        reported_name: &'static str,
        regions: &AttachedRegions<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[ArrayIrValue<Array>],
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        verified_regions: bool,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError>
    where
        EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
        Extension:
            KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    {
        for input in inputs {
            if let ArrayIrValue::Reference(reference) = input {
                self.state.seen_roots.borrow_mut().insert(reference.id());
            }
        }
        operation.validate_region_interfaces(&regions.region_interfaces())?;
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let driver =
            QualifiedKernelDriver { context: self, regions, operation: reported_name, verified: verified_regions };

        match operation {
            KernelOperation::Portable(portable) => {
                if is_unsupported_portable_operation(portable) {
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "kernel interpretation does not support `{reported_name}` inside a kernel body",
                        ),
                    });
                }
                if let ArrayIrOperation::While(while_operation) = portable
                    && while_operation.iteration_bound().is_none()
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` inside a kernel body requires an iteration bound",
                    )));
                }
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(operation, reported_name, selected_references)?;
                if self.state.scheduled {
                    for (input_index, mode) in operation.effects().reference_accesses() {
                        if mode == ReferenceAccessMode::AtomicAccumulate
                            && selected_references[&input_index]
                                .r#type()
                                .referent()
                                .element_count()?
                                .is_none_or(|count| count > 1)
                        {
                            return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                reason: "non-scalar atomic updates",
                            }));
                        }
                    }
                }
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                for (input_index, mode) in operation.effects().reference_accesses() {
                    if mode != ReferenceAccessMode::Write {
                        self.validate_initialized(reported_name, selected_references.get(&input_index).unwrap(), None)?;
                    }
                }

                let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                for output in &outputs {
                    if let ArrayIrValue::Reference(reference) = output {
                        self.state.seen_roots.borrow_mut().insert(reference.id());
                    }
                }

                for (input_index, mode) in operation.effects().reference_accesses() {
                    let reference = selected_references.get(&input_index).unwrap();
                    if mode == ReferenceAccessMode::Consume {
                        self.state.uninitialized.borrow_mut().remove(&reference.id());
                        self.state.region_allocations.borrow_mut().retain(|(_, allocation, reclaim_seen_root)| {
                            if allocation.id() == reference.id() {
                                if *reclaim_seen_root {
                                    self.state.seen_roots.borrow_mut().remove(&reference.id());
                                }
                                false
                            } else {
                                true
                            }
                        });
                    } else if mode != ReferenceAccessMode::Read {
                        self.mark_initialized(reference, None)?;
                    }
                }

                if (self.state.nan_checks || self.state.infinity_checks)
                    && matches!(
                        portable,
                        ArrayIrOperation::ReferenceAddUpdate(_) | ArrayIrOperation::ReferenceAtomicAddUpdate(_),
                    )
                {
                    let updated = selected_references.get(&0).unwrap().read()?;
                    self.validate_numerical(reported_name, "output", &[ArrayIrValue::Array(updated)], None)?;
                }

                Ok(outputs)
            }
            KernelOperation::Call(_) => Err(ProgramError::UnsupportedOperation {
                message: format!("kernel interpretation does not support `{reported_name}` inside a kernel body"),
            }),
            KernelOperation::Scratch(scratch) => {
                scratch.infer_output_types(&input_types, &[])?;
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                let storage = Array::uninitialized(scratch.referent().clone())?;
                let reference = ArrayReference::new(storage);
                let weak = reference.downgrade().expect("a newly allocated scratch reference is a root");
                self.state.seen_roots.borrow_mut().insert(reference.id());
                self.register_uninitialized(reference.id(), scratch.referent())?;
                self.state.region_allocations.borrow_mut().push((self.state.region_scope.get(), weak, true));
                Ok(vec![ArrayIrValue::Reference(reference)])
            }
            KernelOperation::TileLoad(tile_load) => {
                tile_load.infer_output_types(&input_types, &[])?;
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(operation, reported_name, selected_references)?;
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;

                let source = selected_references.get(&0).unwrap();
                let rank = tile_load.block_shape().len();
                let source_type = source.r#type();
                let shape = source_type.referent().static_shape().unwrap();
                let mut axes = Vec::with_capacity(rank);
                for (axis, ((start, &block), &extent)) in
                    inputs[1..rank + 1].iter().zip(tile_load.block_shape()).zip(shape.dimensions()).enumerate()
                {
                    let ArrayIrValue::Dimension(start) = start else { unreachable!() };
                    let slice = tile_load
                        .boundary_policy()
                        .window_axis(axis, start.extent(), block, extent)
                        .map_err(ProgramError::custom)?;
                    axes.push(slice);
                }
                let clipped = source.with_transform(ArrayReferenceTransform::Slice { axes })?;
                self.validate_initialized(reported_name, &clipped, None)?;

                operation.interpret(&self.eager, &driver, inputs)
            }
            KernelOperation::TileStore(tile_store) => {
                tile_store.infer_output_types(&input_types, &[])?;
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;

                let outputs = operation.interpret(&self.eager, &driver, inputs)?;

                let destination = selected_references.get(&0).unwrap();
                let rank = tile_store.block_shape().len();
                let destination_type = destination.r#type();
                let shape = destination_type.referent().static_shape().unwrap();
                let axes = inputs[1..rank + 1]
                    .iter()
                    .zip(tile_store.block_shape())
                    .zip(shape.dimensions())
                    .enumerate()
                    .map(|(axis, ((start, &block), &extent))| {
                        let ArrayIrValue::Dimension(start) = start else { unreachable!() };
                        tile_store
                            .boundary_policy()
                            .window_axis(axis, start.extent(), block, extent)
                            .map_err(ProgramError::custom)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if axes.iter().any(|axis| axis.size() == 0) {
                    let ArrayIrValue::Reference(destination_base) = &inputs[0] else { unreachable!() };
                    validate_live_reference(destination_base, destination)?;
                } else {
                    let clipped = destination.with_transform(ArrayReferenceTransform::Slice { axes })?;
                    self.mark_initialized(&clipped, None)?;
                }

                Ok(outputs)
            }
            KernelOperation::AsyncCopy(_) => {
                operation.infer_output_types(&input_types, &[])?;
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(operation, reported_name, selected_references)?;
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;

                let source = selected_references.get(&0).unwrap();
                let destination = selected_references.get(&1).unwrap();
                let ArrayIrValue::Reference(destination_base) = &inputs[1] else { unreachable!() };
                let reservations = vec![
                    (source.id(), source.root_slice_axes().unwrap(), ReferenceAccessMode::Read),
                    (destination.id(), destination.root_slice_axes().unwrap(), ReferenceAccessMode::Write),
                ];
                validate_disjoint_reservations(reported_name, &reservations)?;
                self.validate_initialized(reported_name, source, None)?;

                let captured = source.read()?;
                validate_live_reference(destination_base, destination)?;
                let token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                self.state.seen_roots.borrow_mut().insert(token.id());
                self.state.pending_copies.borrow_mut().insert(
                    token.id(),
                    PendingCopy {
                        protocol: None,
                        committed: false,
                        region_scope: self.state.region_scope.get(),
                        reservations,
                        copy: Some((captured, destination.clone())),
                    },
                );
                Ok(vec![ArrayIrValue::Reference(token)])
            }
            KernelOperation::Wait(_) => {
                operation.infer_output_types(&input_types, &[])?;
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                self.validate_reservations(operation, reported_name, inputs, selected_references, Some(0), None)?;
                let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };
                let Some(pending) = self.complete(reported_name, token, None, false)? else {
                    unreachable!("a portable wait completes only a portable copy");
                };
                let Some((source, destination)) = &pending.copy else {
                    unreachable!("a portable wait completes only a portable copy");
                };
                let publish =
                    Array::from_logical_bytes(destination.r#type().referent().clone(), &source.logical_bytes())
                        .and_then(|value| destination.write(value));
                if let Err(error) = publish {
                    self.state.pending_copies.borrow_mut().insert(token.id(), pending);
                    return Err(error);
                }
                self.mark_initialized(destination, None)?;
                token.freeze()?;
                // The interpreter minted this token and retires it here, so its identity leaves `seen_roots` as the
                // identities of portable scratch roots do.
                self.state.seen_roots.borrow_mut().remove(&token.id());
                Ok(vec![])
            }
            KernelOperation::MaskedLoad(_)
            | KernelOperation::MaskedStore(_)
            | KernelOperation::MaskedSwap(_)
            | KernelOperation::MaskedAtomicAddUpdate(_) => {
                operation.infer_output_types(&input_types, &regions.region_interfaces())?;
                self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                let reference = selected_references.get(&0).unwrap();
                if self.state.scheduled
                    && matches!(operation, KernelOperation::MaskedAtomicAddUpdate(_))
                    && reference.r#type().referent().element_count()?.is_none_or(|count| count > 1)
                {
                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                        reason: "non-scalar atomic updates",
                    }));
                }

                let mask_index = if matches!(operation, KernelOperation::MaskedLoad(_)) { 1 } else { 2 };
                let ArrayIrValue::Array(mask) = &inputs[mask_index] else { unreachable!() };
                let mut effective_mask = mask.elements::<bool>()?;
                let mut adjusted_inputs = None;
                if let Some(validity) = self.window_validity(reference)? {
                    effective_mask = effective_mask
                        .into_iter()
                        .zip(validity.elements::<bool>()?)
                        .map(|(requested, valid)| requested && valid)
                        .collect();
                    let mut updated_inputs = inputs.to_vec();
                    updated_inputs[mask_index] =
                        ArrayIrValue::Array(Array::from_elements(mask.r#type().into_owned(), &effective_mask)?);
                    adjusted_inputs = Some(updated_inputs);
                }

                self.validate_reservations(
                    operation,
                    reported_name,
                    inputs,
                    selected_references,
                    None,
                    Some(&effective_mask),
                )?;
                if !matches!(operation, KernelOperation::MaskedStore(_)) {
                    self.validate_initialized(reported_name, reference, Some(&effective_mask))?;
                }

                let outputs =
                    operation.interpret(&self.eager, &driver, adjusted_inputs.as_deref().unwrap_or(inputs))?;

                if !matches!(operation, KernelOperation::MaskedLoad(_)) {
                    self.mark_initialized(reference, Some(&effective_mask))?;
                }
                if matches!(operation, KernelOperation::MaskedAtomicAddUpdate(_))
                    && (self.state.nan_checks || self.state.infinity_checks)
                    && effective_mask.iter().any(|&active| active)
                {
                    let updated = reference.read()?;
                    self.validate_numerical(
                        reported_name,
                        "output",
                        &[ArrayIrValue::Array(updated)],
                        Some(&effective_mask),
                    )?;
                }

                Ok(outputs)
            }
            KernelOperation::WindowMask(window_mask) => {
                // The mask is the recorded validity of the tile that the reference views, restricted to that view,
                // and every element of a live reference without recorded validity is valid.
                self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                let output_types = window_mask.infer_output_types(&input_types, &[])?;
                let (ArrayIrValue::Reference(base_reference), [ArrayIrType::Array(output_type)]) =
                    (&inputs[0], output_types.as_slice())
                else {
                    unreachable!("`{WINDOW_MASK_OPERATION_NAME}` type inference admits only array references");
                };
                let reference = base_reference.with_transforms(window_mask.transforms(), &inputs[1..])?;
                validate_live_reference(base_reference, &reference)?;
                let mask = match self.window_validity(&reference)? {
                    Some(validity) => Array::from_logical_bytes(output_type.clone(), &validity.logical_bytes())?,
                    None => {
                        let count = ArrayAddressing::new(output_type.clone())?.element_count();
                        Array::from_elements(output_type.clone(), &vec![true; count])?
                    }
                };
                Ok(vec![ArrayIrValue::Array(mask)])
            }
            KernelOperation::Extension(extension) => {
                if regions.region_count() != 0 {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` cannot carry nested regions inside a kernel body",
                    )));
                }
                let expected_output_types = operation.infer_output_types(&input_types, &[])?;
                let semantics = extension.memory_semantics()?;
                validate_extension_declarations(
                    reported_name,
                    extension,
                    semantics,
                    &input_types,
                    &expected_output_types,
                )?;
                if !matches!(semantics, KernelExtensionMemorySemantics::Release { .. }) {
                    self.validate_parameter_accesses(operation, reported_name, selected_references)?;
                    self.validate_unmasked_window_accesses(operation, reported_name, selected_references)?;
                }
                if self.state.scheduled {
                    match extension.replay_cost() {
                        None => {
                            return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                reason: "extension operations of unknown replay cost",
                            }));
                        }
                        Some(0) => {
                            return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                reason: "extension operations without a positive replay cost",
                            }));
                        }
                        Some(_) => {}
                    }
                }
                let completion = |input_index: usize| match inputs.get(input_index) {
                    Some(ArrayIrValue::Reference(token)) => Ok(token),
                    _ => Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` has no completion reference input {input_index}",
                    ))),
                };
                let snapshot_live_inputs = |consumed_input_index: Option<usize>| -> Result<Vec<_>, ProgramError> {
                    let mut live_inputs = Vec::new();
                    for (input_index, input) in inputs.iter().enumerate() {
                        if consumed_input_index == Some(input_index) {
                            continue;
                        }
                        if let ArrayIrValue::Reference(reference) = input {
                            let selected = selected_references.get(&input_index).unwrap_or(reference);
                            validate_live_reference(reference, selected)?;
                            live_inputs.push((input_index, reference));
                        }
                    }
                    Ok(live_inputs)
                };
                let validate_unconsumed_inputs = |live_inputs: Vec<(usize, &ArrayReference<Array>)>| {
                    for (input_index, reference) in live_inputs {
                        if validate_live_reference(reference, reference).is_err() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` cannot consume reference input {input_index}",
                            )));
                        }
                    }
                    Ok(())
                };

                match semantics {
                    KernelExtensionMemorySemantics::Synchronous => {
                        if self.state.scheduled {
                            for (input_index, mode) in operation.effects().reference_accesses() {
                                if mode == ReferenceAccessMode::AtomicAccumulate
                                    && selected_references[&input_index]
                                        .r#type()
                                        .referent()
                                        .element_count()?
                                        .is_none_or(|count| count > 1)
                                {
                                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                        reason: "non-scalar atomic updates",
                                    }));
                                }
                            }
                        }
                        self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                        for (input_index, mode) in operation.effects().reference_accesses() {
                            if mode != ReferenceAccessMode::Write {
                                self.validate_initialized(
                                    reported_name,
                                    selected_references.get(&input_index).unwrap(),
                                    None,
                                )?;
                            }
                        }

                        let live_inputs = snapshot_live_inputs(None)?;
                        let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                        let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                        validate_unconsumed_inputs(live_inputs)?;
                        for (output_index, output) in outputs.iter().enumerate() {
                            let Some(input_index) = extension.reference_output_identity_input(output_index) else {
                                continue;
                            };
                            let (ArrayIrValue::Reference(output_reference), ArrayIrValue::Reference(input_reference)) =
                                (output, &inputs[input_index])
                            else {
                                unreachable!("validated synchronous alias pairs reference inputs and outputs");
                            };
                            if output_reference.id() != input_reference.id()
                                || output_reference.path() != input_reference.path()
                            {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "`{reported_name}` output {output_index} must alias reference input \
                                     {input_index} with the same root and path",
                                )));
                            }
                        }

                        for (input_index, mode) in operation.effects().reference_accesses() {
                            if mode != ReferenceAccessMode::Read {
                                self.mark_initialized(selected_references.get(&input_index).unwrap(), None)?;
                            }
                        }
                        Ok(outputs)
                    }
                    KernelExtensionMemorySemantics::Allocation { output_index } => {
                        self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                        let live_inputs = snapshot_live_inputs(None)?;
                        let outputs = operation.interpret(&self.eager, &driver, inputs)?;

                        let Some(ArrayIrValue::Reference(allocation)) = outputs.get(output_index) else {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` has no allocated reference output {output_index}",
                            )));
                        };
                        let referent = allocation.r#type().referent().clone();
                        if !allocation.is_storage_root()
                            || matches!(referent.data_type(), DataType::Token | DataType::Zero)
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` allocation output {output_index} must be a storage root physical \
                                 array reference",
                            )));
                        }
                        ArrayAddressing::new(referent.clone())?;
                        if allocation.lock_storage().is_err() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` allocation output {output_index} must be a live storage root \
                                 reference",
                            )));
                        }
                        let allocation_id = allocation.id();
                        let allocation_weak =
                            allocation.downgrade().expect("a validated storage root can be downgraded");
                        if self.state.parameter_roots.contains_key(&allocation_id)
                            || self.state.uninitialized.borrow().contains_key(&allocation_id)
                            || self.state.pending_copies.borrow().contains_key(&allocation_id)
                            || self.state.seen_roots.borrow().contains(&allocation_id)
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` allocation output {output_index} must be a fresh storage root \
                                 reference",
                            )));
                        }

                        let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                        validate_unconsumed_inputs(live_inputs)?;
                        self.state.seen_roots.borrow_mut().insert(allocation_id);
                        self.register_uninitialized(allocation_id, &referent)?;
                        self.state.region_allocations.borrow_mut().push((
                            self.state.region_scope.get(),
                            allocation_weak,
                            false,
                        ));
                        Ok(outputs)
                    }
                    KernelExtensionMemorySemantics::Asynchronous { completion_output_index, protocol } => {
                        if self.state.scheduled {
                            for (input_index, mode) in operation.effects().reference_accesses() {
                                let reference = &selected_references[&input_index];
                                if self.state.parameter_roots.get(&reference.id())
                                    == Some(&ParameterRootAccess::AtomicOnly)
                                {
                                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                        reason: "asynchronous extension atomic-only parameter accesses",
                                    }));
                                }
                                if mode == ReferenceAccessMode::AtomicAccumulate
                                    && reference.r#type().referent().element_count()?.is_none_or(|count| count > 1)
                                {
                                    return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                                        reason: "non-scalar atomic updates",
                                    }));
                                }
                            }
                        }
                        self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;

                        let reservations = operation
                            .effects()
                            .reference_accesses()
                            .map(|(input_index, mode)| {
                                let reference = selected_references.get(&input_index).unwrap();
                                (reference.id(), reference.root_slice_axes().unwrap(), mode)
                            })
                            .collect::<Vec<_>>();
                        validate_disjoint_reservations(reported_name, &reservations)?;
                        for (input_index, mode) in operation.effects().reference_accesses() {
                            if mode != ReferenceAccessMode::Write {
                                self.validate_initialized(
                                    reported_name,
                                    selected_references.get(&input_index).unwrap(),
                                    None,
                                )?;
                            }
                        }

                        let live_inputs = snapshot_live_inputs(None)?;
                        let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                        let Some(ArrayIrValue::Reference(token)) = outputs.get(completion_output_index) else {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` has no completion reference output {completion_output_index}",
                            )));
                        };
                        if !token.is_storage_root() || token.r#type().referent() != &ArrayType::scalar(DataType::Token)
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` completion output {completion_output_index} must be a storage root \
                                 scalar token reference",
                            )));
                        }
                        if token.lock_storage().is_err() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` completion output {completion_output_index} must be a live token \
                                 reference",
                            )));
                        }
                        let token_id = token.id();
                        if self.state.parameter_roots.contains_key(&token_id)
                            || self.state.uninitialized.borrow().contains_key(&token_id)
                            || self.state.pending_copies.borrow().contains_key(&token_id)
                            || self.state.seen_roots.borrow().contains(&token_id)
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` completion output {completion_output_index} must be a fresh token \
                                 reference",
                            )));
                        }

                        let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                        validate_unconsumed_inputs(live_inputs)?;
                        self.state.seen_roots.borrow_mut().insert(token_id);
                        self.state.pending_copies.borrow_mut().insert(
                            token_id,
                            PendingCopy {
                                protocol: Some(protocol),
                                committed: false,
                                region_scope: self.state.region_scope.get(),
                                reservations,
                                copy: None,
                            },
                        );
                        Ok(outputs)
                    }
                    KernelExtensionMemorySemantics::Commit { completion_input_index, protocol } => {
                        let token = completion(completion_input_index)?;
                        if selected_references.get(&completion_input_index).is_some_and(|view| !view.is_storage_root())
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` completion token must be a storage root reference",
                            )));
                        }
                        self.validate_reservations(
                            operation,
                            reported_name,
                            inputs,
                            selected_references,
                            Some(completion_input_index),
                            None,
                        )?;
                        self.validate_completion(reported_name, token, Some(protocol), true)?;

                        let live_inputs = snapshot_live_inputs(Some(completion_input_index))?;
                        let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                        let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                        if token.lock_storage().is_err() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` cannot consume its completion token reference",
                            )));
                        }
                        validate_unconsumed_inputs(live_inputs)?;
                        self.complete(reported_name, token, Some(protocol), true)?;
                        Ok(outputs)
                    }
                    KernelExtensionMemorySemantics::Wait { completion_input_index, protocol } => {
                        let token = completion(completion_input_index)?;
                        if selected_references.get(&completion_input_index).is_some_and(|view| !view.is_storage_root())
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` completion token must be a storage root reference",
                            )));
                        }
                        self.validate_reservations(
                            operation,
                            reported_name,
                            inputs,
                            selected_references,
                            Some(completion_input_index),
                            None,
                        )?;
                        self.validate_completion(reported_name, token, Some(protocol), false)?;
                        let live_inputs = snapshot_live_inputs(Some(completion_input_index))?;
                        let pending = self.complete(reported_name, token, Some(protocol), false)?.unwrap();

                        let outputs = match operation.interpret(&self.eager, &driver, inputs).and_then(|outputs| {
                            let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                            validate_unconsumed_inputs(live_inputs)?;
                            if let Err(error) = token.freeze()
                                && error.downcast_custom::<ReferenceError>() != Some(&ReferenceError::Frozen)
                            {
                                return Err(error);
                            }
                            Ok(outputs)
                        }) {
                            Ok(outputs) => outputs,
                            Err(error) => {
                                self.state.pending_copies.borrow_mut().insert(token.id(), pending);
                                return Err(error);
                            }
                        };

                        for (reserved_id, reserved_axes, reserved_mode) in &pending.reservations {
                            if *reserved_mode != ReferenceAccessMode::Read {
                                self.mark_axes_initialized(*reserved_id, reserved_axes)?;
                            }
                        }
                        Ok(outputs)
                    }
                    KernelExtensionMemorySemantics::Release { input_index } => {
                        let Some(ArrayIrValue::Reference(allocation)) = inputs.get(input_index) else {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` has no released reference input {input_index}",
                            )));
                        };
                        let selected = selected_references.get(&input_index).unwrap_or(allocation);
                        if !allocation.is_storage_root() || !selected.is_storage_root() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` released reference must be a storage root reference",
                            )));
                        }
                        if self.state.parameter_roots.contains_key(&allocation.id()) {
                            return Err(ProgramError::MalformedProgram(format!(
                                "`{reported_name}` cannot release a kernel parameter reference",
                            )));
                        }

                        self.validate_reservations(operation, reported_name, inputs, selected_references, None, None)?;
                        if matches!(allocation.r#type().referent().data_type(), DataType::Token | DataType::Zero) {
                            return Err(ProgramError::MalformedProgram(format!(
                                "extension `{reported_name}` release requires a physical non-token allocation",
                            )));
                        }
                        for (other_index, input) in inputs.iter().enumerate() {
                            if other_index != input_index
                                && let ArrayIrValue::Reference(other) = input
                                && other.id() == allocation.id()
                            {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "`{reported_name}` cannot use and release the same reference in one instruction",
                                )));
                            }
                        }
                        drop(allocation.lock_storage()?);
                        let live_inputs = snapshot_live_inputs(Some(input_index))?;
                        let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                        let outputs = validate_extension_outputs(reported_name, outputs, &expected_output_types)?;
                        validate_unconsumed_inputs(live_inputs)?;
                        if let Err(error) = allocation.freeze()
                            && error.downcast_custom::<ReferenceError>() != Some(&ReferenceError::Frozen)
                        {
                            return Err(error);
                        }
                        self.state.uninitialized.borrow_mut().remove(&allocation.id());
                        self.state
                            .region_allocations
                            .borrow_mut()
                            .retain(|(_, tracked, _)| tracked.id() != allocation.id());
                        Ok(outputs)
                    }
                }
            }
        }
    }

    /// Replays `region` one instruction at a time, recording each instruction when `verified` is `true` so that
    /// [`Context::bind`] can apply its validated swap lowering even when replay renames type identities into a fresh
    /// arena, scoping pending copies and local allocations to a fresh region scope, and restoring both the enclosing
    /// instruction and region scope on exit whether replay succeeds or fails.
    fn replay_region(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: Vec<ArrayIrValue<Array>>,
        verified: bool,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError>
    where
        Self: Context<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
    {
        let enclosing_instruction = self.state.instruction.get();
        let enclosing_scope = self.state.region_scope.get();
        let current_scope = self.state.next_region_scope.get() + 1;
        self.state.next_region_scope.set(current_scope);
        self.state.region_scope.set(current_scope);

        let result = (|| {
            let mut interpreter = RegionInterpreter::new(self.clone(), region, inputs)?;
            for index in 0..region.instructions().len() {
                self.state.instruction.set(verified.then(|| InstructionId::new(region.id(), index)));
                interpreter = interpreter.step()?;
            }
            let outputs = interpreter.finish()?;
            let leaked = self
                .state
                .pending_copies
                .borrow()
                .values()
                .filter(|pending| pending.region_scope == current_scope)
                .count();
            if leaked != 0 {
                return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                    count: leaked,
                    coordinate: self.state.coordinate.clone(),
                }));
            }
            Ok(outputs)
        })();

        let release_result = self.release_region_allocations(
            current_scope,
            result.as_ref().ok().map(|outputs| (enclosing_scope, outputs.as_slice())),
        );
        self.state.instruction.set(enclosing_instruction);
        self.state.region_scope.set(enclosing_scope);
        let outputs = result?;
        release_result?;
        Ok(outputs)
    }

    /// Reclaims initialization bookkeeping for local [`ScratchOperation`](crate::memory::ScratchOperation) and
    /// [`KernelExtensionMemorySemantics::Allocation`] storage allocated in `exited_scope` that does not escape into a
    /// live enclosing scope, freezing any surviving handles without holding strong references to backing arrays during
    /// replay. Portable scratch roots also leave `seen_roots`, whereas extension allocation identities remain recorded
    /// so extensions cannot reuse an earlier [`ReferenceId`] across loop iterations or grid points.
    fn release_region_allocations(
        &self,
        exited_scope: usize,
        enclosing: Option<(usize, &[ArrayIrValue<Array>])>,
    ) -> Result<(), ProgramError> {
        let mut returned = BTreeSet::new();
        if let Some((_, outputs)) = enclosing {
            for output in outputs {
                if let ArrayIrValue::Reference(reference) = output {
                    returned.insert(reference.id());
                }
            }
        }
        let mut first_error = None;
        self.state.region_allocations.borrow_mut().retain_mut(|(scope, allocation, reclaim_seen_root)| {
            if *scope != exited_scope {
                return true;
            }
            let id = allocation.id();
            if let Some((enclosing_scope, _)) = enclosing
                && returned.contains(&id)
            {
                *scope = enclosing_scope;
                return true;
            }
            if let Err(error) = allocation.freeze()
                && first_error.is_none()
            {
                first_error = Some(error);
            }
            self.state.uninitialized.borrow_mut().remove(&id);
            if *reclaim_seen_root {
                self.state.seen_roots.borrow_mut().remove(&id);
            }
            false
        });
        first_error.map_or(Ok(()), |error| Err(ProgramError::custom(error)))
    }
}

impl<Extension: Operation<Type = ArrayIrType>> Domain for QualifiedKernelContext<Extension> {
    type Type = ArrayIrType;
    type Value = ArrayIrValue<Array>;
    type Constant = ArrayIrValue<Array>;
    type Operation = KernelOperation<Extension>;
}

impl<Extension> Context for QualifiedKernelContext<Extension>
where
    Self: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    fn lift(&self, constant: Self::Constant) -> Result<Self::Value, ProgramError> {
        Ok(constant)
    }

    fn bind<'r, O: Into<Self::Operation>, R: Into<AttachedRegions<'r, Self::Constant, Self::Operation>>>(
        &self,
        operation: O,
        regions: R,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self::Constant: 'r,
        Self::Operation: 'r,
    {
        let operation = operation.into();
        let regions = regions.into();
        let reported_name = operation.name();

        // Take the active body instruction unconditionally so that nested bindings issued by any operation rule never
        // inherit the enclosing body instruction identity.
        let instruction = self.state.instruction.take();
        let verified_regions = instruction.is_some() && matches!(regions, AttachedRegions::Replay(_));
        let store = operation.swap_output_index().is_some()
            && instruction.and_then(|instruction| self.state.references.swap_lowering(instruction))
                == Some(KernelSwapLowering::Store);

        // Qualification and diagnostics inspect the same selection that ordinary access interpretation will apply.
        // Keep the original inputs for that interpretation so paths are never applied twice. Resolving a selection
        // can fail (e.g., for a dynamic index into an empty axis, or for a binding that a rule attempts with a
        // malformed reference access layout), and that failure is reported only after the attempted binding is traced
        // with the selections resolved before it and charged one replay step.
        let mut selected_references = BTreeMap::new();
        let (descriptors, mut selection) = match validated_reference_access_descriptors(&operation, inputs.len()) {
            Ok(descriptors) => (descriptors, Ok(())),
            Err(error) => (Vec::new(), Err(error)),
        };
        for (input_index, descriptor) in descriptors.iter().enumerate() {
            let Some(descriptor) = descriptor else {
                continue;
            };
            let Some(ArrayIrValue::Reference(reference)) = inputs.get(input_index) else {
                selection = Err(TypeError::invalid(format!(
                    "`{reported_name}` input {input_index} must be an array reference",
                ))
                .into());
                break;
            };
            match reference.with_transforms(descriptor.transforms(), &inputs[descriptor.bindings()]) {
                Ok(reference) => {
                    selected_references.insert(input_index, reference);
                }
                Err(error) => {
                    selection = Err(error);
                    break;
                }
            }
        }

        if let Some(trace) = &self.state.trace {
            let mut trace = trace.borrow_mut();
            if trace.coordinate_filter.as_deref().is_none_or(|filter| filter == self.state.coordinate.as_slice()) {
                let mut accesses = Vec::new();
                for (input, mode) in operation.effects().reference_accesses() {
                    if let Some(reference) = selected_references.get(&input) {
                        let next = trace.roots.len();
                        let root = *trace.roots.entry(reference.id()).or_insert(next);
                        let path = reference.path().transforms().map(|transform| format!("/{transform}")).collect();
                        let mode = if store { ReferenceAccessMode::Write } else { mode };
                        accesses.push(KernelTraceAccess { input, mode, root, path });
                    }
                }
                let mut pending_copies = Vec::new();
                for token in self.state.pending_copies.borrow().keys() {
                    let next = trace.roots.len();
                    pending_copies.push(*trace.roots.entry(*token).or_insert(next));
                }
                pending_copies.sort_unstable();
                trace.entries.push(KernelTraceEntry {
                    coordinate: self.state.coordinate.clone(),
                    operation: reported_name,
                    provenance: self.state.provenance.current(),
                    accesses,
                    pending_copies,
                });
            }
        }

        self.validate_step(reported_name)?;
        selection?;
        self.validate_numerical(reported_name, "input", inputs, None)?;

        if !store {
            let outputs =
                self.execute(&operation, reported_name, &regions, inputs, &selected_references, verified_regions)?;
            self.validate_numerical(reported_name, "output", &outputs, None)?;
            return Ok(outputs);
        }

        // A swap whose old value is never used executes as the equivalent store, so it never reads the reference and
        // its old value is never checked for NaNs or infinities. Its unused result is uninitialized storage of the old
        // value type.
        let output_types = operation.infer_output_types(
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
            &regions.region_interfaces(),
        )?;
        match &operation {
            KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(swap)) => {
                let write = ReferenceWriteOperation::new().with_transforms(swap.transforms().to_vec());
                self.execute(&write.into(), reported_name, &regions, inputs, &selected_references, false)?;
            }
            KernelOperation::MaskedSwap(swap) => {
                // The store takes the inputs of the swap without its `other` input.
                let store = MaskedStoreOperation::new().with_transforms(swap.transforms().to_vec());
                let inputs = inputs[..3].iter().chain(&inputs[4..]).cloned().collect::<Vec<_>>();
                self.execute(&store.into(), reported_name, &regions, &inputs, &selected_references, false)?;
            }
            KernelOperation::Portable(_)
            | KernelOperation::Call(_)
            | KernelOperation::Scratch(_)
            | KernelOperation::TileLoad(_)
            | KernelOperation::TileStore(_)
            | KernelOperation::AsyncCopy(_)
            | KernelOperation::Wait(_)
            | KernelOperation::MaskedLoad(_)
            | KernelOperation::MaskedStore(_)
            | KernelOperation::MaskedAtomicAddUpdate(_)
            | KernelOperation::WindowMask(_)
            | KernelOperation::Extension(_) => unreachable!("only swaps have a validated store lowering"),
        }

        output_types
            .into_iter()
            .map(|r#type| {
                let ArrayIrType::Array(r#type) = r#type else {
                    unreachable!("swap type inference returns the array type of the old value");
                };
                Array::uninitialized(r#type).map(ArrayIrValue::Array)
            })
            .collect()
    }

    fn is_eager(&self) -> bool {
        true
    }

    fn provenance(&self) -> Provenance {
        self.state.provenance.current()
    }

    fn resolve(&self, value: &Self::Value) -> ValueResolution<Self::Constant> {
        ValueResolution::Constant(value.clone())
    }

    fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, origin: Provenance, function: F) -> R {
        self.state.provenance.invoke_with_origin(origin, function)
    }

    fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, scope: ProvenanceScope, function: F) -> R {
        self.state.provenance.invoke_with_scope(scope, function)
    }
}

/// Shared configuration and mutable replay state owned by a [`QualifiedKernelContext`]. Consolidating these fields in
/// one allocation keeps nested region entry to a single reference-counted pointer clone.
struct QualifiedKernelContextState {
    /// Valid coordinates of each masked tile. Private physical padding never counts as readable full array storage.
    validity: BTreeMap<ReferenceId, ArrayReference<Array>>,

    /// Root identities and runtime [`ParameterRootAccess`] allowances of the kernel parameter references bound for
    /// this grid point, which operations may never consume, including through
    /// [`KernelExtensionMemorySemantics::Release`], may never mutate when read-only or statically unmutated, and may
    /// mutate only atomically when statically atomic-only.
    parameter_roots: BTreeMap<ReferenceId, ParameterRootAccess>,

    /// Storage root identities observed as parameter roots, parameter windows, operation reference inputs, or
    /// allocated reference outputs across this invocation, which [`KernelExtensionMemorySemantics::Allocation`] and
    /// [`KernelExtensionMemorySemantics::Asynchronous`] outputs may never reuse.
    seen_roots: Rc<RefCell<BTreeSet<ReferenceId>>>,

    /// Element initialization bitmaps for write-only parameter roots, masked write-only tiles,
    /// [`ScratchOperation`](crate::memory::ScratchOperation) allocations, and
    /// [`KernelExtensionMemorySemantics::Allocation`] outputs, shared across grid points so sequential carry windows
    /// preserve published initialization.
    uninitialized: Rc<RefCell<BTreeMap<ReferenceId, (ArrayAddressing, Vec<bool>)>>>,

    /// Validated summary of the attached body, which classifies every swap as a store or an exchange.
    references: Rc<KernelReferenceSummary>,

    /// Body instruction whose replay step is in progress. Each operation binding clears it unconditionally before
    /// executing so that nested rule bindings never inherit the enclosing instruction identity.
    instruction: Cell<Option<InstructionId>>,

    /// Active monotonic region scope identifier, initialized to `0` at the outer grid point body, used to scope
    /// [`PendingCopy`] completions and local allocations to a single region invocation.
    region_scope: Cell<usize>,

    /// Last region scope identifier assigned so nested and sibling regions each receive a distinct scope.
    next_region_scope: Cell<usize>,

    /// Local [`ScratchOperation`](crate::memory::ScratchOperation) and [`KernelExtensionMemorySemantics::Allocation`]
    /// weak handles paired with their owning `region_scope` and whether `seen_roots` may reclaim the identity on exit.
    region_allocations: RefCell<Vec<(usize, WeakReference<Array>, bool)>>,

    /// Logical grid point coordinate being replayed for diagnostics and trace filtering.
    coordinate: Vec<usize>,

    /// Whether replay runs under an explicit instruction schedule from the schedule explorer.
    scheduled: bool,

    /// Optional host step limit of the whole invocation, retained for exact diagnostics.
    maximum_steps: Option<usize>,

    /// Remaining replay steps, shared across every grid point and nested region of this invocation.
    remaining_steps: Rc<Cell<usize>>,

    /// Whether NaN checking is enabled across bound ordinary values and in-place additive reference accumulations.
    nan_checks: bool,

    /// Whether infinity checking is enabled across bound ordinary values and in-place additive reference
    /// accumulations.
    infinity_checks: bool,

    /// Canonical [`Provenance`] composition during host program replay, which restores the enclosing provenance even
    /// when a step fails.
    provenance: Rc<ProvenanceState>,

    /// Source snapshots, active view reservations, and reserved destinations awaiting their completion tokens within
    /// this grid point's program.
    pending_copies: RefCell<BTreeMap<ReferenceId, PendingCopy>>,

    /// Optional trace observer shared across all grid points and attached regions of the invocation.
    trace: Option<Rc<RefCell<KernelTraceState>>>,
}

/// Runtime mutation allowance of a bound kernel parameter root, derived from its declared [`KernelParameterAccess`] and
/// its validated [`KernelParameterSummary`] in [`KernelReferenceSummary`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ParameterRootAccess {
    /// Declared [`KernelParameterAccess::ReadOnly`], which admits only [`ReferenceAccessMode::Read`] accesses.
    ReadOnly,

    /// Declared [`KernelParameterAccess::ReadWrite`] whose static body summary observes no mutating accesses, so
    /// qualification waived parallel disjointness and dynamic bindings may only read it.
    Unmutated,

    /// Declared [`KernelParameterAccess::ReadWrite`] whose static body summary mutates it exclusively through
    /// [`ReferenceAccessMode::AtomicAccumulate`], so qualification waived non-atomic disjointness and dynamic bindings
    /// may only atomically accumulate into it.
    AtomicOnly,

    /// Declared [`KernelParameterAccess::WriteOnly`], or declared [`KernelParameterAccess::ReadWrite`] whose static
    /// body summary already includes a non-atomic mutation.
    Mutable,
}

impl ParameterRootAccess {
    /// Derives the runtime access allowance of a kernel parameter from its declared [`KernelParameterAccess`] and its
    /// validated [`KernelParameterSummary`].
    fn new(access: KernelParameterAccess, summary: &KernelParameterSummary) -> Self {
        match access {
            KernelParameterAccess::ReadOnly => Self::ReadOnly,
            KernelParameterAccess::WriteOnly => Self::Mutable,
            KernelParameterAccess::ReadWrite => {
                if !summary.is_mutated() {
                    Self::Unmutated
                } else if summary.is_atomic_only() {
                    Self::AtomicOnly
                } else {
                    Self::Mutable
                }
            }
        }
    }
}

/// One pending completion token, whose portable copy leaves its destination unchanged until the matching wait succeeds.
struct PendingCopy {
    /// Completion protocol of the producer, which is [`None`] for a portable async copy.
    protocol: Option<KernelExtensionCompletionProtocol>,

    /// Whether a commit has observed the token.
    committed: bool,

    /// Monotonic region scope in which this token was created. Only commits and waits in the same scope may access it.
    region_scope: usize,

    /// Root coordinate slice reservations held until completion.
    reservations: Vec<(ReferenceId, Vec<ArraySliceAxis>, ReferenceAccessMode)>,

    /// Initialized source elements that a portable copy captured when it started, and its canonical destination view,
    /// which stays reserved until completion. The interpretation rules of an extension own the data movement of its
    /// asynchronous operations, so the token of an extension has no copy.
    copy: Option<(Array, ArrayReference<Array>)>,
}

/// Adapts unchanged eager higher-order rules to recursive replay in the private qualified context.
struct QualifiedKernelDriver<'r, Extension: Operation<Type = ArrayIrType>> {
    /// Qualification authority for this immutable invocation body.
    context: &'r QualifiedKernelContext<Extension>,

    /// Actual regions attached to the operation currently being interpreted.
    regions: &'r AttachedRegions<'r, ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Canonical operation whose region entry consumes a replay step.
    operation: &'static str,

    /// Whether [`Self::regions`] belong to the verified body of this invocation rather than a program built by a rule.
    verified: bool,
}

impl<Extension: Operation<Type = ArrayIrType>> RegionDriver<ArrayIrValue<Array>, KernelOperation<Extension>>
    for QualifiedKernelDriver<'_, Extension>
{
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation<Extension>>>
    where
        Extension: 'r,
    {
        self.regions.regions()
    }

    fn region_count(&self) -> usize {
        self.regions.region_count()
    }

    fn region(
        &self,
        index: usize,
    ) -> Result<RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>, ProgramError> {
        self.regions.region(index)
    }
}

impl<Extension> InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>
    for QualifiedKernelDriver<'_, Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    fn interpret_region(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
        inputs: Vec<ArrayIrValue<Array>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = context;
        self.context.validate_step(self.operation)?;
        self.context.replay_region(self.region(index)?, inputs, self.verified)
    }

    fn bind(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        operation: KernelOperation<Extension>,
        regions: AttachedRegions<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = context;
        // Operations that a rule binds on its own behalf are qualified exactly like the body's instructions, so they
        // consume replay steps and undergo the same reference and numerical checks.
        self.context.bind(operation, regions, inputs)
    }
}

/// Returns `array` with the sharding of `type` over the same storage, which moves no data, because a host array stores
/// the same bytes under every placement.
fn with_sharding_of(array: Array, r#type: &ArrayType) -> Result<Array, ProgramError> {
    if array.r#type().sharding() == r#type.sharding() {
        return Ok(array);
    }
    let r#type = array
        .r#type()
        .into_owned()
        .with_sharding(r#type.sharding().cloned())
        .map_err(|error| TypeError::invalid(error.to_string()))?;
    Ok(Array::new_unchecked(r#type, array.shared_storage_bytes().clone()))
}

/// Copies only valid selected coordinates between a logical edge tile and the original full array. Physical layout may
/// differ because the tile is private, but shape, data type, placement, and distributed dependencies must agree.
fn copy_window(source: &ArrayReference<Array>, destination: &ArrayReference<Array>) -> Result<(), ProgramError> {
    let value = source.read()?;
    let destination_type = destination.r#type().referent().clone();
    if value.r#type().into_owned().with_layout(None) != destination_type.clone().with_layout(None) {
        return Err(TypeError::invalid("kernel edge tile and full array window have incompatible logical types").into());
    }
    destination.write(Array::from_logical_bytes(destination_type, &value.logical_bytes())?)
}

/// Copies logical element initialization flags from `source` to `destination` for a masked write-only parameter tile
/// load or publication.
fn copy_window_initialization(
    uninitialized: &RefCell<BTreeMap<ReferenceId, (ArrayAddressing, Vec<bool>)>>,
    source: &ArrayReference<Array>,
    destination: &ArrayReference<Array>,
) -> Result<(), ProgramError> {
    let source_flags = {
        let map = uninitialized.borrow();
        let Some((source_addressing, source_initialized)) = map.get(&source.id()) else {
            drop(map);
            let mut map = uninitialized.borrow_mut();
            if let Some((destination_addressing, destination_initialized)) = map.get_mut(&destination.id()) {
                for range in destination_addressing.ranges(&destination.root_slice_axes().unwrap())? {
                    for element in range.elements() {
                        destination_initialized[element] = true;
                    }
                }
            }
            return Ok(());
        };
        let mut flags = Vec::new();
        for range in source_addressing.ranges(&source.root_slice_axes().unwrap())? {
            for element in range.elements() {
                flags.push(source_initialized[element]);
            }
        }
        flags
    };

    let mut map = uninitialized.borrow_mut();
    if let Some((destination_addressing, destination_initialized)) = map.get_mut(&destination.id()) {
        let mut offset = 0;
        for range in destination_addressing.ranges(&destination.root_slice_axes().unwrap())? {
            for element in range.elements() {
                destination_initialized[element] = source_flags[offset];
                offset += 1;
            }
        }
    }
    Ok(())
}

/// Returns whether two root coordinate slice boxes of the same root select at least one common element.
fn slice_axes_overlap(first: &[ArraySliceAxis], second: &[ArraySliceAxis]) -> bool {
    first.len() == second.len()
        && !first.iter().any(|axis| axis.size() == 0)
        && !second.iter().any(|axis| axis.size() == 0)
        && first.iter().zip(second).all(|(left, right)| {
            left.start() < right.start() + right.size() && right.start() < left.start() + left.size()
        })
}

/// Returns whether `reference`, restricted to `active_mask` when supplied, touches any element inside `reserved_axes`.
fn access_overlaps_reservation(
    reference: &ArrayReference<Array>,
    access_axes: &[ArraySliceAxis],
    active_mask: Option<&[bool]>,
    reserved_axes: &[ArraySliceAxis],
) -> bool {
    if !slice_axes_overlap(access_axes, reserved_axes) {
        return false;
    }
    let Some(mask) = active_mask else {
        return true;
    };
    if !mask.iter().any(|&active| active) {
        return false;
    }

    let mask_type = reference.r#type().referent().clone().with_data_type(DataType::Boolean).with_layout(None);
    let addressing = ArrayAddressing::new(mask_type).unwrap();
    let mut view_index = vec![0; reference.r#type().referent().rank()];
    for &active in mask {
        if active {
            let mut root_index = view_index.clone();
            for transform in reference.path().transforms().rev() {
                match transform {
                    ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(index) } => {
                        root_index.insert(*axis, *index);
                    }
                    ArrayReferenceTransform::Index { index: ArrayReferenceTransformIndex::Dynamic, .. } => {
                        unreachable!("eager reference handles carry only static transforms");
                    }
                    ArrayReferenceTransform::Slice { axes: parent_axes } => {
                        for (coordinate, parent) in root_index.iter_mut().zip(parent_axes) {
                            *coordinate += parent.start();
                        }
                    }
                }
            }
            if root_index
                .iter()
                .zip(reserved_axes)
                .all(|(&coordinate, axis)| coordinate >= axis.start() && coordinate < axis.start() + axis.size())
            {
                return true;
            }
        }
        addressing.advance_index(&mut view_index);
    }
    false
}

/// Rejects asynchronous reservations of a single `operation` whose views of the same root overlap unless both are
/// reads.
fn validate_disjoint_reservations(
    operation: &'static str,
    reservations: &[(ReferenceId, Vec<ArraySliceAxis>, ReferenceAccessMode)],
) -> Result<(), ProgramError> {
    for (first_index, (first_id, first_axes, first_mode)) in reservations.iter().enumerate() {
        for (second_id, second_axes, second_mode) in &reservations[first_index + 1..] {
            if first_id == second_id
                && !(*first_mode == ReferenceAccessMode::Read && *second_mode == ReferenceAccessMode::Read)
                && slice_axes_overlap(first_axes, second_axes)
            {
                return Err(ProgramError::custom(KernelInterpretationError::OverlappingCopy { operation }));
            }
        }
    }
    Ok(())
}

/// Validates that `base` and `selected` refer to live, unfrozen storage without reading uninitialized root elements.
fn validate_live_reference(base: &ArrayReference<Array>, selected: &ArrayReference<Array>) -> Result<(), ProgramError> {
    if base.is_storage_root() {
        drop(base.lock_storage()?);
    } else {
        let _ = selected.read()?;
    }
    Ok(())
}

/// Validates that `extension`'s [`KernelExtension::memory_semantics`] agree with its canonical reference effects,
/// reference access descriptors, reference output aliases, and inferred input and output reference types.
fn validate_extension_declarations<Extension: KernelExtension>(
    name: &'static str,
    extension: &Extension,
    semantics: KernelExtensionMemorySemantics,
    input_types: &[ArrayIrType],
    expected_output_types: &[ArrayIrType],
) -> Result<(), ProgramError> {
    let effects = extension.effects();
    let allocations = effects.allocation_output_indices().collect::<Vec<_>>();
    let accesses = effects.reference_accesses().collect::<Vec<_>>();
    let aliases = (0..expected_output_types.len())
        .any(|output_index| extension.reference_output_identity_input(output_index).is_some());
    let invalid = |message: &str| ProgramError::MalformedProgram(format!("extension `{name}` {message}"));

    match semantics {
        KernelExtensionMemorySemantics::Synchronous => {
            if !allocations.is_empty() || accesses.iter().any(|(_, mode)| *mode == ReferenceAccessMode::Consume) {
                return Err(invalid("cannot allocate or consume references with synchronous memory semantics"));
            }
            for output_index in 0..expected_output_types.len() {
                let Some(input_index) = extension.reference_output_identity_input(output_index) else {
                    continue;
                };
                let (Some(ArrayIrType::Reference(output_reference)), Some(ArrayIrType::Reference(input_reference))) =
                    (expected_output_types.get(output_index), input_types.get(input_index))
                else {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{name}` reference alias output {output_index} and input {input_index} must both be \
                         array references",
                    )));
                };
                if output_reference.referent().data_type() == DataType::Token
                    || input_reference.referent().data_type() == DataType::Token
                {
                    return Err(invalid("cannot alias token references with synchronous memory semantics"));
                }
                if output_reference.referent().data_type() == DataType::Zero
                    || input_reference.referent().data_type() == DataType::Zero
                {
                    return Err(invalid("cannot alias zero references with synchronous memory semantics"));
                }
                if output_reference.referent().shape() != input_reference.referent().shape() {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{name}` reference alias output {output_index} and input {input_index} must have \
                         matching referent shapes",
                    )));
                }
            }
        }
        KernelExtensionMemorySemantics::Allocation { output_index } => {
            if allocations != [output_index] || !accesses.is_empty() || aliases {
                return Err(invalid("allocation must declare only its allocated output with no accesses or aliases"));
            }
            let Some(ArrayIrType::Reference(reference)) = expected_output_types.get(output_index) else {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{name}` allocation output {output_index} must be an array reference",
                )));
            };
            if matches!(reference.referent().data_type(), DataType::Token | DataType::Zero)
                || ArrayAddressing::new(reference.referent().clone()).is_err()
            {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{name}` allocation output {output_index} requires a physical addressable array \
                     referent",
                )));
            }
        }
        KernelExtensionMemorySemantics::Asynchronous { completion_output_index, .. } => {
            if allocations != [completion_output_index]
                || accesses.iter().any(|(_, mode)| *mode == ReferenceAccessMode::Consume)
                || aliases
            {
                return Err(invalid(
                    "asynchronous operation must allocate only its completion output without consuming or aliasing \
                     references",
                ));
            }
            if !matches!(
                expected_output_types.get(completion_output_index),
                Some(ArrayIrType::Reference(reference)) if reference.referent() == &ArrayType::scalar(DataType::Token),
            ) {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{name}` completion output {completion_output_index} must be a scalar token reference",
                )));
            }
        }
        KernelExtensionMemorySemantics::Commit { completion_input_index, .. } => {
            if !allocations.is_empty() || accesses != [(completion_input_index, ReferenceAccessMode::Read)] || aliases {
                return Err(invalid("commit must read only its declared completion reference with no aliases"));
            }
            if extension
                .reference_access_descriptor(completion_input_index)
                .is_none_or(|descriptor| !descriptor.transforms().is_empty())
            {
                return Err(invalid("commit completion access cannot apply reference transforms"));
            }
            if !matches!(
                input_types.get(completion_input_index),
                Some(ArrayIrType::Reference(reference)) if reference.referent() == &ArrayType::scalar(DataType::Token),
            ) {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{name}` completion input {completion_input_index} must be a scalar token reference",
                )));
            }
        }
        KernelExtensionMemorySemantics::Wait { completion_input_index: input_index, .. }
        | KernelExtensionMemorySemantics::Release { input_index } => {
            if !allocations.is_empty() || accesses != [(input_index, ReferenceAccessMode::Consume)] || aliases {
                return Err(invalid("wait or release must consume only its declared reference with no aliases"));
            }
            if matches!(semantics, KernelExtensionMemorySemantics::Wait { .. })
                && !matches!(
                    input_types.get(input_index),
                    Some(ArrayIrType::Reference(reference))
                        if reference.referent() == &ArrayType::scalar(DataType::Token),
                )
            {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{name}` completion input {input_index} must be a scalar token reference",
                )));
            }
        }
    }

    for (output_index, output_type) in expected_output_types.iter().enumerate() {
        if matches!(output_type, ArrayIrType::Reference(_))
            && !allocations.contains(&output_index)
            && extension.reference_output_identity_input(output_index).is_none()
        {
            return Err(ProgramError::MalformedProgram(format!(
                "extension `{name}` reference output {output_index} must declare an allocation or input alias",
            )));
        }
    }

    Ok(())
}

/// Verifies that the runtime `outputs` produced by an extension's `interpret` rule match the count and exact
/// [`ArrayIrType`]s returned by its [`Operation::infer_output_types`] implementation.
fn validate_extension_outputs(
    operation: &'static str,
    outputs: Vec<ArrayIrValue<Array>>,
    expected_types: &[ArrayIrType],
) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
    if outputs.len() != expected_types.len() {
        return Err(ProgramError::MalformedProgram(format!(
            "`{operation}` returned {} outputs but inferred {} output types",
            outputs.len(),
            expected_types.len(),
        )));
    }
    for (output_index, (output, expected_type)) in outputs.iter().zip(expected_types).enumerate() {
        if output.r#type().as_ref() != expected_type {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation}` output {output_index} has type `{}` instead of inferred type `{expected_type}`",
                output.r#type(),
            )));
        }
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, ArrayOperation, COMPARE_OPERATION_NAME, CONDITION_OPERATION_NAME,
        CompareOperation, ComparisonDirection, ConditionOperation, DIMENSION_FROM_SCALAR_OPERATION_NAME,
        DIMENSION_MUL_OPERATION_NAME, Dimension, DimensionAddOperation, DimensionBounds, DimensionError,
        DimensionMulOperation, DimensionToScalarOperation, DimensionType, DimensionVariable, DotOperation, EffectClass,
        EffectClasses, Effects, Layout, LogicalMesh, MAX_DIMENSION_EXTENT, Memory, MeshAxis, MeshAxisType,
        NotOperation, Placeholder, ProgramBuilder, REFERENCE_ADD_UPDATE_OPERATION_NAME,
        REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME, REFERENCE_FREEZE_OPERATION_NAME, REFERENCE_READ_OPERATION_NAME,
        REFERENCE_SWAP_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, ReduceOperation, ReductionKind,
        ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceAddUpdateOperation,
        ReferenceAtomicAddUpdateOperation, ReferenceEffect, ReferenceFreezeOperation, ReferenceNewOperation,
        ReferenceRead, ReferenceReadOperation, ReferenceRoot, ReferenceSwapOperation, ReferenceType, ReferenceWrite,
        RegionInterface, RegionSlot, SCAN_OPERATION_NAME, SUB_OPERATION_NAME, ScaledDotOperation, ScanOperation, Shape,
        Sharding, StridedLayout, TracingContext, WHILE_OPERATION_NAME, WhileOperation, ZeroOperation,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter, zeros};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelError, KernelParameter};
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
    use crate::mappings::BlockMapping;
    use crate::memory::{
        ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
        MASKED_LOAD_OPERATION_NAME, MASKED_STORE_OPERATION_NAME, MASKED_SWAP_OPERATION_NAME,
        MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedSwapOperation, ScratchOperation,
        WAIT_OPERATION_NAME, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::NoKernelExtension;
    use crate::operations::tests::TestExtension;

    use super::*;

    /// Builds a copy or addition definition with blocks of one element over a scalar or vector.
    fn definition(vector: bool, addition: bool) -> KernelDefinition {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let outputs = if vector {
            vec![mapping.add_input(ArrayIrType::Dimension(DimensionType::new(
                "coordinate",
                DimensionBounds::non_negative(None).unwrap(),
            )))]
        } else {
            vec![]
        };
        let mapping = BlockMapping::new(
            mapping
                .build(outputs, vec![Placeholder; usize::from(vector)], vec![Placeholder; usize::from(vector)])
                .unwrap(),
            if vector { vec![1] } else { vec![] },
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let r#type = if vector { ArrayType::new_static(DataType::I32, [4]) } else { ArrayType::scalar(DataType::I32) };
        let mut parameters =
            vec![KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap()];
        if addition {
            parameters
                .push(KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap());
        }
        parameters.push(KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap());
        let operation = KernelCallOperation::new(
            Grid::new(if vector { vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)] } else { vec![] })
                .unwrap(),
            parameters,
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _coordinates)| {
            let mut value = references[0].read()?;
            if addition {
                let second = references[1].read()?;
                value = references[0]
                    .context()
                    .bind(ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())), vec![], &[value, second])?
                    .remove(0);
            }
            references.last().unwrap().write(&value)
        })
        .unwrap()
    }

    /// Builds ordinary dimension multiplication for independent row-major tile coordinates.
    fn tiled_mapping(block_shape: Vec<usize>) -> BlockMapping {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let mut starts = Vec::new();
        for &block in &block_shape {
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
            let coordinate = builder.add_input(coordinate_type.clone().into());
            let size = DimensionValue::constant(block).unwrap();
            let size_id = builder.add_constant(ArrayIrValue::Dimension(size.clone()));
            starts.push(
                builder
                    .add_instruction(
                        DimensionMulOperation::new(&coordinate_type, size.r#type().as_ref()).unwrap(),
                        vec![],
                        vec![coordinate, size_id],
                        None,
                    )
                    .unwrap()[0],
            );
        }
        let rank = block_shape.len();
        BlockMapping::new(
            builder.build(starts, vec![Placeholder; rank], vec![Placeholder; rank]).unwrap(),
            block_shape,
            BoundaryPolicy::Masked,
        )
        .unwrap()
    }

    /// Wraps canonical value operations with qualified kernel input and output references for conformance tests.
    fn value_definition(operation: ArrayOperation<Array>, input_types: &[ArrayType]) -> KernelDefinition {
        let output_types = operation.infer_output_types(input_types, &[]).unwrap();
        let mut parameters = input_types
            .iter()
            .map(|r#type| whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        parameters.extend(
            output_types
                .into_iter()
                .map(|r#type| whole_array_parameter(r#type, KernelParameterAccess::WriteOnly).unwrap()),
        );
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _coordinates)| {
            let inputs = references[..input_types.len()]
                .iter()
                .map(|reference| reference.read())
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = references[0].context().bind(ArrayIrOperation::Array(operation), vec![], &inputs)?;
            for (reference, output) in references[input_types.len()..].iter().zip(outputs) {
                reference.write(&output)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Builds a matrix product of `f32[m, k]` and `f32[k, n]` inputs with square tiles of size `block` over the grid
    /// `(i, j, k)`, where only `k` is sequential. The body zeroes its write-only output tile at `k == 0` and then
    /// accumulates one tile product into it at every `k`. Masked tiles use masked loads and stores throughout.
    fn carried_matmul_definition(shape: [usize; 3], block: usize, policy: BoundaryPolicy) -> KernelDefinition {
        let [m, k, n] = shape;
        let mapping = |axes: [usize; 2]| {
            let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate_types = (0..3)
                .map(|axis| {
                    DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap())
                })
                .collect::<Vec<_>>();
            let coordinates =
                coordinate_types.iter().map(|r#type| mapping.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let size = DimensionValue::constant(block).unwrap();
            let size_id = mapping.add_constant(ArrayIrValue::Dimension(size.clone()));
            let starts = axes
                .iter()
                .map(|&axis| {
                    mapping
                        .add_instruction(
                            DimensionMulOperation::new(&coordinate_types[axis], size.r#type().as_ref()).unwrap(),
                            vec![],
                            vec![coordinates[axis], size_id],
                            None,
                        )
                        .unwrap()[0]
                })
                .collect::<Vec<_>>();
            BlockMapping::new(
                mapping.build(starts, vec![Placeholder; 3], vec![Placeholder; 2]).unwrap(),
                vec![block, block],
                policy,
            )
            .unwrap()
        };
        let operation = KernelCallOperation::new(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(m.div_ceil(block)), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(n.div_ceil(block)), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(k.div_ceil(block)), GridExecution::Sequential),
            ])
            .unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [m, k]),
                    KernelParameterAccess::ReadOnly,
                    mapping([0, 2]),
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [k, n]),
                    KernelParameterAccess::ReadOnly,
                    mapping([2, 1]),
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [m, n]),
                    KernelParameterAccess::WriteOnly,
                    mapping([0, 1]),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let zeros = Array::matrix(block, block, vec![0f32; block * block]).unwrap();
        let branches = [true, false].map(|write| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(operation.parameters()[2].body_type());
            if write {
                let zeros = branch.add_constant(ArrayIrValue::Array(zeros.clone()));
                branch
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None)
                    .unwrap();
            }
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        });
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
            let first = context
                .bind(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    &[coordinates[2].clone(), zero],
                )?
                .remove(0);
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                branches.to_vec(),
                &[first, references[2].clone()],
            )?;
            // Masked tiles read their output tile through a masked load as well, because an ordinary accumulation
            // would read the padding of edge tiles.
            let masked = policy == BoundaryPolicy::Masked;
            let mask = context.lift(ArrayIrValue::Array(Array::matrix(block, block, vec![true; block * block])?))?;
            let other = context.lift(ArrayIrValue::Array(zeros.clone()))?;
            let mut tiles = references[..if masked { 3 } else { 2 }]
                .iter()
                .map(|reference| {
                    if masked {
                        let inputs = [reference.clone(), mask.clone(), other.clone()];
                        Ok(context.bind(MaskedLoadOperation::new(), vec![], &inputs)?.remove(0))
                    } else {
                        reference.read()
                    }
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            let product = context
                .bind(ArrayIrOperation::from(ArrayOperation::Dot(DotOperation::matmul())), vec![], &tiles[..2])?
                .remove(0);
            if masked {
                let accumulator = tiles.pop().unwrap();
                let sum = context
                    .bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[accumulator, product],
                    )?
                    .remove(0);
                context.bind(MaskedStoreOperation::new(), vec![], &[references[2].clone(), sum, mask])?;
            } else {
                context.bind(ReferenceAddUpdateOperation::new(), vec![], &[references[2].clone(), product])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Constructs a standalone [`QualifiedKernelContext`] for direct runtime invariant testing.
    fn test_context<Extension: Operation<Type = ArrayIrType>>(
        references: &KernelReferenceSummary,
    ) -> QualifiedKernelContext<Extension> {
        QualifiedKernelContext {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::new(),
                parameter_roots: BTreeMap::new(),
                seen_roots: Rc::new(RefCell::new(BTreeSet::new())),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(references.clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                maximum_steps: Some(100),
                remaining_steps: Rc::new(Cell::new(100)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        }
    }

    #[test]
    fn test_kernel_interpretation_error_display() {
        assert_eq!(
            KernelInterpretationError::Nan {
                operation: ADD_OPERATION_NAME,
                position: "input",
                value: 1,
                element: 2,
                data_type: DataType::F32,
                coordinate: vec![0, 1],
                provenance: Provenance::unknown(),
            }
            .to_string(),
            format!("nan in `{ADD_OPERATION_NAME}` input 1 element 2 of type `f32` at grid point [0, 1]"),
        );
        assert_eq!(
            KernelInterpretationError::Infinity {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 3,
                data_type: DataType::F32,
                coordinate: vec![2],
                provenance: Provenance::unknown(),
            }
            .to_string(),
            format!("infinity in `{ADD_OPERATION_NAME}` output 0 element 3 of type `f32` at grid point [2]"),
        );
        let token = ArrayReference::new(Array::scalar(0i32).unwrap()).id();
        assert_eq!(
            KernelInterpretationError::UnknownCopyToken { token }.to_string(),
            "async copy completion token is unknown or already consumed",
        );
        assert_eq!(
            KernelInterpretationError::IncompatibleCompletion { operation: "test_wait", token }.to_string(),
            "`test_wait` does not follow the completion protocol of the producer of its token",
        );
        assert_eq!(
            KernelInterpretationError::OverlappingCopy { operation: ASYNC_COPY_OPERATION_NAME }.to_string(),
            format!("`{ASYNC_COPY_OPERATION_NAME}` has overlapping source and destination views"),
        );
        assert_eq!(
            KernelInterpretationError::PendingCopyAccess { operation: REFERENCE_WRITE_OPERATION_NAME, token }
                .to_string(),
            format!("`{REFERENCE_WRITE_OPERATION_NAME}` conflicts with a pending async copy"),
        );
        assert_eq!(
            KernelInterpretationError::PendingCopies { count: 2, coordinate: vec![3] }.to_string(),
            "kernel grid point [3] has 2 copies without a wait",
        );
        assert_eq!(
            KernelInterpretationError::UninitializedRead { operation: REFERENCE_READ_OPERATION_NAME }.to_string(),
            format!("`{REFERENCE_READ_OPERATION_NAME}` reads uninitialized reference elements"),
        );
        assert_eq!(
            KernelInterpretationError::ProgramLimit { programs: 4, maximum: 3 }.to_string(),
            "kernel execution requires 4 grid points, exceeding the limit 3",
        );
        assert_eq!(
            KernelInterpretationError::StepLimit {
                maximum_steps: 5,
                coordinate: vec![1],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }
            .to_string(),
            format!("kernel interpretation exceeded 5 steps at grid point [1] in `{REFERENCE_WRITE_OPERATION_NAME}`"),
        );
    }

    #[test]
    fn test_kernel_interpretation_error_debug_equality_and_hash() {
        let token = ArrayReference::new(Array::scalar(0i32).unwrap()).id();
        let nan = KernelInterpretationError::Nan {
            operation: ADD_OPERATION_NAME,
            position: "input",
            value: 0,
            element: 1,
            data_type: DataType::F32,
            coordinate: vec![2],
            provenance: Provenance::unknown(),
        };
        let infinity = KernelInterpretationError::Infinity {
            operation: ADD_OPERATION_NAME,
            position: "output",
            value: 0,
            element: 1,
            data_type: DataType::F32,
            coordinate: vec![2],
            provenance: Provenance::unknown(),
        };
        let unknown_token = KernelInterpretationError::UnknownCopyToken { token };
        let incompatible_completion =
            KernelInterpretationError::IncompatibleCompletion { operation: "test_wait", token };
        let overlapping_copy = KernelInterpretationError::OverlappingCopy { operation: ASYNC_COPY_OPERATION_NAME };
        let pending_copy_access =
            KernelInterpretationError::PendingCopyAccess { operation: REFERENCE_WRITE_OPERATION_NAME, token };
        let pending_copies = KernelInterpretationError::PendingCopies { count: 2, coordinate: vec![3] };
        let uninitialized = KernelInterpretationError::UninitializedRead { operation: REFERENCE_READ_OPERATION_NAME };
        let program_limit = KernelInterpretationError::ProgramLimit { programs: 8, maximum: 4 };
        let step_limit = KernelInterpretationError::StepLimit {
            maximum_steps: 5,
            coordinate: vec![1],
            operation: REFERENCE_WRITE_OPERATION_NAME,
            provenance: Provenance::unknown(),
        };

        assert_eq!(
            format!("{nan:?}"),
            "Nan { operation: \"add\", position: \"input\", value: 0, element: 1, data_type: F32, \
             coordinate: [2], provenance: Provenance(None) }",
        );
        assert_eq!(
            format!("{infinity:?}"),
            "Infinity { operation: \"add\", position: \"output\", value: 0, element: 1, data_type: F32, \
             coordinate: [2], provenance: Provenance(None) }",
        );
        assert_eq!(format!("{unknown_token:?}"), format!("UnknownCopyToken {{ token: {token:?} }}"));
        assert_eq!(
            format!("{incompatible_completion:?}"),
            format!("IncompatibleCompletion {{ operation: \"test_wait\", token: {token:?} }}"),
        );
        assert_eq!(format!("{overlapping_copy:?}"), "OverlappingCopy { operation: \"async_copy\" }");
        assert_eq!(
            format!("{pending_copy_access:?}"),
            format!("PendingCopyAccess {{ operation: \"reference_write\", token: {token:?} }}"),
        );
        assert_eq!(format!("{pending_copies:?}"), "PendingCopies { count: 2, coordinate: [3] }");
        assert_eq!(format!("{uninitialized:?}"), "UninitializedRead { operation: \"reference_read\" }");
        assert_eq!(format!("{program_limit:?}"), "ProgramLimit { programs: 8, maximum: 4 }");
        assert_eq!(
            format!("{step_limit:?}"),
            "StepLimit { maximum_steps: 5, coordinate: [1], operation: \"reference_write\", \
             provenance: Provenance(None) }",
        );

        assert_eq!(nan, nan.clone());
        assert_eq!(infinity, infinity.clone());
        assert_eq!(unknown_token, unknown_token.clone());
        assert_eq!(incompatible_completion, incompatible_completion.clone());
        assert_eq!(overlapping_copy, overlapping_copy.clone());
        assert_eq!(pending_copy_access, pending_copy_access.clone());
        assert_eq!(pending_copies, pending_copies.clone());
        assert_eq!(uninitialized, uninitialized.clone());
        assert_eq!(program_limit, program_limit.clone());
        assert_eq!(step_limit, step_limit.clone());
        assert_ne!(nan, infinity);
        assert_ne!(infinity, unknown_token);
        assert_ne!(unknown_token, incompatible_completion);
        assert_ne!(incompatible_completion, overlapping_copy);
        assert_ne!(overlapping_copy, pending_copy_access);
        assert_ne!(pending_copy_access, pending_copies);
        assert_ne!(pending_copies, uninitialized);
        assert_ne!(uninitialized, program_limit);
        assert_ne!(program_limit, step_limit);

        let labels = HashMap::from([
            (nan.clone(), "nan"),
            (infinity.clone(), "infinity"),
            (unknown_token.clone(), "unknown_token"),
            (incompatible_completion.clone(), "incompatible_completion"),
            (overlapping_copy.clone(), "overlapping_copy"),
            (pending_copy_access.clone(), "pending_copy_access"),
            (pending_copies.clone(), "pending_copies"),
            (uninitialized.clone(), "uninitialized"),
            (program_limit.clone(), "program_limit"),
            (step_limit.clone(), "step_limit"),
        ]);
        assert_eq!(labels.get(&nan), Some(&"nan"));
        assert_eq!(labels.get(&infinity), Some(&"infinity"));
        assert_eq!(labels.get(&unknown_token), Some(&"unknown_token"));
        assert_eq!(labels.get(&incompatible_completion), Some(&"incompatible_completion"));
        assert_eq!(labels.get(&overlapping_copy), Some(&"overlapping_copy"));
        assert_eq!(labels.get(&pending_copy_access), Some(&"pending_copy_access"));
        assert_eq!(labels.get(&pending_copies), Some(&"pending_copies"));
        assert_eq!(labels.get(&uninitialized), Some(&"uninitialized"));
        assert_eq!(labels.get(&program_limit), Some(&"program_limit"));
        assert_eq!(labels.get(&step_limit), Some(&"step_limit"));
    }

    #[test]
    fn test_kernel_debug_options_new() {
        let options = KernelDebugOptions::new();
        assert_eq!(
            options,
            KernelDebugOptions {
                maximum_programs: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
                maximum_steps: Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS),
                nan_checks: false,
                infinity_checks: false,
                coordinate_filter: None,
            },
        );
        assert_eq!(KernelDebugOptions::default(), options);
    }

    #[test]
    fn test_kernel_debug_options_with_maximum_programs() {
        let options = KernelDebugOptions::new().with_maximum_programs(3);
        assert_eq!(options.maximum_programs(), 3);
        assert_eq!(options.maximum_steps(), Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS));
        assert!(!options.nan_checks());
        assert!(!options.infinity_checks());
        assert_eq!(options.coordinate_filter(), None);

        // A grid with more points than the limit fails before qualification with `ProgramLimit`.
        let definition = definition(true, false);
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let mut trace = Vec::new();
        let error = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 4, maximum: 3 }),
        );
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &options.with_maximum_programs(4), &mut trace),
            Ok(vec![input]),
        );
    }

    #[test]
    fn test_kernel_debug_options_with_maximum_steps() {
        let options = KernelDebugOptions::new().with_maximum_steps(2);
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), Some(2));
        assert!(!options.nan_checks());
        assert!(!options.infinity_checks());
        assert_eq!(options.coordinate_filter(), None);

        // The body entry and the read consume the two steps, so the write exceeds the limit.
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let mut trace = Vec::new();
        let error = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &options.with_maximum_steps(3), &mut trace),
            Ok(vec![input.clone()]),
        );

        // `with_maximum_steps(0)` admits an empty grid and rejects the first body entry of a non-empty launch before
        // any instruction is traced.
        let zero_steps = KernelDebugOptions::new().with_maximum_steps(0);
        let empty_call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(0), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [0]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let empty_definition: KernelDefinition = KernelDefinition::trace(empty_call, |(references, _coordinates)| {
            let zero = zeros::<i32, _>(references[0].context(), [1])?;
            references[0].write(&zero)
        })
        .unwrap();
        assert_eq!(
            empty_definition.interpret_with_trace(vec![], &zero_steps, &mut trace),
            Ok(vec![Array::vector(Vec::<i32>::new()).unwrap()]),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());

        trace.push(KernelTraceEntry {
            coordinate: vec![9],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![],
            pending_copies: vec![],
        });
        let zero_step_error = definition.interpret_with_trace(vec![input], &zero_steps, &mut trace).unwrap_err();
        assert_eq!(
            zero_step_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 0,
                coordinate: vec![],
                operation: KERNEL_CALL_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_debug_options_without_maximum_steps() {
        let options = KernelDebugOptions::new().with_maximum_steps(1).without_maximum_steps();
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), None);
        assert!(!options.nan_checks());
        assert!(!options.infinity_checks());
        assert_eq!(options.coordinate_filter(), None);

        // Removing the step cap lets the vector copy of four grid points run to completion while still enforcing the
        // program count cap.
        let definition = definition(true, false);
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(definition.interpret_with_options(vec![input.clone()], &options), Ok(vec![input.clone()]));
        let error = definition.interpret_with_options(vec![input], &options.with_maximum_programs(3)).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 4, maximum: 3 }),
        );
    }

    #[test]
    fn test_kernel_debug_options_with_nan_checks() {
        let options = KernelDebugOptions::new().with_nan_checks(true);
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS));
        assert!(options.nan_checks());
        assert!(!options.infinity_checks());
        assert_eq!(options.coordinate_filter(), None);
        assert_eq!(options.clone().with_nan_checks(false), KernelDebugOptions::new());

        // Enabled checks reject a NaN input that disabled checks pass through unchanged.
        let definition = value_definition(
            ArrayOperation::Add(AddOperation::new()),
            &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F32)],
        );
        let inputs = vec![Array::scalar(f32::NAN).unwrap(), Array::scalar(1f32).unwrap()];
        let mut trace = Vec::new();
        let error = definition.interpret_with_trace(inputs.clone(), &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: REFERENCE_READ_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        let output = definition
            .interpret_with_trace(inputs, &options.clone().with_nan_checks(false), &mut trace)
            .unwrap();
        assert!(output[0].elements::<f32>().unwrap()[0].is_nan());

        // A lifted NaN constant fails at `position: "input"` with its exact input index before the operation runs.
        let constant_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let constant_definition: KernelDefinition = KernelDefinition::trace(constant_call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = context.lift(ArrayIrValue::Array(Array::scalar(f32::NAN)?))?;
            let sum = context
                .bind(ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())), vec![], &[left, right])?
                .remove(0);
            references[1].write(&sum)
        })
        .unwrap();
        let constant_error = constant_definition
            .interpret_with_trace(vec![Array::scalar(1f32).unwrap()], &options, &mut trace)
            .unwrap_err();
        assert_eq!(
            constant_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: ADD_OPERATION_NAME,
                position: "input",
                value: 1,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_debug_options_with_infinity_checks() {
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS));
        assert!(!options.nan_checks());
        assert!(options.infinity_checks());
        assert_eq!(options.coordinate_filter(), None);
        assert_eq!(options.clone().with_infinity_checks(false), KernelDebugOptions::new());

        // Finite inputs that overflow to infinity fail at the overflowing operation when infinity checks are enabled.
        let definition = value_definition(
            ArrayOperation::Add(AddOperation::new()),
            &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F32)],
        );
        let inputs = vec![Array::scalar(f32::MAX).unwrap(), Array::scalar(f32::MAX).unwrap()];
        let mut trace = Vec::new();
        let error = definition.interpret_with_trace(inputs.clone(), &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            error.to_string(),
            format!("infinity in `{ADD_OPERATION_NAME}` output 0 element 0 of type `f32` at grid point []"),
        );
        assert_eq!(
            definition.interpret_with_trace(inputs, &options.clone().with_infinity_checks(false), &mut trace),
            Ok(vec![Array::scalar(f32::INFINITY).unwrap()]),
        );

        // Complex infinities are also rejected when infinity checks are enabled.
        let complex_input = Array::scalar(Complex::new(0f64, f64::NEG_INFINITY)).unwrap();
        let complex_definition = value_definition(
            ArrayOperation::Add(AddOperation::new()),
            &[complex_input.r#type().into_owned(), complex_input.r#type().into_owned()],
        );
        let error = complex_definition
            .interpret_with_trace(vec![complex_input.clone(), complex_input], &options, &mut trace)
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: REFERENCE_READ_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::C128,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );

        // A lifted infinite constant fails at `position: "input"` with its exact input index before the operation runs.
        let constant_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let constant_definition: KernelDefinition = KernelDefinition::trace(constant_call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = context.lift(ArrayIrValue::Array(Array::scalar(f32::NEG_INFINITY)?))?;
            let sum = context
                .bind(ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())), vec![], &[left, right])?
                .remove(0);
            references[1].write(&sum)
        })
        .unwrap();
        let constant_error = constant_definition
            .interpret_with_trace(vec![Array::scalar(1f32).unwrap()], &options, &mut trace)
            .unwrap_err();
        assert_eq!(
            constant_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: ADD_OPERATION_NAME,
                position: "input",
                value: 1,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_debug_options_with_coordinate_filter() {
        let options = KernelDebugOptions::new().with_coordinate_filter(vec![2]);
        assert_eq!(options.coordinate_filter(), Some(&[2][..]));
        assert_eq!(options.clone().without_coordinate_filter(), KernelDebugOptions::new());

        // Only the selected grid point contributes trace entries, while all grid points still execute and enforce
        // replay budgets and numerical checks.
        let copy = definition(true, false);
        let input = Array::vector(vec![10i32, 20, 30, 40]).unwrap();
        let mut trace = Vec::new();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(vec![input.clone()]));
        assert_eq!(
            trace.iter().map(|entry| (entry.coordinate().to_vec(), entry.operation())).collect::<Vec<_>>(),
            vec![(vec![2], REFERENCE_READ_OPERATION_NAME), (vec![2], REFERENCE_WRITE_OPERATION_NAME)],
        );

        // Step limits still count unfiltered grid points.
        let limited = options.clone().with_maximum_steps(5);
        let error = copy.interpret_with_trace(vec![input], &limited, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 5,
                coordinate: vec![1],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());

        // Numerical checks still inspect unfiltered grid points.
        let mapping = copy.operation().parameters()[0].mapping().clone();
        let float_type = ArrayType::new_static(DataType::F32, [4]);
        let float_call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(float_type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap(),
                KernelParameter::new(float_type, KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let float_copy: KernelDefinition = KernelDefinition::trace(float_call, |(references, _coordinates)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        let error = float_copy
            .interpret_with_trace(
                vec![Array::vector(vec![1f32, f32::NAN, 3.0, 4.0]).unwrap()],
                &options.with_nan_checks(true),
                &mut trace,
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: REFERENCE_READ_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![1],
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_debug_options_without_coordinate_filter() {
        let copy = definition(true, false);
        let input = Array::vector(vec![10i32, 20, 30, 40]).unwrap();
        let filtered = KernelDebugOptions::new().with_coordinate_filter(vec![2]);
        let unfiltered = filtered.without_coordinate_filter();
        assert_eq!(unfiltered.coordinate_filter(), None);

        let mut trace = Vec::new();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &unfiltered, &mut trace), Ok(vec![input]));
        assert_eq!(
            trace.iter().map(|entry| (entry.coordinate().to_vec(), entry.operation())).collect::<Vec<_>>(),
            vec![
                (vec![0], REFERENCE_READ_OPERATION_NAME),
                (vec![0], REFERENCE_WRITE_OPERATION_NAME),
                (vec![1], REFERENCE_READ_OPERATION_NAME),
                (vec![1], REFERENCE_WRITE_OPERATION_NAME),
                (vec![2], REFERENCE_READ_OPERATION_NAME),
                (vec![2], REFERENCE_WRITE_OPERATION_NAME),
                (vec![3], REFERENCE_READ_OPERATION_NAME),
                (vec![3], REFERENCE_WRITE_OPERATION_NAME),
            ],
        );
    }

    #[test]
    fn test_kernel_debug_options_maximum_programs() {
        assert_eq!(KernelDebugOptions::new().maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(KernelDebugOptions::new().with_maximum_programs(0).maximum_programs(), 0);
    }

    #[test]
    fn test_kernel_debug_options_maximum_steps() {
        assert_eq!(KernelDebugOptions::new().maximum_steps(), Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS));
        assert_eq!(KernelDebugOptions::new().with_maximum_steps(0).maximum_steps(), Some(0));
        assert_eq!(KernelDebugOptions::new().without_maximum_steps().maximum_steps(), None);
    }

    #[test]
    fn test_kernel_debug_options_nan_checks() {
        assert!(!KernelDebugOptions::new().nan_checks());
        assert!(KernelDebugOptions::new().with_nan_checks(true).nan_checks());
    }

    #[test]
    fn test_kernel_debug_options_infinity_checks() {
        assert!(!KernelDebugOptions::new().infinity_checks());
        assert!(KernelDebugOptions::new().with_infinity_checks(true).infinity_checks());
    }

    #[test]
    fn test_kernel_debug_options_coordinate_filter() {
        assert_eq!(KernelDebugOptions::new().coordinate_filter(), None);
        assert_eq!(KernelDebugOptions::new().with_coordinate_filter(vec![1, 3]).coordinate_filter(), Some(&[1, 3][..]));
        assert_eq!(
            KernelDebugOptions::new()
                .with_coordinate_filter(vec![1, 3])
                .without_coordinate_filter()
                .coordinate_filter(),
            None,
        );
    }

    #[test]
    fn test_kernel_debug_options_debug_equality_and_hash() {
        let default_options = KernelDebugOptions::new();
        let custom_options = KernelDebugOptions::new()
            .with_maximum_programs(16)
            .without_maximum_steps()
            .with_nan_checks(true)
            .with_infinity_checks(true)
            .with_coordinate_filter(vec![1, 2]);

        assert_eq!(
            format!("{custom_options:?}"),
            "KernelDebugOptions { maximum_programs: 16, maximum_steps: None, nan_checks: true, \
             infinity_checks: true, coordinate_filter: Some([1, 2]) }",
        );
        assert_eq!(custom_options, custom_options.clone());
        assert_ne!(default_options, custom_options);

        let labels = HashMap::from([(default_options.clone(), "default"), (custom_options.clone(), "custom")]);
        assert_eq!(labels.get(&default_options), Some(&"default"));
        assert_eq!(labels.get(&custom_options), Some(&"custom"));
    }

    #[test]
    fn test_kernel_trace_entry_coordinate() {
        let entry = KernelTraceEntry {
            coordinate: vec![2, 3],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![],
            pending_copies: vec![],
        };
        assert_eq!(entry.coordinate(), &[2, 3]);
    }

    #[test]
    fn test_kernel_trace_entry_operation() {
        let entry = KernelTraceEntry {
            coordinate: vec![],
            operation: REFERENCE_WRITE_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![],
            pending_copies: vec![],
        };
        assert_eq!(entry.operation(), REFERENCE_WRITE_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_trace_entry_provenance() {
        let provenance = Provenance::scope(ProvenanceScope::new("layer"), Provenance::unknown());
        let entry = KernelTraceEntry {
            coordinate: vec![],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: provenance.clone(),
            accesses: vec![],
            pending_copies: vec![],
        };
        assert_eq!(entry.provenance(), &provenance);
    }

    #[test]
    fn test_kernel_trace_entry_accesses() {
        let access = KernelTraceAccess {
            input: 1,
            mode: ReferenceAccessMode::Write,
            root: 0,
            path: "/slice(axes=[])".to_owned(),
        };
        let entry = KernelTraceEntry {
            coordinate: vec![],
            operation: REFERENCE_WRITE_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![access.clone()],
            pending_copies: vec![],
        };
        assert_eq!(entry.accesses(), &[access]);
    }

    #[test]
    fn test_kernel_trace_entry_pending_copies() {
        let entry = KernelTraceEntry {
            coordinate: vec![],
            operation: WAIT_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![],
            pending_copies: vec![2, 5],
        };
        assert_eq!(entry.pending_copies(), &[2, 5]);
    }

    #[test]
    fn test_kernel_trace_entry_display() {
        let entry = KernelTraceEntry {
            coordinate: vec![2, 3],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: Provenance::default(),
            accesses: vec![KernelTraceAccess {
                input: 0,
                mode: ReferenceAccessMode::Read,
                root: 1,
                path: "/slice(axes=[0:2])".to_owned(),
            }],
            pending_copies: vec![4],
        };
        assert_eq!(
            entry.to_string(),
            format!("[2, 3] {REFERENCE_READ_OPERATION_NAME} input[0]=read(root[1]/slice(axes=[0:2])) pending=[4]"),
        );

        let scoped_entry = KernelTraceEntry {
            provenance: Provenance::scope(ProvenanceScope::new("layer"), Provenance::unknown()),
            ..entry
        };
        assert_eq!(
            scoped_entry.to_string(),
            format!(
                "[2, 3] {REFERENCE_READ_OPERATION_NAME} input[0]=read(root[1]/slice(axes=[0:2])) pending=[4] at layer",
            ),
        );
    }

    #[test]
    fn test_kernel_trace_entry_debug_equality_and_hash() {
        let read_entry = KernelTraceEntry {
            coordinate: vec![1],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: Provenance::unknown(),
            accesses: vec![KernelTraceAccess {
                input: 0,
                mode: ReferenceAccessMode::Read,
                root: 2,
                path: String::new(),
            }],
            pending_copies: vec![3],
        };
        let write_entry = KernelTraceEntry { operation: REFERENCE_WRITE_OPERATION_NAME, ..read_entry.clone() };

        assert_eq!(
            format!("{read_entry:?}"),
            "KernelTraceEntry { coordinate: [1], operation: \"reference_read\", provenance: Provenance(None), \
             accesses: [KernelTraceAccess { input: 0, mode: Read, root: 2, path: \"\" }], pending_copies: [3] }",
        );
        assert_eq!(read_entry, read_entry.clone());
        assert_ne!(read_entry, write_entry);

        let labels = HashMap::from([(read_entry.clone(), "read"), (write_entry.clone(), "write")]);
        assert_eq!(labels.get(&read_entry), Some(&"read"));
        assert_eq!(labels.get(&write_entry), Some(&"write"));
    }

    #[test]
    fn test_kernel_trace_access_input() {
        let access = KernelTraceAccess { input: 3, mode: ReferenceAccessMode::Read, root: 0, path: String::new() };
        assert_eq!(access.input(), 3);
    }

    #[test]
    fn test_kernel_trace_access_mode() {
        let access = KernelTraceAccess { input: 0, mode: ReferenceAccessMode::Consume, root: 0, path: String::new() };
        assert_eq!(access.mode(), ReferenceAccessMode::Consume);
    }

    #[test]
    fn test_kernel_trace_access_root() {
        let access = KernelTraceAccess { input: 0, mode: ReferenceAccessMode::Read, root: 4, path: String::new() };
        assert_eq!(access.root(), 4);
    }

    #[test]
    fn test_kernel_trace_access_path() {
        let access = KernelTraceAccess {
            input: 0,
            mode: ReferenceAccessMode::Read,
            root: 0,
            path: "/slice(axes=[0:2])".to_owned(),
        };
        assert_eq!(access.path(), "/slice(axes=[0:2])");
    }

    #[test]
    fn test_kernel_trace_access_display() {
        let root_access = KernelTraceAccess { input: 0, mode: ReferenceAccessMode::Read, root: 1, path: String::new() };
        assert_eq!(root_access.to_string(), "input[0]=read(root[1])");

        let sliced_access = KernelTraceAccess {
            input: 2,
            mode: ReferenceAccessMode::Write,
            root: 3,
            path: "/slice(axes=[0:2])".to_owned(),
        };
        assert_eq!(sliced_access.to_string(), "input[2]=write(root[3]/slice(axes=[0:2]))");
    }

    #[test]
    fn test_kernel_trace_access_debug_equality_and_hash() {
        let read_access = KernelTraceAccess {
            input: 0,
            mode: ReferenceAccessMode::Read,
            root: 1,
            path: "/slice(axes=[0:2])".to_owned(),
        };
        let write_access = KernelTraceAccess { mode: ReferenceAccessMode::Write, ..read_access.clone() };

        assert_eq!(
            format!("{read_access:?}"),
            "KernelTraceAccess { input: 0, mode: Read, root: 1, path: \"/slice(axes=[0:2])\" }",
        );
        assert_eq!(read_access, read_access.clone());
        assert_ne!(read_access, write_access);

        let labels = HashMap::from([(read_access.clone(), "read"), (write_access.clone(), "write")]);
        assert_eq!(labels.get(&read_access), Some(&"read"));
        assert_eq!(labels.get(&write_access), Some(&"write"));
    }

    #[test]
    fn test_kernel_definition_interpret() {
        let input = Array::scalar(17i32).unwrap();
        assert_eq!(definition(false, false).interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));
        assert_eq!(input, Array::scalar(17i32).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_reduction() {
        let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let definition = value_definition(
            ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum)),
            &[input.r#type().into_owned()],
        );
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::vector(vec![6i32, 15]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_scaled_dot() {
        let inputs = vec![
            Array::matrix(1, 4, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::matrix(4, 1, vec![1.0f32, 1.0, 1.0, 1.0]).unwrap(),
            Array::matrix(1, 2, vec![2.0f32, 4.0]).unwrap(),
            Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap(),
        ];
        let definition = value_definition(
            ArrayOperation::ScaledDot(ScaledDotOperation::new(
                ScaledDotOperation::default_dimensions(2).unwrap(),
                DataType::F32,
                true,
                true,
            )),
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
        );
        let expected = vec![Array::matrix(1, 1, vec![62.0f32]).unwrap()];
        assert_eq!(definition.interpret(inputs, 1), Ok(expected));
    }

    #[test]
    fn test_kernel_definition_interpret_vector_add() {
        assert_eq!(
            definition(true, true).interpret(
                vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![5i32, 6, 7, 8]).unwrap()],
                4,
            ),
            Ok(vec![Array::vector(vec![6i32, 8, 10, 12]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_parallel_accumulation() {
        // Every parallel grid point accumulates into its own window of one element.
        let mapping = definition(true, false).operation().parameters()[0].mapping().clone();
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadWrite,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let update = context.lift(ArrayIrValue::Array(Array::vector(vec![10i32])?))?;
            context.bind(ReferenceAddUpdateOperation::new(), vec![], &[references[0].clone(), update])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()], 4),
            Ok(vec![Array::vector(vec![11i32, 12, 13, 14]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_first_step_initialization() {
        // Every output tile is zeroed at `k == 0` and then accumulates along the sequential axis `k`.
        let definition = carried_matmul_definition([4, 4, 4], 2, BoundaryPolicy::InBounds);
        let left = Array::matrix(4, 4, (1..=16).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 4, (1..=16).rev().map(|value| value as f32).collect()).unwrap();
        let expected = Array::matrix(
            4,
            4,
            vec![
                80.0f32, 70.0, 60.0, 50.0, 240.0, 214.0, 188.0, 162.0, 400.0, 358.0, 316.0, 274.0, 560.0, 502.0, 444.0,
                386.0,
            ],
        )
        .unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));

        // With a single step along `k`, its coordinate is always zero.
        let definition = carried_matmul_definition([2, 2, 2], 2, BoundaryPolicy::InBounds);
        let left = Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let right = Array::matrix(2, 2, vec![5.0f32, 6.0, 7.0, 8.0]).unwrap();
        let expected = Array::matrix(2, 2, vec![19.0f32, 22.0, 43.0, 50.0]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_interpret_first_step_initialization_masked_edges() {
        // Every step after the first loads the valid elements that the previous step published into its fresh tile.
        let definition = carried_matmul_definition([3, 4, 3], 2, BoundaryPolicy::Masked);
        let left = Array::matrix(3, 4, (1..=12).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 3, (1..=12).map(|value| value as f32).collect()).unwrap();
        let expected =
            Array::matrix(3, 3, vec![70.0f32, 80.0, 90.0, 158.0, 184.0, 210.0, 246.0, 288.0, 330.0]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_interpret_coordinates() {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = mapping.add_input(ArrayIrType::Dimension(DimensionType::new(
            "coordinate",
            DimensionBounds::non_negative(None).unwrap(),
        )));
        let mapping = BlockMapping::new(
            mapping.build(vec![coordinate], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I64, [4]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, coordinates)| {
            let context = coordinates[0].context();
            let value = context
                .bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &coordinates)?
                .remove(0);
            context.bind(
                ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }]),
                vec![],
                &[references[0].clone(), value],
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 4), Ok(vec![Array::vector(vec![0i64, 1, 2, 3]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_dynamic_index() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let index = references[1].read()?;
            let value = references[0]
                .context()
                .bind(
                    ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Dynamic,
                    }]),
                    vec![],
                    &[references[0].clone(), index],
                )?
                .remove(0);
            references[2].write(&value)
        })
        .unwrap();
        let inputs = vec![Array::vector(vec![10i32, 20, 30, 40]).unwrap(), Array::scalar(2i64).unwrap()];
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::scalar(30i32).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_while_loop() {
        // Sums `1 + 2 + 3 + 4 = 10` across four iterations of a bounded `while` loop carrying `(iteration, sum)`.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::I32).into();

        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let iteration = condition.add_input(scalar_type.clone());
        condition.add_input(scalar_type.clone());
        let limit = condition.add_constant(ArrayIrValue::Array(Array::scalar(4i32).unwrap()));
        let predicate = condition
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan))),
                vec![],
                vec![iteration, limit],
                None,
            )
            .unwrap()[0];
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();

        let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let iteration = loop_body.add_input(scalar_type.clone());
        let accumulator = loop_body.add_input(scalar_type);
        let one = loop_body.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
        let next_iteration = loop_body
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                vec![iteration, one],
                None,
            )
            .unwrap()[0];
        let next_accumulator = loop_body
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                vec![accumulator, next_iteration],
                None,
            )
            .unwrap()[0];
        let loop_body = loop_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![next_iteration, next_accumulator],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let condition_region = body.import_region(condition.entry_region_ref());
        let body_region = body.import_region(loop_body.entry_region_ref());
        let zero = body.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let results = body
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(4).unwrap()),
                vec![condition_region, body_region],
                vec![zero, zero],
                None,
            )
            .unwrap()
            .to_vec();
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, results[1]], None)
            .unwrap();
        let definition = KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(10i32).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_rejects_scan() {
        let mut scan_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        scan_body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_body.add_input(ArrayType::scalar(DataType::I32).into());
        let scan_body = scan_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![carry],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();

        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let scan_region = body.import_region(scan_body.entry_region_ref());
        let initial = body.add_constant(ArrayIrValue::Array(Array::scalar(7i32).unwrap()));
        let scanned = body
            .add_instruction(
                ArrayIrOperation::Scan(ScanOperation::new(1, 3usize)),
                vec![scan_region],
                vec![initial],
                None,
            )
            .unwrap()[0];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, scanned], None).unwrap();
        let definition = KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let region = definition.body().entry_region_ref().id();
        assert_eq!(
            definition.interpret(vec![], 1),
            Err(ProgramError::custom(KernelInitializationError::UnsupportedOperation {
                operation: SCAN_OPERATION_NAME,
                instruction: InstructionId::new(region, 0),
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_rejects_dynamic_grid() {
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(4)).unwrap());
        let call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _coordinates)| {
            let zero = zeros::<i32, _>(references[0].context(), [1])?;
            references[0].write(&zero)
        })
        .unwrap();
        let mut trace = Vec::new();
        for error in [
            definition.interpret(vec![], 4).unwrap_err(),
            definition.interpret_with_options(vec![], &KernelDebugOptions::new()).unwrap_err(),
            definition.interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace).unwrap_err(),
        ] {
            assert_eq!(
                error.downcast_custom::<KernelInitializationError>(),
                Some(&KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" }),
            );
        }
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_budget() {
        // Adding zero to the coordinate hides the separable tiling proof, so qualification enumerates the grid.
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let coordinate = mapping.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let zero = DimensionValue::constant(0).unwrap();
        let zero_id = mapping.add_constant(ArrayIrValue::Dimension(zero.clone()));
        let start = mapping
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, zero.r#type().as_ref()).unwrap(),
                vec![],
                vec![coordinate, zero_id],
                None,
            )
            .unwrap()[0];
        let mapping = BlockMapping::new(
            mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(mapping.tiling_axes(), None);
        let r#type = ArrayType::new_static(DataType::I32, [2]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap(),
                KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        let input = Array::vector(vec![3i32, 5]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![input.clone()]));
        let error = definition.interpret(vec![input], 1).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_budget_skips_tiled_proofs() {
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(definition(true, false).interpret(vec![input.clone()], 0), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_interpret_budget_repeated_axes() {
        // Copies the diagonal of a 3 by 3 matrix into a 3 by 1 matrix. The read-only source qualifies via starts
        // affine in at most one input even when `maximum_programs` is zero.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(3), GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3, 3]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1, 1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [3, 1]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, 1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let parameters = operation.parameters();
        assert_eq!(parameters[0].mapping().tiling_axes(), Some(vec![Some(0), Some(0)]));
        assert_eq!(parameters[1].mapping().tiling_axes(), Some(vec![Some(0), None]));
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();

        let input = Array::matrix(3, 3, vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(definition.interpret(vec![input], 0), Ok(vec![Array::matrix(3, 1, vec![1i32, 5, 9]).unwrap()]));

        // A write-only output whose block axes repeat a grid coordinate still requires enumeration and fails below the
        // grid size.
        let diagonal_write = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(3), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3, 3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1, 1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let diagonal_write_definition: KernelDefinition =
            KernelDefinition::trace(diagonal_write, |(references, _coordinates)| {
                let zero = zeros::<i32, _>(references[0].context(), [1, 1])?;
                references[0].write(&zero)
            })
            .unwrap();
        assert_eq!(
            diagonal_write_definition.interpret(vec![], 2),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit { programs: 3, maximum: 2 })),
        );
        assert_eq!(
            diagonal_write_definition.interpret(vec![], 3),
            Err(ProgramError::custom(KernelInitializationError::IncompleteOutput { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_without_step_limit() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(2);
        let error = definition.interpret_with_options(vec![input.clone()], &options).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_interpret_scratch() {
        let operation = definition(false, false).operation().clone();
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _coordinates)| {
            let scratch = references[0]
                .context()
                .bind(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap(), vec![], &[])?
                .remove(0);
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(23i32).unwrap()], 1),
            Ok(vec![Array::scalar(23i32).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_write_only_read_back() {
        // The first output is written with zeros, accumulated into, and then read back into the second output.
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let zero = context.lift(ArrayIrValue::Array(Array::scalar(0i32)?))?;
            references[1].write(&zero)?;
            let input = references[0].read()?;
            context.bind(ReferenceAddUpdateOperation::new(), vec![], &[references[1].clone(), input])?;
            references[2].write(&references[1].read()?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i32).unwrap()], 1),
            Ok(vec![Array::scalar(7i32).unwrap(), Array::scalar(7i32).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_nested_scratch() {
        let operation = definition(false, false).operation().clone();
        let branch = KernelDefinition::<NoKernelExtension>::trace(operation.clone(), |(references, _coordinates)| {
            let scratch = references[0]
                .context()
                .bind(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap(), vec![], &[])?
                .remove(0);
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let predicate = context.lift(ArrayIrValue::Array(Array::scalar(true).unwrap()))?;
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch.body().clone(), branch.body().clone()],
                &[predicate, references[0].clone(), references[1].clone()],
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(31i32).unwrap()], 1),
            Ok(vec![Array::scalar(31i32).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_storage_without_zero() {
        // `f8e8m0fnu` cannot represent zero, so its write-only output and scratch storage must not be zero filled.
        let r#type = ArrayType::new_static(DataType::F8E8M0FNU, [2]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation.clone(), |(references, _)| {
            let scratch = references[0]
                .context()
                .bind(ScratchOperation::new(r#type.clone(), 1).unwrap(), vec![], &[])?
                .remove(0);
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        let input = Array::new(r#type.clone(), vec![0x7f, 0x83]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(vec![input.clone()]),
        );

        // Reading an element of the scratch storage that was never written still fails qualification.
        let definition = KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            let context = references[0].context();
            let scratch = context.bind(ScratchOperation::new(r#type.clone(), 1).unwrap(), vec![], &[])?.remove(0);
            let value = Array::new(ArrayType::scalar(DataType::F8E8M0FNU), vec![0x7f])?;
            let value = context.lift(ArrayIrValue::Array(value))?;
            let write = ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Static(0),
            }]);
            context.bind(write, vec![], &[scratch.clone(), value])?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        let region = definition.body().entry_region_ref().id();
        let error = definition.interpret(vec![input], 1).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_tile_load_and_tile_store() {
        // Loads masked tiles of 2 elements from an input of 5 elements with `-1` padding and stores them through a
        // masked `TileStoreOperation` into an already initialized read-write output of 5 elements.
        let call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(3), GridExecution::Sequential)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [5]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (
                    ArrayType::new_static(DataType::I32, [5]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let coordinate_type = <&DimensionType>::try_from(coordinates[0].r#type().as_ref()).unwrap().clone();
            let two = DimensionValue::constant(2)?;
            let two_value = context.lift(ArrayIrValue::Dimension(two.clone()))?;
            let start = context
                .bind(
                    ArrayIrOperation::from(DimensionMulOperation::new(&coordinate_type, two.r#type().as_ref())?),
                    vec![],
                    &[coordinates[0].clone(), two_value],
                )?
                .remove(0);
            let padding = context.lift(ArrayIrValue::Array(Array::scalar(-1i32)?))?;
            let load_inputs = [references[0].clone(), start.clone(), padding];
            let load_types = load_inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked)?.with_input_types(&load_types)?;
            let tile = context.bind(load, vec![], &load_inputs)?.remove(0);

            let increment = context.lift(ArrayIrValue::Array(Array::vector(vec![10i32, 10])?))?;
            let updated = context
                .bind(ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())), vec![], &[tile, increment])?
                .remove(0);
            let store_inputs = [references[1].clone(), start, updated];
            let store_types = store_inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)?.with_input_types(&store_types)?;
            context.bind(store, vec![], &store_inputs)?;
            Ok(())
        })
        .unwrap();

        let source = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let initial = Array::vector(vec![0i32; 5]).unwrap();
        let expected = vec![Array::vector(vec![11i32, 12, 13, 14, 15]).unwrap()];
        assert_eq!(definition.interpret(vec![source.clone(), initial.clone()], 3), Ok(expected.clone()));

        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(
                vec![source, initial],
                &KernelDebugOptions::new().with_coordinate_filter(vec![2]),
                &mut trace,
            ),
            Ok(expected),
        );
        assert_eq!(
            trace.iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![DIMENSION_MUL_OPERATION_NAME, TILE_LOAD_OPERATION_NAME, ADD_OPERATION_NAME, TILE_STORE_OPERATION_NAME],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_async_copy() {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = mapping.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let mapping = BlockMapping::new(
            mapping.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [2]);
        let output_type = input_type
            .clone()
            .with_memory(Memory::Host { pinned: false })
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(input_type, KernelParameterAccess::ReadOnly, mapping.clone()).unwrap(),
                KernelParameter::new(output_type.clone(), KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), references[1].clone()])?
                .remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let input = Array::vector(vec![17i32, 29]).unwrap();
        let expected = vec![Array::from_elements(output_type, &[17i32, 29]).unwrap()];
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(expected.clone()));
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(expected),
        );
        assert_eq!(
            trace.iter().map(|entry| entry.operation()).collect::<Vec<_>>(),
            vec![ASYNC_COPY_OPERATION_NAME, WAIT_OPERATION_NAME],
        );
        assert_eq!(trace[0].pending_copies(), Vec::<usize>::new());
        assert_eq!(trace[1].pending_copies(), vec![2]);
        assert_eq!(trace[1].accesses()[0].mode(), ReferenceAccessMode::Consume);
        assert_eq!(trace[1].accesses()[0].root(), 2);
        assert_eq!(input, Array::vector(vec![17i32, 29]).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_async_copy_across_condition() {
        // Double buffering, where a condition computes on other storage while the copy is pending.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let branches = [5i32, 7].map(|value| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(operation.parameters()[2].body_type());
            let value = branch.add_constant(ArrayIrValue::Array(Array::scalar(value).unwrap()));
            branch
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        });
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), references[1].clone()])?
                .remove(0);
            let predicate = context.lift(ArrayIrValue::Array(Array::scalar(true)?))?;
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                branches.to_vec(),
                &[predicate, references[2].clone()],
            )?;
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let input = Array::vector(vec![17i32, 29]).unwrap();
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(vec![input, Array::scalar(5i32).unwrap()]),
        );
        // The branch replays with the pending copy that the body issued before entering it.
        assert_eq!(
            trace.iter().map(|entry| (entry.operation(), entry.pending_copies().to_vec())).collect::<Vec<_>>(),
            vec![
                (ASYNC_COPY_OPERATION_NAME, vec![]),
                (CONDITION_OPERATION_NAME, vec![2]),
                (REFERENCE_WRITE_OPERATION_NAME, vec![2]),
                (WAIT_OPERATION_NAME, vec![2]),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_masked_edges() {
        let mapping = tiled_mapping(vec![2, 2]);
        let r#type = ArrayType::new_static(DataType::I32, [5, 3]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(3), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(2), GridExecution::Parallel),
            ])
            .unwrap(),
            vec![
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap(),
                KernelParameter::new(r#type.clone(), KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::matrix(2, 2, vec![true; 4])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::matrix(2, 2, vec![-7i32; 4])?))?;
            let value = context
                .bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask.clone(), other])?
                .remove(0);
            context.bind(MaskedStoreOperation::new(), vec![], &[references[1].clone(), value, mask])?;
            Ok(())
        })
        .unwrap();
        let input = Array::from_elements(r#type, &(0..15i32).collect::<Vec<_>>()).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 6), Ok(vec![input.clone()]));
        assert_eq!(input.elements::<i32>().unwrap(), (0..15i32).collect::<Vec<_>>());
    }

    #[test]
    fn test_kernel_definition_interpret_masked_edges_without_zero() {
        // The private edge tiles of the `f8e8m0fnu` input and of its write-only copy cannot be zero filled. The
        // explicit fill of the masked load is the only padding value that reaches the second output.
        let masked = tiled_mapping(vec![2]);
        let in_bounds = BlockMapping::new(masked.program().clone(), vec![2], BoundaryPolicy::InBounds).unwrap();
        let r#type = ArrayType::new_static(DataType::F8E8M0FNU, [3]);
        let padded_type = ArrayType::new_static(DataType::F8E8M0FNU, [4]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, masked.clone()).unwrap(),
                KernelParameter::new(r#type.clone(), KernelParameterAccess::WriteOnly, masked).unwrap(),
                KernelParameter::new(padded_type.clone(), KernelParameterAccess::WriteOnly, in_bounds).unwrap(),
            ],
        )
        .unwrap();
        let tile_type = ArrayType::new_static(DataType::F8E8M0FNU, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, true])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::new(tile_type.clone(), vec![0x81, 0x81])?))?;
            let value = context
                .bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask.clone(), other])?
                .remove(0);
            context.bind(MaskedStoreOperation::new(), vec![], &[references[1].clone(), value.clone(), mask])?;
            references[2].write(&value)
        })
        .unwrap();
        let input = Array::new(r#type, vec![0x7f, 0x80, 0x83]).unwrap();
        assert_eq!(
            definition.interpret(vec![input.clone()], 2),
            Ok(vec![input, Array::new(padded_type, vec![0x7f, 0x80, 0x83, 0x81]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_window_mask() {
        // The first window is a masked edge window whose second grid point has one valid element, while every element
        // of the in-bounds output windows is valid. Each output records the mask of one window.
        let masked = tiled_mapping(vec![2]);
        let in_bounds = BlockMapping::new(masked.program().clone(), vec![2], BoundaryPolicy::InBounds).unwrap();
        let output_type = ArrayType::new_static(DataType::Boolean, [4]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    masked,
                )
                .unwrap(),
                KernelParameter::new(output_type.clone(), KernelParameterAccess::WriteOnly, in_bounds.clone()).unwrap(),
                KernelParameter::new(output_type, KernelParameterAccess::WriteOnly, in_bounds).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let masked = context.bind(WindowMaskOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            references[1].write(&masked)?;
            let in_bounds = context.bind(WindowMaskOperation::new(), vec![], &[references[2].clone()])?.remove(0);
            references[2].write(&in_bounds)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2),
            Ok(vec![
                Array::vector(vec![true, true, true, false]).unwrap(),
                Array::vector(vec![true, true, true, true]).unwrap(),
            ]),
        );

        // `WindowMaskOperation` with non-empty transforms, explicit host memory, strided layout, and sharding that
        // varies along a manual axis projects tile validity through the transforms while preserving memory and
        // sharding and clearing physical layout.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 2).with_varying_manual_axes(["x"]).unwrap();
        let placed_type = ArrayType::new_static(DataType::I32, [2, 3])
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])))
            .with_sharding(Some(sharding))
            .unwrap();
        let mask_row_sharding = Sharding::replicated(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap(),
            1,
        )
        .with_varying_manual_axes(["x"])
        .unwrap();
        let mask_output_type = ArrayType::new_static(DataType::Boolean, [4])
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(Some(mask_row_sharding))
            .unwrap();
        let unsharded_placed_type = placed_type.clone().with_sharding(None).unwrap();
        let unsharded_mask_output_type = mask_output_type.clone().with_sharding(None).unwrap();
        let placed_call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                (
                    unsharded_placed_type,
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2, 2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::Constant(0), MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    unsharded_mask_output_type,
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let placed_definition: KernelDefinition = KernelDefinition::trace(placed_call, |(references, _coordinates)| {
            let row_mask = references[0]
                .context()
                .bind(
                    WindowMaskOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Static(1),
                    }]),
                    vec![],
                    &[references[0].clone()],
                )?
                .remove(0);
            let ArrayIrType::Array(row_mask_type) = row_mask.r#type().into_owned() else { unreachable!() };
            assert_eq!(row_mask_type.layout(), None);
            assert_eq!(row_mask_type.memory(), Memory::Host { pinned: true });
            references[1].write(&row_mask)
        })
        .unwrap();
        let placed_input = Array::from_elements(placed_type, &[1i32, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(
            placed_definition.interpret(vec![placed_input], 2),
            Ok(vec![Array::from_elements(mask_output_type, &[true, true, true, false]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_window_mask_store() {
        // A store under the validity mask of its own window initializes the write-only output, and only the valid
        // elements of the edge window are published.
        let mapping = tiled_mapping(vec![2]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = context.bind(WindowMaskOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            context.bind(MaskedStoreOperation::new(), vec![], &[references[0].clone(), value, mask])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_complementary_masked_stores() {
        // Stores under a runtime mask and its negation together initialize the write-only output, in either order.
        let mapping =
            BlockMapping::new(tiled_mapping(vec![2]).program().clone(), vec![2], BoundaryPolicy::InBounds).unwrap();
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        for complement_first in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(operation.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(operation.coordinate_types()[0].clone()));
            let first = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            let second = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![3i32, 4]).unwrap()));
            let constant = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()));
            let not = ArrayIrOperation::Array(ArrayOperation::Not(NotOperation::new()));
            let mask = builder.add_instruction(not.clone(), vec![], vec![constant], None).unwrap()[0];
            let complement = builder.add_instruction(not, vec![], vec![mask], None).unwrap()[0];
            let stores = if complement_first {
                [(second, complement), (first, mask)]
            } else {
                [(first, mask), (second, complement)]
            };
            for (value, mask) in stores {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                    .unwrap();
            }
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            let definition: KernelDefinition = KernelDefinition::new(operation.clone(), body).unwrap();
            assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![1i32, 4, 1, 4]).unwrap()]));
        }
    }

    #[test]
    fn test_kernel_definition_interpret_masked_other() {
        let mapping = tiled_mapping(vec![4]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(1), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadOnly,
                    mapping.clone(),
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::vector(vec![7i32; 4])?))?;
            let value =
                context.bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask, other])?.remove(0);
            references[1].write(&value)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2]).unwrap()], 1),
            Ok(vec![Array::vector(vec![1i32, 7, 7, 7]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_masked_swap_preserves_inactive_storage() {
        let mapping = tiled_mapping(vec![4]);
        let r#type = ArrayType::new_static(DataType::I32, [5]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadWrite, mapping.clone()).unwrap(),
                KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9i32, 10, 11, 12])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::vector(vec![-1i32; 4])?))?;
            let old = context
                .bind(MaskedSwapOperation::new(), vec![], &[references[0].clone(), replacement, mask, other])?
                .remove(0);
            references[1].write(&old)
        })
        .unwrap();
        let input = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let expected =
            vec![Array::vector(vec![9i32, 2, 11, 12, 9]).unwrap(), Array::vector(vec![1i32, -1, 3, 4, 5]).unwrap()];
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(expected));
        assert_eq!(input.elements::<i32>().unwrap(), vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_kernel_definition_interpret_masked_atomic_add_update() {
        // Overlapping masked windows across parallel grid points intersect their explicit mask with window validity.
        let operation = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![3],
                    boundary: BoundaryPolicy::Masked,
                    starts: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let update = context.lift(ArrayIrValue::Array(Array::vector(vec![10i32, 20, 30])?))?;
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();
        let input = Array::vector(vec![1i32, 2, 3]).unwrap();
        // Grid point 0 covers `[0, 1, 2]` with mask `[true, false, true]`, adding `10` at `0` and `30` at `2`.
        // Grid point 1 covers `[1, 2]` with validity `[true, true, false]` intersected with `[true, false, true]` to
        // `[true, false, false]`, adding `10` at `1` and leaving padding untouched.
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![Array::vector(vec![11i32, 12, 33]).unwrap()]));
        assert_eq!(input, Array::vector(vec![1i32, 2, 3]).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_masked_dead_swap_is_store() {
        let mapping = tiled_mapping(vec![2]);
        let r#type = ArrayType::new_static(DataType::I32, [3]);
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
        let operation = KernelCallOperation::new(
            grid.clone(),
            vec![KernelParameter::new(r#type.clone(), KernelParameterAccess::WriteOnly, mapping.clone()).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));

        // A swap whose old value is used reads the padded edge window, so qualification still rejects it.
        let operation = KernelCallOperation::new(
            grid,
            vec![
                KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadWrite, mapping.clone()).unwrap(),
                KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            let old = context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?.remove(0);
            references[1].write(&old)
        })
        .unwrap();
        let error = definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 2).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_SWAP_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_masked_copies() {
        /// A well-typed masked copy with one repeated element mask and independently initialized destination storage.
        #[derive(Debug)]
        struct MaskedCopyCase {
            /// Immutable source elements.
            input: Vec<i32>,

            /// Destination elements before the masked stores.
            initial: Vec<i32>,

            /// Element mask, whose positive length is also the logical block width.
            mask: Vec<bool>,
        }

        impl MaskedCopyCase {
            /// Generates boundary cases covering empty arrays, unit tiles, aligned tiles, partial edge tiles, and
            /// inactive masks.
            fn generate() -> Vec<Self> {
                vec![
                    Self { input: vec![], initial: vec![], mask: vec![true] },
                    Self { input: vec![11], initial: vec![7], mask: vec![true] },
                    Self { input: vec![11], initial: vec![7], mask: vec![false] },
                    Self { input: vec![1, 2, 3, 4], initial: vec![10, 20, 30, 40], mask: vec![true, false] },
                    Self { input: vec![1, 2, 3, 4, 5], initial: vec![10, 20, 30, 40, 50], mask: vec![true, true] },
                    Self {
                        input: vec![1, 2, 3, 4, 5],
                        initial: vec![10, 20, 30, 40, 50],
                        mask: vec![true, false, true],
                    },
                    Self { input: vec![1, 2, 3, 4], initial: vec![10, 20, 30, 40], mask: vec![false, true, true] },
                    Self {
                        input: vec![1, 2, 3, 4, 5],
                        initial: vec![10, 20, 30, 40, 50],
                        mask: vec![false, false, false],
                    },
                ]
            }

            /// Computes expected immutable values without using kernel mappings, references, or array operations.
            fn expected(&self) -> Vec<i32> {
                self.input
                    .iter()
                    .zip(&self.initial)
                    .enumerate()
                    .map(|(index, (&input, &initial))| if self.mask[index % self.mask.len()] { input } else { initial })
                    .collect()
            }

            /// Constructs the same canonical typed kernel shape for each boundary case.
            fn kernel(&self) -> KernelDefinition {
                let block = self.mask.len();
                let programs = self.input.len().div_ceil(block);
                let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let coordinate_type =
                    DimensionType::new("coordinate", DimensionBounds::non_negative(Some(programs.max(1))).unwrap());
                let coordinate = mapping.add_input(coordinate_type.clone().into());
                let width = DimensionValue::constant(block).unwrap();
                let width_input = mapping.add_constant(ArrayIrValue::Dimension(width.clone()));
                let start = mapping
                    .add_instruction(
                        DimensionMulOperation::new(&coordinate_type, width.r#type().as_ref()).unwrap(),
                        vec![],
                        vec![coordinate, width_input],
                        None,
                    )
                    .unwrap()[0];
                let mapping = BlockMapping::new(
                    mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                    vec![block],
                    BoundaryPolicy::Masked,
                )
                .unwrap();
                let r#type = ArrayType::new_static(DataType::I32, vec![self.input.len()]);
                let operation = KernelCallOperation::new(
                    Grid::new(vec![GridAxis::new(Dimension::Static(programs), GridExecution::Parallel)]).unwrap(),
                    vec![
                        KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadOnly, mapping.clone()).unwrap(),
                        KernelParameter::new(r#type, KernelParameterAccess::ReadWrite, mapping).unwrap(),
                    ],
                )
                .unwrap();
                KernelDefinition::trace(operation, |(references, _coordinates)| {
                    let context = references[0].context();
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(self.mask.clone())?))?;
                    let other = context.lift(ArrayIrValue::Array(Array::vector(vec![0i32; block])?))?;
                    let value = context
                        .bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask.clone(), other])?
                        .remove(0);
                    context.bind(MaskedStoreOperation::new(), vec![], &[references[1].clone(), value, mask])?;
                    Ok(())
                })
                .unwrap()
            }
        }

        for case in MaskedCopyCase::generate() {
            let input = Array::vector(case.input.clone()).unwrap();
            let initial = Array::vector(case.initial.clone()).unwrap();
            assert_eq!(
                case.kernel().interpret(vec![input.clone(), initial.clone()], 5),
                Ok(vec![Array::vector(case.expected()).unwrap()]),
                "{case:?}",
            );
            assert_eq!(input.elements::<i32>().unwrap(), case.input, "{case:?}");
            assert_eq!(initial.elements::<i32>().unwrap(), case.initial, "{case:?}");
        }
    }

    #[test]
    fn test_kernel_definition_interpret_with_options() {
        let definition = value_definition(
            ArrayOperation::Add(AddOperation::new()),
            &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F32)],
        );
        let finite_inputs = vec![Array::scalar(1.5f32).unwrap(), Array::scalar(2.5f32).unwrap()];
        let strict = KernelDebugOptions::new()
            .with_maximum_programs(1)
            .with_maximum_steps(5)
            .with_nan_checks(true)
            .with_infinity_checks(true)
            .with_coordinate_filter(vec![99]);
        assert_eq!(
            definition.interpret_with_options(finite_inputs.clone(), &strict),
            Ok(vec![Array::scalar(4.0f32).unwrap()]),
        );

        // Program and step caps apply without trace collection, and `without_maximum_steps` lifts only the step cap.
        let program_error = definition
            .interpret_with_options(finite_inputs.clone(), &strict.clone().with_maximum_programs(0))
            .unwrap_err();
        assert_eq!(
            program_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 1, maximum: 0 }),
        );
        let step_error = definition
            .interpret_with_options(finite_inputs.clone(), &strict.clone().with_maximum_steps(3))
            .unwrap_err();
        assert_eq!(
            step_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 3,
                coordinate: vec![],
                operation: ADD_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            step_error.to_string(),
            format!("kernel interpretation exceeded 3 steps at grid point [] in `{ADD_OPERATION_NAME}`"),
        );
        assert_eq!(
            definition.interpret_with_options(finite_inputs, &strict.without_maximum_steps()),
            Ok(vec![Array::scalar(4.0f32).unwrap()]),
        );

        // NaN and infinity checks apply without trace collection.
        let nan_inputs = vec![Array::scalar(f32::INFINITY).unwrap(), Array::scalar(f32::NEG_INFINITY).unwrap()];
        let nan_error = definition
            .interpret_with_options(nan_inputs, &KernelDebugOptions::new().with_nan_checks(true))
            .unwrap_err();
        assert_eq!(
            nan_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        let infinite_inputs = vec![Array::scalar(f32::MAX).unwrap(), Array::scalar(f32::MAX).unwrap()];
        let infinity_error = definition
            .interpret_with_options(infinite_inputs, &KernelDebugOptions::new().with_infinity_checks(true))
            .unwrap_err();
        assert_eq!(
            infinity_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_caps_tiled_grids() {
        let error = definition(true, false)
            .interpret_with_options(
                vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()],
                &KernelDebugOptions::new().with_maximum_programs(3),
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 4, maximum: 3 }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_shares_grid_budget() {
        let error = definition(true, false)
            .interpret_with_options(
                vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()],
                &KernelDebugOptions::new().with_maximum_programs(4).with_maximum_steps(5),
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 5,
                coordinate: vec![1],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_preserves_provenance() {
        let operation = definition(false, false).operation().clone();
        let scope = ProvenanceScope::new("copy output");
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let value = references[0].read()?;
            references[1].context().invoke_with_provenance_scope(scope.clone(), || references[1].write(&value))
        })
        .unwrap();
        let error = definition
            .interpret_with_options(
                vec![Array::scalar(3i32).unwrap()],
                &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(2),
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::scope(scope, Provenance::unknown()),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_counts_empty_loop_regions() {
        // The loop carries one scalar that the body writes after it, and neither of its regions has instructions.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::I32).into();
        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        condition.add_input(scalar_type.clone());
        let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let carry = loop_body.add_input(scalar_type);
        let loop_body = loop_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![carry],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let condition = body.import_region(condition.entry_region_ref());
        let loop_body = body.import_region(loop_body.entry_region_ref());
        let initial = body.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let result = body
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(100).unwrap()),
                vec![condition, loop_body],
                vec![initial],
                None,
            )
            .unwrap()[0];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, result], None).unwrap();
        let definition = KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let error = definition
            .interpret_with_options(vec![], &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(4))
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 4,
                coordinate: vec![],
                operation: WHILE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_in_place_updates() {
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector_type.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                whole_array_parameter(vector_type, KernelParameterAccess::ReadOnly).unwrap(),
            ],
        )
        .unwrap();
        let add_update: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let update = references[1].read()?;
            references[0].context().bind(
                ReferenceAddUpdateOperation::new(),
                vec![],
                &[references[0].clone(), update],
            )?;
            Ok(())
        })
        .unwrap();
        let atomic_add_update: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let update = references[1].read()?;
            references[0].context().bind(
                ReferenceAtomicAddUpdateOperation::new(),
                vec![],
                &[references[0].clone(), update],
            )?;
            Ok(())
        })
        .unwrap();

        let nan_options = KernelDebugOptions::new().with_nan_checks(true);
        let infinity_options = KernelDebugOptions::new().with_infinity_checks(true);
        for (definition, operation) in [
            (&add_update, REFERENCE_ADD_UPDATE_OPERATION_NAME),
            (&atomic_add_update, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME),
        ] {
            let nan_error = definition
                .interpret_with_options(
                    vec![
                        Array::vector(vec![1.0f32, f32::INFINITY]).unwrap(),
                        Array::vector(vec![2.0f32, f32::NEG_INFINITY]).unwrap(),
                    ],
                    &nan_options,
                )
                .unwrap_err();
            assert_eq!(
                nan_error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::Nan {
                    operation,
                    position: "output",
                    value: 0,
                    element: 1,
                    data_type: DataType::F32,
                    coordinate: vec![],
                    provenance: Provenance::unknown(),
                }),
            );

            let infinity_error = definition
                .interpret_with_options(
                    vec![
                        Array::vector(vec![1.0f32, f32::MAX]).unwrap(),
                        Array::vector(vec![2.0f32, f32::MAX]).unwrap(),
                    ],
                    &infinity_options,
                )
                .unwrap_err();
            assert_eq!(
                infinity_error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::Infinity {
                    operation,
                    position: "output",
                    value: 0,
                    element: 1,
                    data_type: DataType::F32,
                    coordinate: vec![],
                    provenance: Provenance::unknown(),
                }),
            );
        }

        // Masked atomic additive updates inspect only active mask elements, so an untouched NaN at an inactive element
        // is ignored while `+Inf + (-Inf)` or overflow at an active element is reported at its logical element index.
        let masked_atomic: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let update = references[1].read()?;
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![false, true])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();
        let preserved = masked_atomic
            .interpret_with_options(
                vec![Array::vector(vec![f32::NAN, 1.0f32]).unwrap(), Array::vector(vec![0.0f32, 2.0f32]).unwrap()],
                &KernelDebugOptions::new().with_nan_checks(true).with_infinity_checks(true),
            )
            .unwrap();
        assert!(preserved[0].elements::<f32>().unwrap()[0].is_nan());
        assert_eq!(preserved[0].elements::<f32>().unwrap()[1], 3.0f32);

        let masked_nan_error = masked_atomic
            .interpret_with_options(
                vec![
                    Array::vector(vec![f32::NAN, f32::INFINITY]).unwrap(),
                    Array::vector(vec![0.0f32, f32::NEG_INFINITY]).unwrap(),
                ],
                &nan_options,
            )
            .unwrap_err();
        assert_eq!(
            masked_nan_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 1,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );

        let masked_infinity_error = masked_atomic
            .interpret_with_options(
                vec![Array::vector(vec![f32::NAN, f32::MAX]).unwrap(), Array::vector(vec![0.0f32, f32::MAX]).unwrap()],
                &infinity_options,
            )
            .unwrap_err();
        assert_eq!(
            masked_infinity_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 1,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(
                vec![input.clone()],
                &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(3),
                &mut trace,
            ),
            Ok(vec![input.clone()]),
        );
        assert_eq!(
            trace.iter().map(|entry| entry.operation()).collect::<Vec<_>>(),
            vec![REFERENCE_READ_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME],
        );
        assert_eq!(
            trace.iter().map(|entry| entry.coordinate().to_vec()).collect::<Vec<_>>(),
            vec![Vec::<usize>::new(), vec![]],
        );
        assert_eq!(trace[0].accesses()[0].mode(), ReferenceAccessMode::Read);
        assert_eq!(trace[0].accesses()[0].root(), 0);
        assert_eq!(trace[0].accesses()[0].path(), "/slice(axes=[])");
        assert_eq!(trace[1].accesses()[0].mode(), ReferenceAccessMode::Write);
        assert_eq!(trace[1].accesses()[0].root(), 1);
        assert_eq!(trace[0].pending_copies(), Vec::<usize>::new());
        let first = trace.clone();
        assert_eq!(
            definition.interpret_with_trace(
                vec![input.clone()],
                &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(3),
                &mut trace,
            ),
            Ok(vec![input]),
        );
        assert_eq!(trace, first);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan() {
        let definition = value_definition(
            ArrayOperation::Add(AddOperation::new()),
            &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F32)],
        );
        let inputs = vec![Array::scalar(f32::INFINITY).unwrap(), Array::scalar(f32::NEG_INFINITY).unwrap()];
        let mut trace = Vec::new();
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let error = definition.interpret_with_trace(inputs.clone(), &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            error.to_string(),
            format!("nan in `{ADD_OPERATION_NAME}` output 0 element 0 of type `f32` at grid point []"),
        );
        assert_eq!(trace.last().unwrap().operation(), ADD_OPERATION_NAME);
        let output = definition.interpret_with_trace(inputs, &KernelDebugOptions::new(), &mut trace).unwrap();
        assert!(output[0].elements::<f32>().unwrap()[0].is_nan());
        assert_eq!(trace.last().unwrap().operation(), REFERENCE_WRITE_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_input_formats() {
        for input in [
            Array::new(ArrayType::scalar(DataType::F8E4M3FN), vec![0x7f]).unwrap(),
            Array::scalar(Complex::new(0.0f64, f64::NAN)).unwrap(),
        ] {
            let data_type = input.r#type().data_type();
            let definition = value_definition(
                ArrayOperation::Add(AddOperation::new()),
                &[input.r#type().into_owned(), input.r#type().into_owned()],
            );
            let mut trace = Vec::new();
            let error = definition
                .interpret_with_trace(
                    vec![input.clone(), input],
                    &KernelDebugOptions::new().with_nan_checks(true),
                    &mut trace,
                )
                .unwrap_err();
            assert_eq!(
                error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::Nan {
                    operation: REFERENCE_READ_OPERATION_NAME,
                    position: "output",
                    value: 0,
                    element: 0,
                    data_type,
                    coordinate: vec![],
                    provenance: Provenance::unknown(),
                }),
            );
            assert_eq!(trace.len(), 1);
        }
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_skips_async_copy_storage() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), references[1].clone()])?
                .remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let mut trace = Vec::new();
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let outputs = definition
            .interpret_with_trace(vec![Array::scalar(f32::NAN).unwrap()], &options, &mut trace)
            .unwrap();
        assert_eq!(outputs[0].elements::<f32>().unwrap()[0].to_bits(), f32::NAN.to_bits());
        assert_eq!(
            trace.iter().map(|entry| entry.operation()).collect::<Vec<_>>(),
            vec![ASYNC_COPY_OPERATION_NAME, WAIT_OPERATION_NAME],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_skips_dead_swaps() {
        // Each program swaps a finite value into one element of a read-write vector whose first element is NaN. When
        // the old value is dead, the swap is a store that never reads the NaN, so ordinary, traced, and interleaved
        // execution agree. When the old value is copied to a second output, the swap reads it and reports the NaN.
        let mapping =
            BlockMapping::new(tiled_mapping(vec![1]).program().clone(), vec![1], BoundaryPolicy::InBounds).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
        let swap_definition = |masked: bool, live: bool| {
            let mut parameters =
                vec![KernelParameter::new(r#type.clone(), KernelParameterAccess::ReadWrite, mapping.clone()).unwrap()];
            if live {
                let output = KernelParameter::new(r#type.clone(), KernelParameterAccess::WriteOnly, mapping.clone());
                parameters.push(output.unwrap());
            }
            let operation = KernelCallOperation::new(grid.clone(), parameters).unwrap();
            KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _coordinates)| {
                let context = references[0].context();
                let value = context.lift(ArrayIrValue::Array(Array::vector(vec![3.0f32])?))?;
                let old = if masked {
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true])?))?;
                    let other = context.lift(ArrayIrValue::Array(Array::vector(vec![0.0f32])?))?;
                    let inputs = [references[0].clone(), value, mask, other];
                    context.bind(MaskedSwapOperation::new(), vec![], &inputs)?.remove(0)
                } else {
                    context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?.remove(0)
                };
                if live { references[1].write(&old) } else { Ok(()) }
            })
            .unwrap()
        };
        let input = Array::vector(vec![f32::NAN, 1.0f32]).unwrap();
        let updated = Array::vector(vec![3.0f32, 3.0f32]).unwrap();
        let options = KernelDebugOptions::new().with_nan_checks(true);
        for (masked, operation) in [(false, REFERENCE_SWAP_OPERATION_NAME), (true, MASKED_SWAP_OPERATION_NAME)] {
            // Dead swaps are traced as writes.
            let definition = swap_definition(masked, false);
            assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![updated.clone()]));
            let mut trace = Vec::new();
            assert_eq!(
                definition.interpret_with_trace(vec![input.clone()], &options, &mut trace),
                Ok(vec![updated.clone()]),
            );
            assert_eq!(
                trace
                    .iter()
                    .map(|entry| {
                        let modes = entry.accesses().iter().map(|access| access.mode()).collect::<Vec<_>>();
                        (entry.coordinate().to_vec(), entry.operation(), modes)
                    })
                    .collect::<Vec<_>>(),
                vec![
                    (vec![0], operation, vec![ReferenceAccessMode::Write]),
                    (vec![1], operation, vec![ReferenceAccessMode::Write]),
                ],
            );
            let executions = definition.interpret_interleavings(vec![input.clone()], &options, 2).unwrap();
            assert_eq!(executions.len(), 2);
            for execution in executions {
                assert_eq!(execution.result(), &Ok(vec![updated.clone()]));
                assert_eq!(execution.trace().len(), 2);
            }

            // A live old value is read, so the NaN check still reports it.
            let definition = swap_definition(masked, true);
            let outputs = definition.interpret(vec![input.clone()], 2).unwrap();
            assert_eq!(outputs[0], updated);
            assert_eq!(
                outputs[1].elements::<f32>().unwrap().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                vec![f32::NAN.to_bits(), 1.0f32.to_bits()],
            );
            let error = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace).unwrap_err();
            assert_eq!(
                error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::Nan {
                    operation,
                    position: "output",
                    value: 0,
                    element: 0,
                    data_type: DataType::F32,
                    coordinate: vec![0],
                    provenance: Provenance::unknown(),
                }),
            );
            assert_eq!(trace.last().unwrap().accesses()[0].mode(), ReferenceAccessMode::ReadWrite);
        }
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_failure() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let mut trace = Vec::new();
        let error = definition
            .interpret_with_trace(
                vec![input.clone()],
                &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(2),
                &mut trace,
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            error.to_string(),
            format!("kernel interpretation exceeded 2 steps at grid point [] in `{REFERENCE_WRITE_OPERATION_NAME}`"),
        );
        assert_eq!(
            trace.iter().map(|entry| entry.operation()).collect::<Vec<_>>(),
            vec![REFERENCE_READ_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME],
        );
        let error = definition
            .interpret_with_trace(
                vec![input],
                &KernelDebugOptions::new().with_maximum_programs(0).with_maximum_steps(2),
                &mut trace,
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 1, maximum: 0 }),
        );
        assert_eq!(error.to_string(), "kernel execution requires 1 grid points, exceeding the limit 0");
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_failed_selection() {
        // The second read selects an element of `f32[0]` at a dynamic index that the first read loads, so resolving
        // its reference view fails after the attempted binding is traced and charged.
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::F32, [0]), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let scope = ProvenanceScope::new("select element");
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let context = references[0].context();
            let index = references[1].read()?;
            let read = ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]);
            let value = context.invoke_with_provenance_scope(scope.clone(), || {
                Ok::<_, ProgramError>(context.bind(read, vec![], &[references[0].clone(), index])?.remove(0))
            })?;
            references[2].write(&value)
        })
        .unwrap();
        let inputs = vec![Array::vector(Vec::<f32>::new()).unwrap(), Array::scalar(0i64).unwrap()];
        let expected = ProgramError::from(TypeError::invalid("cannot dynamically index an empty reference axis"));
        assert_eq!(definition.interpret(inputs.clone(), 1), Err(expected.clone()));
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(inputs.clone(), &KernelDebugOptions::new(), &mut trace),
            Err(expected),
        );
        assert_eq!(
            trace
                .iter()
                .map(|entry| (entry.coordinate().to_vec(), entry.operation(), entry.provenance().clone()))
                .collect::<Vec<_>>(),
            vec![
                (vec![], REFERENCE_READ_OPERATION_NAME, Provenance::unknown()),
                (vec![], REFERENCE_READ_OPERATION_NAME, Provenance::scope(scope.clone(), Provenance::unknown())),
            ],
        );

        // The body entry, the first read, and the failing read each consume one replay step.
        let error = definition
            .interpret_with_options(inputs, &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(2))
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_READ_OPERATION_NAME,
                provenance: Provenance::scope(scope, Provenance::unknown()),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_qualifies_operations_bound_by_rules() {
        // An operation that a rule binds through its interpretation driver is qualified like the instructions of the
        // body, so it is traced, it consumes a replay step, and its outputs undergo the NaN check.
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::<TestExtension>::trace(call, |(references, _coordinates)| {
            let input = references[0].read()?;
            let output = references[0]
                .context()
                .bind(KernelOperation::Extension(TestExtension::Rebinding), vec![], &[input])?
                .remove(0);
            references[1].write(&output)
        })
        .unwrap();
        let mut trace = Vec::new();
        let options = KernelDebugOptions::new();
        assert_eq!(
            definition.interpret_with_trace(vec![Array::scalar(3.0f32).unwrap()], &options, &mut trace),
            Ok(vec![Array::scalar(0.0f32).unwrap()]),
        );
        assert_eq!(
            trace.iter().map(|entry| entry.operation()).collect::<Vec<_>>(),
            vec![REFERENCE_READ_OPERATION_NAME, "test_rebinding", SUB_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME],
        );

        // The body entry and every traced binding consume one replay step each, so a budget of three steps, which
        // admits the body entry, the read, and the extension, stops at the nested `sub`.
        let error = definition
            .interpret_with_options(
                vec![Array::scalar(3.0f32).unwrap()],
                &KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(3),
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 3,
                coordinate: vec![],
                operation: SUB_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
        );

        // `inf - inf` is NaN, which the NaN check reports at the nested `sub`.
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let inputs = vec![Array::scalar(f32::INFINITY).unwrap()];
        let error = definition.interpret_with_trace(inputs, &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Nan {
                operation: SUB_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_malformed_rule_binding() {
        /// Binds a `reference_read` without its reference input through its interpretation driver, which fails the
        /// validation of its reference access layout. It declares unordered I/O, so that simplification keeps it in a
        /// body.
        #[derive(Clone, Debug)]
        struct MalformedExtension;

        impl Operation for MalformedExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "test_malformed"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
            }
        }

        impl ReferenceAccessOperation for MalformedExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference accesses".to_owned(),
                })
            }
        }

        impl KernelExtension for MalformedExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<MalformedExtension>>>
            for MalformedExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<MalformedExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<MalformedExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = inputs;
                let operation = KernelOperation::Portable(ArrayIrOperation::from(ReferenceReadOperation::new()));
                driver.bind(context, operation, AttachedRegions::Empty, &[])
            }
        }

        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<MalformedExtension>>::new();
        builder
            .add_instruction(KernelOperation::Extension(MalformedExtension), vec![], vec![], None)
            .unwrap();
        let body = builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{REFERENCE_READ_OPERATION_NAME}` declares reference access at input 0 but has only 0 \
                 inputs",
            ))),
        );
        assert_eq!(
            trace.iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec!["test_malformed", REFERENCE_READ_OPERATION_NAME],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_rule_region_swaps() {
        /// Swaps 7 into a private reference that contains 99 inside a condition region that its rule creates, and
        /// returns the old value. That region belongs to another arena than the body, but it shares the numerical
        /// instruction identity of the first body instruction, so a dead swap there must not lower this live swap.
        #[derive(Clone, Debug)]
        struct PrivateSwapExtension;

        impl Operation for PrivateSwapExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "test_private_swap"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))])
            }
        }

        impl ReferenceAccessOperation for PrivateSwapExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference accesses".to_owned(),
                })
            }
        }

        impl KernelExtension for PrivateSwapExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<PrivateSwapExtension>>>
            for PrivateSwapExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<PrivateSwapExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<PrivateSwapExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = inputs;
                let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<PrivateSwapExtension>>::new();
                let reference =
                    branch.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))));
                let value = branch.add_constant(ArrayIrValue::Array(Array::scalar(7i32)?));
                let old = branch
                    .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, value], None)?
                    .to_vec();
                let branch = branch.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    old,
                    vec![Placeholder],
                    vec![Placeholder],
                )?;
                let inputs = [
                    ArrayIrValue::Array(Array::scalar(true)?),
                    ArrayIrValue::Reference(ArrayReference::new(Array::scalar(99i32)?)),
                ];
                let condition = KernelOperation::Portable(ArrayIrOperation::Condition(ConditionOperation::new()));
                driver.bind(context, condition, AttachedRegions::from(vec![branch.clone(), branch]), &inputs)
            }
        }

        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        for dead_swap in [false, true] {
            let definition =
                KernelDefinition::<PrivateSwapExtension>::trace(call.clone(), |(references, _coordinates)| {
                    let context = references[0].context();
                    let value = context.lift(ArrayIrValue::Array(Array::scalar(5i32)?))?;
                    if dead_swap {
                        context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
                    } else {
                        references[0].write(&value)?;
                    }
                    let old = context.bind(KernelOperation::Extension(PrivateSwapExtension), vec![], &[])?.remove(0);
                    references[1].write(&old)
                })
                .unwrap();
            let expected = vec![Array::scalar(5i32).unwrap(), Array::scalar(99i32).unwrap()];
            assert_eq!(definition.interpret(vec![], 1), Ok(expected.clone()));
            let mut trace = Vec::new();
            assert_eq!(definition.interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace), Ok(expected));
            assert_eq!(
                trace
                    .iter()
                    .map(|entry| {
                        let modes = entry.accesses().iter().map(KernelTraceAccess::mode).collect::<Vec<_>>();
                        (entry.operation(), modes)
                    })
                    .collect::<Vec<_>>(),
                vec![
                    (
                        if dead_swap { REFERENCE_SWAP_OPERATION_NAME } else { REFERENCE_WRITE_OPERATION_NAME },
                        vec![ReferenceAccessMode::Write],
                    ),
                    ("test_private_swap", vec![]),
                    (CONDITION_OPERATION_NAME, vec![]),
                    (REFERENCE_SWAP_OPERATION_NAME, vec![ReferenceAccessMode::ReadWrite]),
                    (REFERENCE_WRITE_OPERATION_NAME, vec![ReferenceAccessMode::Write]),
                ],
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_renamed_region_swaps() {
        // Non-singleton dimension arithmetic in the outer body populates `RegionInterpreter`'s type identity renaming,
        // so `ReplayRegionDriver::with_type_identity_renaming` clones the attached `ConditionOperation` branches into
        // a fresh `RegionArena`. Both branches still belong to the verified body, so their dead swaps on a masked
        // write-only parameter lower to stores instead of failing with `UninitializedRead` or `UnmaskedWindowAccess`.
        let mapping = tiled_mapping(vec![2]);
        let r#type = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap()],
        )
        .unwrap();
        let branches = [[5i32, 7], [11, 13]].map(|values| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(call.parameters()[0].body_type());
            let replacement = branch.add_constant(ArrayIrValue::Array(Array::vector(values.to_vec()).unwrap()));
            branch
                .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, replacement], None)
                .unwrap();
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        });
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let coordinate_type = <&DimensionType>::try_from(coordinates[0].r#type().as_ref()).unwrap().clone();
            let two = DimensionValue::constant(2)?;
            let two_value = context.lift(ArrayIrValue::Dimension(two.clone()))?;
            let start = context
                .bind(
                    ArrayIrOperation::from(DimensionMulOperation::new(&coordinate_type, two.r#type().as_ref())?),
                    vec![],
                    &[coordinates[0].clone(), two_value],
                )?
                .remove(0);
            let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
            let first = context
                .bind(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    &[start, zero],
                )?
                .remove(0);
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                branches.to_vec(),
                &[first, references[0].clone()],
            )?;
            Ok(())
        })
        .unwrap();

        let expected = vec![Array::vector(vec![5i32, 7, 11]).unwrap()];
        assert_eq!(definition.interpret(vec![], 2), Ok(expected.clone()));
        let mut trace = Vec::new();
        assert_eq!(definition.interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace), Ok(expected));
        assert_eq!(
            trace
                .iter()
                .map(|entry| {
                    let modes = entry.accesses().iter().map(KernelTraceAccess::mode).collect::<Vec<_>>();
                    (entry.coordinate().to_vec(), entry.operation(), modes)
                })
                .collect::<Vec<_>>(),
            vec![
                (vec![0], DIMENSION_MUL_OPERATION_NAME, vec![]),
                (vec![0], COMPARE_OPERATION_NAME, vec![]),
                (vec![0], CONDITION_OPERATION_NAME, vec![]),
                (vec![0], REFERENCE_SWAP_OPERATION_NAME, vec![ReferenceAccessMode::Write]),
                (vec![1], DIMENSION_MUL_OPERATION_NAME, vec![]),
                (vec![1], COMPARE_OPERATION_NAME, vec![]),
                (vec![1], CONDITION_OPERATION_NAME, vec![]),
                (vec![1], REFERENCE_SWAP_OPERATION_NAME, vec![ReferenceAccessMode::Write]),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_in_order_sequential_pending_copies() {
        /// Synchronous extension that dynamically starts an unwaited `async_copy` at grid coordinate `0` and fails
        /// with a distinct error if grid coordinate `1` is ever entered. It declares unordered I/O, so that
        /// simplification keeps it in a body.
        #[derive(Clone, Debug)]
        struct LeakingCopyExtension;

        impl Operation for LeakingCopyExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "test_leaking_copy"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
            }
        }

        impl ReferenceAccessOperation for LeakingCopyExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                1
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference accesses".to_owned(),
                })
            }
        }

        impl KernelExtension for LeakingCopyExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }

            fn replay_cost(&self) -> Option<usize> {
                Some(2)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<LeakingCopyExtension>>>
            for LeakingCopyExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<LeakingCopyExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<LeakingCopyExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let [ArrayIrValue::Dimension(coordinate)] = inputs else {
                    return Err(ProgramError::MalformedProgram("expected one dimension input".to_owned()));
                };
                if coordinate.extent() == 0 {
                    let source = ArrayIrValue::Reference(ArrayReference::new(Array::scalar(1i32)?));
                    let destination = ArrayIrValue::Reference(ArrayReference::new(Array::scalar(0i32)?));
                    driver.bind(
                        context,
                        KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
                        AttachedRegions::Empty,
                        &[source, destination],
                    )?;
                    Ok(vec![])
                } else {
                    Err(ProgramError::UnsupportedOperation { message: "grid point 1 must not execute".to_owned() })
                }
            }
        }

        let call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential)]).unwrap(),
            vec![],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<LeakingCopyExtension>>::new();
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        builder
            .add_instruction(KernelOperation::Extension(LeakingCopyExtension), vec![], vec![coordinate], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();

        let options = KernelDebugOptions::new();
        let mut trace = Vec::new();
        let direct_error = definition.interpret_with_trace(vec![], &options, &mut trace).unwrap_err();
        assert_eq!(
            direct_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![0] }),
        );
        assert_eq!(
            trace.iter().map(|entry| (entry.coordinate().to_vec(), entry.operation())).collect::<Vec<_>>(),
            vec![(vec![0], "test_leaking_copy"), (vec![0], ASYNC_COPY_OPERATION_NAME)],
        );

        let interleavings = definition.interpret_interleavings(vec![], &options, 1).unwrap();
        assert_eq!(interleavings.len(), 1);
        let scheduled_error = interleavings[0].result().as_ref().unwrap_err();
        assert_eq!(
            scheduled_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![0] }),
        );
        assert_eq!(interleavings[0].trace(), trace.as_slice());
    }

    #[test]
    fn test_kernel_call_operation_interpret() {
        let definition = definition(true, true);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                inputs[0].context().bind(definition.operation().clone(), vec![definition.body().clone()], &inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap();
        let expected_program = indoc! {"
            lambda %0:i32[4], %1:i32[4] .
            let %2:i32[4] = kernel_call [
                grid=[4:parallel],
                identities=[0, 1, 1, 1],
                identity_0_bounds=[0, 4),
                identity_1_bounds=[0, ∞),
                parameter_0=read-only i32[4] [1] InBounds,
                mapping_0={
                    lambda %0:dimension<coordinate ∈ [0, ∞)> .
                    in (%0)
                },
                parameter_1=read-only i32[4] [1] InBounds,
                mapping_1={
                    lambda %0:dimension<coordinate ∈ [0, ∞)> .
                    in (%0)
                },
                parameter_2=write-only i32[4] [1] InBounds,
                mapping_2={
                    lambda %0:dimension<coordinate ∈ [0, ∞)> .
                    in (%0)
                },
            ] %0 %1 [
                body={
                    lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:ref<i32[1]>, %3:dimension<program_0 ∈ [0, 4)> .
                    let %4:i32[1] = reference_read %0
                        %5:i32[1] = reference_read %1
                        %6:i32[1] = add %4 %5
                        () = reference_write %2 %6
                    in ()
                },
            ]
            in (%2)"};
        assert_eq!(program.to_string(), expected_program);
        let inputs = vec![
            ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap()),
        ];
        let expected = vec![ArrayIrValue::Array(Array::vector(vec![6i32, 8, 10, 12]).unwrap())];
        assert_eq!(program.interpret(inputs.clone()), Ok(expected.clone()));
        let (_, replayed) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                program.interpret_in_context(&context, inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap();
        assert_eq!(replayed.to_string(), expected_program);
        assert_eq!(replayed.interpret(inputs), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_interpret_prefetch_placement() {
        // Copies a scalar prefetch into a write-only result. Only the prefetch varies along the manual axis `x`, so the
        // call types its result as varying along `x`, although specialization binds the physical prefetch value.
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping.add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let call = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, mapping)
                    .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0]))
                .unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(["x"]).unwrap();
        let input_type = ArrayType::scalar(DataType::I32).with_sharding(Some(sharding)).unwrap();
        let bytes = Array::scalar(3i32).unwrap().logical_bytes();
        let input = ArrayIrValue::Array(Array::from_logical_bytes(input_type.clone(), &bytes).unwrap());
        let output_types = definition.operation().output_types_for(&[ArrayIrType::Array(input_type.clone())]).unwrap();
        let [ArrayIrType::Array(output_type)] = output_types.as_slice() else { unreachable!() };
        assert_eq!(output_type, &input_type);
        let expected = vec![ArrayIrValue::Array(Array::from_logical_bytes(output_type.clone(), &bytes).unwrap())];

        // Eager replay of the call.
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        assert_eq!(
            context.bind(definition.operation().clone(), vec![definition.body().clone()], std::slice::from_ref(&input)),
            Ok(expected.clone()),
        );

        // Replay of an enclosing program, which checks the result against the type that the call inferred.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let argument = builder.add_input(ArrayIrType::Array(input_type));
        let region = builder.import_region(definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![argument], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(program.interpret(vec![input]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_interpret_prefetch_bounds() {
        let prefetch_definition = |data_type: DataType, bounds: DimensionBounds| {
            let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            mapping.add_input(DimensionType::new("offset", bounds).into());
            let mapping = BlockMapping::new(
                mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            let call = KernelCallOperation::new_with_prefetch(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::new(ArrayType::scalar(data_type), KernelParameterAccess::WriteOnly, mapping)
                        .unwrap(),
                ],
                vec![ArrayType::scalar(data_type)],
            )
            .unwrap();
            KernelDefinition::<NoKernelExtension>::trace_with_prefetch(call, |(references, _, values)| {
                references[0].write(&values[0])
            })
            .unwrap()
        };

        // Signed negative scalar prefetch values fail dimension conversion before qualification or allocation.
        let bounded = DimensionBounds::non_negative(Some(4)).unwrap();
        let signed = prefetch_definition(DataType::I32, bounded);
        let negative_error = signed.interpret(vec![Array::scalar(-1i32).unwrap()], 1).unwrap_err();
        assert_eq!(
            negative_error.downcast_custom::<KernelError>(),
            Some(&KernelError::Program(ProgramError::from(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `offset` = -1 is outside its \
                     declared bounds [0, 4)",
                ),
            }))),
        );

        // Unsigned `u64` scalar prefetch values exceeding either declared mapping bounds or `MAX_DIMENSION_EXTENT` fail
        // deterministically without wrapping.
        let unsigned_bounded = prefetch_definition(DataType::U64, bounded);
        let bounded_overflow_error = unsigned_bounded.interpret(vec![Array::scalar(u64::MAX).unwrap()], 1).unwrap_err();
        assert_eq!(
            bounded_overflow_error.downcast_custom::<KernelError>(),
            Some(&KernelError::Program(ProgramError::from(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `offset` = {} is outside its \
                     declared bounds [0, 4)",
                    u64::MAX,
                ),
            }))),
        );

        let unsigned_unbounded = prefetch_definition(DataType::U64, DimensionBounds::unbounded());
        let overflow_value = u64::try_from(MAX_DIMENSION_EXTENT).unwrap() + 1;
        let width_overflow_error =
            unsigned_unbounded.interpret(vec![Array::scalar(overflow_value).unwrap()], 1).unwrap_err();
        assert_eq!(
            width_overflow_error.downcast_custom::<KernelError>(),
            Some(&KernelError::Program(ProgramError::from(DimensionError::ExtentExceedsBackendWidth {
                value: MAX_DIMENSION_EXTENT + 1,
                maximum: MAX_DIMENSION_EXTENT,
            }))),
        );
    }

    #[test]
    fn test_qualified_kernel_context_release_region_allocations() {
        // Local `scratch` allocations drop their backing storage immediately after their last use before region exit
        // when no handle survives, and are removed from `uninitialized`, `seen_roots`, and `region_allocations` on
        // exit.
        let scratch_context = test_context::<NoKernelExtension>(definition(false, false).references());
        let mut scratch_region = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        scratch_region
            .add_instruction(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap(), vec![], vec![], None)
            .unwrap();
        scratch_region
            .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::I32)), vec![], vec![], None)
            .unwrap();
        let scratch_program = scratch_region
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut scratch_interpreter =
            RegionInterpreter::new(scratch_context.clone(), scratch_program.entry_region_ref(), vec![])
                .unwrap()
                .step()
                .unwrap();
        // Unused `scratch` output is dropped as soon as `RegionInterpreter` finishes its producing step, so its weak
        // tracking entry keeps no backing array alive before the region finishes.
        assert!(!scratch_context.state.region_allocations.borrow()[0].1.is_alive());
        scratch_interpreter = scratch_interpreter.step().unwrap();
        assert_eq!(scratch_interpreter.finish(), Ok(vec![]));
        assert_eq!(scratch_context.release_region_allocations(0, None), Ok(()));
        assert!(scratch_context.state.uninitialized.borrow().is_empty());
        assert!(scratch_context.state.seen_roots.borrow().is_empty());
        assert!(scratch_context.state.region_allocations.borrow().is_empty());

        // A `scratch` reference returned from `replay_region` at `region_scope == 0` is promoted to scope `0` with its
        // bookkeeping intact until `release_region_allocations(0, None)` tears down the outer scope.
        let mut escaped_region = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let escaped_scratch = escaped_region
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let escaped_program = escaped_region
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![escaped_scratch],
                vec![],
                vec![Placeholder],
            )
            .unwrap();
        let escaped_outputs = scratch_context.replay_region(escaped_program.entry_region_ref(), vec![], false).unwrap();
        assert_eq!(escaped_outputs.len(), 1);
        let ArrayIrValue::Reference(escaped_reference) = &escaped_outputs[0] else { unreachable!() };
        let escaped_view = escaped_reference
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();
        assert!(escaped_reference.lock_storage().is_ok());
        assert!(scratch_context.state.uninitialized.borrow().contains_key(&escaped_reference.id()));
        assert!(scratch_context.state.seen_roots.borrow().contains(&escaped_reference.id()));
        assert_eq!(
            scratch_context
                .state
                .region_allocations
                .borrow()
                .iter()
                .map(|(scope, scratch, _)| (*scope, scratch.id()))
                .collect::<Vec<_>>(),
            vec![(0, escaped_reference.id())],
        );

        assert_eq!(scratch_context.release_region_allocations(0, None), Ok(()));
        assert_eq!(escaped_reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
        assert_eq!(escaped_reference.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert_eq!(escaped_view.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert!(scratch_context.state.uninitialized.borrow().is_empty());
        assert!(scratch_context.state.seen_roots.borrow().is_empty());
        assert!(scratch_context.state.region_allocations.borrow().is_empty());

        // Non-`Frozen` lifecycle errors from `WeakReference::freeze` are propagated after finishing the reclamation
        // pass across all remaining exited allocations.
        let poisoned_scratch = scratch_context
            .bind(
                KernelOperation::Scratch(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap()),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        let following_scratch = scratch_context
            .bind(
                KernelOperation::Scratch(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap()),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(poisoned_reference) = &poisoned_scratch else { unreachable!() };
        let ArrayIrValue::Reference(following_reference) = &following_scratch else { unreachable!() };
        poisoned_reference
            .lock_storage()
            .unwrap()
            .wait_until_ready()
            .unwrap()
            .take()
            .unwrap()
            .1
            .poison("test execution poisoned");
        assert_eq!(
            scratch_context.release_region_allocations(0, None),
            Err(ProgramError::custom(ReferenceError::ExecutionPoisoned {
                reason: "test execution poisoned".to_owned(),
            })),
        );
        assert_eq!(following_reference.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert!(scratch_context.state.uninitialized.borrow().is_empty());
        assert!(scratch_context.state.seen_roots.borrow().is_empty());
        assert!(scratch_context.state.region_allocations.borrow().is_empty());
    }

    #[test]
    fn test_qualified_kernel_context_release_region_allocations_scheduled() {
        /// Test extension with positive replay costs whose outer rule runs at `region_scope == 0` under scheduled
        /// replay, optionally fails on every second invocation to abort each interleaving mid-execution, threads a
        /// `ScratchOperation` reference through a dynamically bound `ConditionOperation` branch while exercising local
        /// scratch inside that branch, and reads the returned reference back in the outer rule.
        #[derive(Clone, Debug)]
        enum ScheduledScratchExtension {
            /// Outer operation admitted by static schedule planning.
            Outer {
                /// Scratch roots allocated in the outer rule at `region_scope == 0`.
                outer_scratches: Rc<RefCell<Vec<ArrayReference<Array>>>>,

                /// Scratch roots allocated inside the nested `ConditionOperation` branch in a child scope.
                branch_scratches: Rc<RefCell<Vec<ArrayReference<Array>>>>,

                /// Whether every second outer invocation fails to exercise mid-interleaving teardown.
                fail_second: Rc<Cell<bool>>,

                /// Number of outer invocations observed while `fail_second` is enabled.
                invocations: Rc<Cell<usize>>,
            },

            /// Helper bound inside the `ConditionOperation` branch to exercise scratch allocated in a child scope.
            BranchLocal(Rc<RefCell<Vec<ArrayReference<Array>>>>),
        }

        impl Operation for ScheduledScratchExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Outer { .. } => "test_scheduled_scratch_outer",
                    Self::BranchLocal(_) => "test_scheduled_scratch_branch_local",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::I32, [1]))])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
            }
        }

        impl ReferenceAccessOperation for ScheduledScratchExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test scheduled scratch extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for ScheduledScratchExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }

            fn replay_cost(&self) -> Option<usize> {
                match self {
                    Self::Outer { .. } => Some(10),
                    Self::BranchLocal(_) => Some(4),
                }
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<ScheduledScratchExtension>>>
            for ScheduledScratchExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<ScheduledScratchExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<ScheduledScratchExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = inputs;
                let tile_type = ArrayType::new_static(DataType::I32, [1]);
                match self {
                    Self::Outer { outer_scratches, branch_scratches, fail_second, invocations } => {
                        if fail_second.get() {
                            let invocation = invocations.get();
                            invocations.set(invocation + 1);
                            if invocation % 2 == 1 {
                                return Err(ProgramError::UnsupportedOperation {
                                    message: "injected scheduled failure".to_owned(),
                                });
                            }
                        }
                        // `ConditionOperation` rejects returning a reference allocated inside a branch, so allocate
                        // `outer_scratch` in the outer rule at `region_scope == 0`, thread it through the branch as an
                        // input and output while the branch also allocates its own `branch_scratch` in its child
                        // scope, and verify `outer_scratch` stays readable at scope `0` until the grid point completes.
                        let outer_scratch = driver
                            .bind(
                                context,
                                KernelOperation::Scratch(ScratchOperation::new(tile_type.clone(), 4).unwrap()),
                                AttachedRegions::Empty,
                                &[],
                            )?
                            .remove(0);
                        let ArrayIrValue::Reference(outer_reference) = &outer_scratch else { unreachable!() };
                        outer_scratches.borrow_mut().push(outer_reference.clone());

                        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<Self>>::new();
                        let target = branch.add_input(ArrayIrType::Reference(ReferenceType::new(tile_type)));
                        let staged_value = branch.add_instruction(
                            KernelOperation::Extension(Self::BranchLocal(branch_scratches.clone())),
                            vec![],
                            vec![],
                            None,
                        )?[0];
                        branch.add_instruction(
                            ReferenceWriteOperation::new(),
                            vec![],
                            vec![target, staged_value],
                            None,
                        )?;
                        let branch = branch.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                            vec![target],
                            vec![Placeholder],
                            vec![Placeholder],
                        )?;

                        let returned = driver
                            .bind(
                                context,
                                KernelOperation::Portable(ArrayIrOperation::Condition(ConditionOperation::new())),
                                AttachedRegions::from(vec![branch.clone(), branch]),
                                &[ArrayIrValue::Array(Array::scalar(true).unwrap()), outer_scratch],
                            )?
                            .remove(0);
                        assert_eq!(
                            branch_scratches.borrow().last().unwrap().read(),
                            Err(ProgramError::custom(ReferenceError::Frozen)),
                        );
                        driver.bind(
                            context,
                            KernelOperation::Portable(ArrayIrOperation::from(ReferenceReadOperation::new())),
                            AttachedRegions::Empty,
                            std::slice::from_ref(&returned),
                        )
                    }
                    Self::BranchLocal(branch_scratches) => {
                        let scratch = driver
                            .bind(
                                context,
                                KernelOperation::Scratch(ScratchOperation::new(tile_type, 4).unwrap()),
                                AttachedRegions::Empty,
                                &[],
                            )?
                            .remove(0);
                        let ArrayIrValue::Reference(reference) = &scratch else { unreachable!() };
                        branch_scratches.borrow_mut().push(reference.clone());
                        driver.bind(
                            context,
                            KernelOperation::Portable(ArrayIrOperation::from(ReferenceWriteOperation::new())),
                            AttachedRegions::Empty,
                            &[scratch.clone(), ArrayIrValue::Array(Array::vector(vec![42i32]).unwrap())],
                        )?;
                        driver.bind(
                            context,
                            KernelOperation::Portable(ArrayIrOperation::from(ReferenceReadOperation::new())),
                            AttachedRegions::Empty,
                            std::slice::from_ref(&scratch),
                        )
                    }
                }
            }
        }

        let outer_scratches = Rc::new(RefCell::new(Vec::new()));
        let branch_scratches = Rc::new(RefCell::new(Vec::new()));
        let fail_second = Rc::new(Cell::new(false));
        let invocations = Rc::new(Cell::new(0));
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = mapping.add_input(ArrayIrType::Dimension(DimensionType::new(
            "coordinate",
            DimensionBounds::non_negative(None).unwrap(),
        )));
        let mapping = BlockMapping::new(
            mapping.build(vec![coordinate], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let scheduled_definition =
            KernelDefinition::<ScheduledScratchExtension>::trace(call, |(references, _coordinates)| {
                let value = references[0]
                    .context()
                    .bind(
                        KernelOperation::Extension(ScheduledScratchExtension::Outer {
                            outer_scratches: outer_scratches.clone(),
                            branch_scratches: branch_scratches.clone(),
                            fail_second: fail_second.clone(),
                            invocations: invocations.clone(),
                        }),
                        vec![],
                        &[],
                    )?
                    .remove(0);
                references[0].write(&value)
            })
            .unwrap();

        let interleavings =
            scheduled_definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 10).unwrap();
        assert_eq!(interleavings.len(), 6);
        for execution in &interleavings {
            assert_eq!(execution.result(), &Ok(vec![Array::vector(vec![42i32, 42]).unwrap()]));
        }
        assert_eq!(branch_scratches.borrow().len(), 12);
        assert_eq!(outer_scratches.borrow().len(), 12);
        for scratch in outer_scratches.borrow().iter() {
            assert_eq!(scratch.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
            assert_eq!(scratch.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        }

        // Even when scheduled interleavings fail before grid points finish, scope `0` allocations across every
        // scheduled grid point are frozen and torn down unconditionally.
        outer_scratches.borrow_mut().clear();
        branch_scratches.borrow_mut().clear();
        fail_second.set(true);
        let failed_interleavings =
            scheduled_definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 10).unwrap();
        assert_eq!(failed_interleavings.len(), 6);
        for execution in &failed_interleavings {
            assert_eq!(
                execution.result(),
                &Err(ProgramError::UnsupportedOperation { message: "injected scheduled failure".to_owned() }),
            );
        }
        assert_eq!(invocations.get(), 12);
        assert_eq!(outer_scratches.borrow().len(), 6);
        for scratch in outer_scratches.borrow().iter() {
            assert_eq!(scratch.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
            assert_eq!(scratch.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        }
    }

    #[test]
    fn test_qualified_kernel_context_bind_clears_instruction_unconditionally() {
        let swap_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let dead_swap_definition: KernelDefinition = KernelDefinition::trace(swap_call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(5i32)?))?;
            references[0]
                .context()
                .bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();
        let instruction = InstructionId::new(dead_swap_definition.body().entry_region_ref().id(), 0);
        assert_eq!(dead_swap_definition.references().swap_lowering(instruction), Some(KernelSwapLowering::Store));

        let context = test_context::<NoKernelExtension>(dead_swap_definition.references());
        context.state.instruction.set(Some(instruction));
        let target = ArrayReference::new(Array::scalar(99i32).unwrap());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(target.clone())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(99i32).unwrap())]),
        );
        assert_eq!(context.state.instruction.get(), None);
        assert_eq!(
            context.bind(
                ReferenceSwapOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(target.clone()), ArrayIrValue::Array(Array::scalar(7i32).unwrap())],
            ),
            Ok(vec![ArrayIrValue::Array(Array::scalar(99i32).unwrap())]),
        );
        assert_eq!(target.read(), Ok(Array::scalar(7i32).unwrap()));
    }

    #[test]
    fn test_qualified_kernel_context_bind_lowered_swap_preserves_reported_name() {
        let vector_type = ArrayType::new_static(DataType::I32, [1]);
        let swap_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector_type, KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let dead_reference_swap: KernelDefinition = KernelDefinition::trace(swap_call.clone(), |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32])?))?;
            context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();
        let reference_swap_instruction = InstructionId::new(dead_reference_swap.body().entry_region_ref().id(), 0);
        assert_eq!(
            dead_reference_swap.references().swap_lowering(reference_swap_instruction),
            Some(KernelSwapLowering::Store),
        );

        let dead_masked_swap: KernelDefinition = KernelDefinition::trace(swap_call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32])?))?;
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::vector(vec![0i32])?))?;
            context.bind(MaskedSwapOperation::new(), vec![], &[references[0].clone(), value, mask, other])?;
            Ok(())
        })
        .unwrap();
        let masked_swap_instruction = InstructionId::new(dead_masked_swap.body().entry_region_ref().id(), 0);
        assert_eq!(
            dead_masked_swap.references().swap_lowering(masked_swap_instruction),
            Some(KernelSwapLowering::Store),
        );

        let replacement = ArrayIrValue::Array(Array::vector(vec![7i32]).unwrap());
        let mask = ArrayIrValue::Array(Array::vector(vec![true]).unwrap());
        let other = ArrayIrValue::Array(Array::vector(vec![0i32]).unwrap());
        for (references, instruction, operation, tail_inputs, expected_name) in [
            (
                dead_reference_swap.references(),
                reference_swap_instruction,
                KernelOperation::<NoKernelExtension>::Portable(ArrayIrOperation::from(ReferenceSwapOperation::new())),
                vec![replacement.clone()],
                REFERENCE_SWAP_OPERATION_NAME,
            ),
            (
                dead_masked_swap.references(),
                masked_swap_instruction,
                KernelOperation::<NoKernelExtension>::MaskedSwap(MaskedSwapOperation::new()),
                vec![replacement, mask, other],
                MASKED_SWAP_OPERATION_NAME,
            ),
        ] {
            let read_only = ArrayReference::new(Array::vector(vec![10i32]).unwrap());
            let source = ArrayReference::new(Array::vector(vec![11i32]).unwrap());
            let destination = ArrayReference::new(Array::vector(vec![0i32]).unwrap());
            let trace = Rc::new(RefCell::new(KernelTraceState::default()));
            let context = QualifiedKernelContext::<NoKernelExtension> {
                eager: EagerContext::new(),
                state: Rc::new(QualifiedKernelContextState {
                    validity: BTreeMap::new(),
                    parameter_roots: BTreeMap::from([(read_only.id(), ParameterRootAccess::ReadOnly)]),
                    seen_roots: Rc::new(RefCell::new(BTreeSet::from([read_only.id()]))),
                    uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                    references: Rc::new(references.clone()),
                    instruction: Cell::new(None),
                    region_scope: Cell::new(0),
                    next_region_scope: Cell::new(0),
                    region_allocations: RefCell::new(Vec::new()),
                    coordinate: vec![],
                    scheduled: false,
                    maximum_steps: Some(100),
                    remaining_steps: Rc::new(Cell::new(100)),
                    nan_checks: false,
                    infinity_checks: false,
                    provenance: Rc::new(ProvenanceState::new()),
                    pending_copies: RefCell::new(BTreeMap::new()),
                    trace: Some(trace.clone()),
                }),
            };

            let token = context
                .bind(
                    AsyncCopyOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(source), ArrayIrValue::Reference(destination.clone())],
                )
                .unwrap()
                .remove(0);
            let ArrayIrValue::Reference(token_reference) = &token else { unreachable!() };
            let token_id = token_reference.id();

            let mut destination_inputs = vec![ArrayIrValue::Reference(destination)];
            destination_inputs.extend(tail_inputs.clone());
            context.state.instruction.set(Some(instruction));
            let reservation_error = context.bind(operation.clone(), vec![], &destination_inputs).unwrap_err();
            assert_eq!(
                reservation_error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::PendingCopyAccess { operation: expected_name, token: token_id }),
            );
            assert_eq!(trace.borrow().entries.last().unwrap().operation(), expected_name);
            assert_eq!(trace.borrow().entries.last().unwrap().accesses()[0].mode(), ReferenceAccessMode::Write);

            let mut read_only_inputs = vec![ArrayIrValue::Reference(read_only)];
            read_only_inputs.extend(tail_inputs);
            context.state.instruction.set(Some(instruction));
            assert_eq!(
                context.bind(operation, vec![], &read_only_inputs),
                Err(ProgramError::MalformedProgram(format!(
                    "`{expected_name}` cannot mutate a read-only kernel parameter reference",
                ))),
            );
            assert_eq!(trace.borrow().entries.last().unwrap().operation(), expected_name);
            assert_eq!(trace.borrow().entries.last().unwrap().accesses()[0].mode(), ReferenceAccessMode::Write);

            assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        }
    }

    #[test]
    fn test_qualified_kernel_context_bind_unsupported_and_unbounded_operations() {
        let nested = definition(false, false);
        let context = test_context::<NoKernelExtension>(nested.references());

        assert_eq!(
            context.bind(
                KernelOperation::Call(nested.operation().clone()),
                vec![nested.body().clone()],
                &[ArrayIrValue::Array(Array::scalar(5i32).unwrap())],
            ),
            Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel interpretation does not support `{KERNEL_CALL_OPERATION_NAME}` inside a kernel body",
                ),
            }),
        );

        let mut scan_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        scan_body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_body.add_input(ArrayType::scalar(DataType::I32).into());
        let scan_body = scan_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![carry],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Portable(ArrayIrOperation::Scan(ScanOperation::new(1, 3usize))),
                vec![scan_body],
                &[ArrayIrValue::Array(Array::scalar(7i32).unwrap())],
            ),
            Err(ProgramError::UnsupportedOperation {
                message: format!("kernel interpretation does not support `{SCAN_OPERATION_NAME}` inside a kernel body"),
            }),
        );

        let mut while_condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        while_condition.add_input(ArrayType::scalar(DataType::I32).into());
        let stop = while_condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let while_condition = while_condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![stop],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut while_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let state = while_body.add_input(ArrayType::scalar(DataType::I32).into());
        let while_body = while_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![state],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Portable(ArrayIrOperation::While(WhileOperation::new())),
                vec![while_condition, while_body],
                &[ArrayIrValue::Array(Array::scalar(7i32).unwrap())],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "`{WHILE_OPERATION_NAME}` inside a kernel body requires an iteration bound",
            ))),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_unmasked_window_access() {
        let tile = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let validity = ArrayReference::new(Array::vector(vec![true, false]).unwrap());
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::from([(tile.id(), validity)]),
                parameter_roots: BTreeMap::from([(tile.id(), ParameterRootAccess::Mutable)]),
                seen_roots: Rc::new(RefCell::new(BTreeSet::from([tile.id()]))),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                maximum_steps: Some(100),
                remaining_steps: Rc::new(Cell::new(100)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        };

        // Unmasked reads of the full padded tile fail across portable reads, tile loads, and async copies.
        let read_error = context
            .bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(tile.clone())])
            .unwrap_err();
        assert_eq!(
            read_error.downcast_custom::<KernelMemoryError>(),
            Some(&KernelMemoryError::UnmaskedWindowAccess { operation: REFERENCE_READ_OPERATION_NAME }),
        );

        let tile_load_error = context
            .bind(
                TileLoadOperation::new(vec![1], BoundaryPolicy::Masked).unwrap(),
                vec![],
                &[
                    ArrayIrValue::Reference(tile.clone()),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
                ],
            )
            .unwrap_err();
        assert_eq!(
            tile_load_error.downcast_custom::<KernelMemoryError>(),
            Some(&KernelMemoryError::UnmaskedWindowAccess { operation: TILE_LOAD_OPERATION_NAME }),
        );

        let copy_error = context
            .bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(tile.clone()), ArrayIrValue::Reference(destination)],
            )
            .unwrap_err();
        assert_eq!(
            copy_error.downcast_custom::<KernelMemoryError>(),
            Some(&KernelMemoryError::UnmaskedWindowAccess { operation: ASYNC_COPY_OPERATION_NAME }),
        );

        // Reading only the valid prefix `[0:1]` or performing a pure write on the tile succeeds.
        let valid_read = ReferenceReadOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]);
        assert_eq!(
            context.bind(valid_read, vec![], &[ArrayIrValue::Reference(tile.clone())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10i32]).unwrap())]),
        );
        assert_eq!(
            context.bind(
                ReferenceWriteOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(tile), ArrayIrValue::Array(Array::vector(vec![30i32, 40]).unwrap())],
            ),
            Ok(vec![]),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_uninitialized_storage() {
        /// Test extension implementing local uninitialized allocation, release, and malformed declaration fixtures.
        #[derive(Clone, Debug)]
        enum AllocationExtension {
            /// Allocates a fresh local `i32[2]` reference, or returns a prebuilt reference when supplied.
            Allocate(Option<ArrayReference<Array>>),

            /// Releases a local `i32[2]` reference, optionally omitting `freeze()` in `interpret`.
            Release {
                /// Whether `interpret` freezes the released reference itself.
                freeze: bool,
            },

            /// Synchronous extension declaring an attached computation region.
            WithNestedRegion,

            /// Synchronous extension declaring a consuming reference access.
            SynchronousConsume,

            /// Synchronous extension whose single output aliases its single token reference input.
            SynchronousTokenAlias,

            /// Allocation extension omitting its `Allocate` reference effect.
            AllocationWithoutEffect,

            /// Asynchronous extension declaring a consuming reference access.
            AsynchronousConsume,

            /// Commit extension applying reference transforms to its completion input.
            TransformedCommit(Vec<ArrayReferenceTransform>),

            /// Release extension declaring a reading access instead of consuming its allocation.
            ReleaseReadAccess,
        }

        impl Operation for AllocationExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Allocate(_) => "test_local_allocate",
                    Self::Release { .. } => "test_local_release",
                    Self::WithNestedRegion => "test_with_nested_region",
                    Self::SynchronousConsume => "test_synchronous_consume",
                    Self::SynchronousTokenAlias => "test_synchronous_token_alias",
                    Self::AllocationWithoutEffect => "test_allocation_without_effect",
                    Self::AsynchronousConsume => "test_asynchronous_consume",
                    Self::TransformedCommit(_) => "test_transformed_commit",
                    Self::ReleaseReadAccess => "test_release_read_access",
                }
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                match self {
                    Self::WithNestedRegion => const { &[RegionSlot::computation("body")] },
                    _ => &[],
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = region_interfaces;
                match self {
                    Self::Allocate(_) | Self::AllocationWithoutEffect => {
                        if !input_types.is_empty() {
                            return Err(TypeError::invalid("allocate takes no inputs"));
                        }
                        Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])))])
                    }
                    Self::Release { .. }
                    | Self::SynchronousConsume
                    | Self::TransformedCommit(_)
                    | Self::ReleaseReadAccess => {
                        if input_types.len() != 1 {
                            return Err(TypeError::invalid("extension takes one input"));
                        }
                        Ok(vec![])
                    }
                    Self::WithNestedRegion => Ok(vec![]),
                    Self::SynchronousTokenAlias => Ok(input_types.to_vec()),
                    Self::AsynchronousConsume => {
                        Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))])
                    }
                }
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let effects = match self {
                    Self::Allocate(_) => vec![ReferenceEffect::Allocate { output_index: 0 }],
                    Self::Release { .. } | Self::SynchronousConsume => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }]
                    }
                    Self::WithNestedRegion | Self::SynchronousTokenAlias | Self::AllocationWithoutEffect => {
                        return Cow::Borrowed(Effects::empty());
                    }
                    Self::AsynchronousConsume => vec![
                        ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume },
                        ReferenceEffect::Allocate { output_index: 0 },
                    ],
                    Self::TransformedCommit(_) | Self::ReleaseReadAccess => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                    }
                };
                Cow::Owned(Effects::new(EffectClasses::NONE, effects).unwrap())
            }

            fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
                match self {
                    Self::SynchronousTokenAlias if output_index == 0 => Some(0),
                    _ => None,
                }
            }
        }

        impl ReferenceAccessOperation for AllocationExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                match self {
                    Self::Allocate(_) | Self::WithNestedRegion | Self::AllocationWithoutEffect => 0,
                    Self::Release { .. }
                    | Self::SynchronousConsume
                    | Self::SynchronousTokenAlias
                    | Self::AsynchronousConsume
                    | Self::TransformedCommit(_)
                    | Self::ReleaseReadAccess => 1,
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                match self {
                    Self::Allocate(_)
                    | Self::WithNestedRegion
                    | Self::SynchronousTokenAlias
                    | Self::AllocationWithoutEffect => None,
                    Self::Release { .. }
                    | Self::SynchronousConsume
                    | Self::AsynchronousConsume
                    | Self::ReleaseReadAccess => (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1)),
                    Self::TransformedCommit(transforms) => {
                        (input_index == 0).then(|| ReferenceAccessDescriptor::new(transforms, 1..1))
                    }
                }
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test allocation extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for AllocationExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                let protocol = KernelExtensionCompletionProtocol::new("test.allocation");
                Ok(match self {
                    Self::Allocate(_) | Self::AllocationWithoutEffect => {
                        KernelExtensionMemorySemantics::Allocation { output_index: 0 }
                    }
                    Self::Release { .. } | Self::ReleaseReadAccess => {
                        KernelExtensionMemorySemantics::Release { input_index: 0 }
                    }
                    Self::WithNestedRegion | Self::SynchronousConsume | Self::SynchronousTokenAlias => {
                        KernelExtensionMemorySemantics::Synchronous
                    }
                    Self::AsynchronousConsume => {
                        KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                    }
                    Self::TransformedCommit(_) => {
                        KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                    }
                })
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<AllocationExtension>>>
            for AllocationExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<AllocationExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<AllocationExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = (context, driver);
                match self {
                    Self::Allocate(prebuilt) => match prebuilt {
                        None => {
                            let array = Array::uninitialized(ArrayType::new_static(DataType::I32, [2]))?;
                            Ok(vec![ArrayIrValue::Reference(ArrayReference::new(array))])
                        }
                        Some(reference) => Ok(vec![ArrayIrValue::Reference(reference.clone())]),
                    },
                    Self::Release { freeze } => {
                        let [ArrayIrValue::Reference(reference)] = inputs else { unreachable!() };
                        if *freeze {
                            reference.freeze()?;
                        }
                        Ok(vec![])
                    }
                    Self::WithNestedRegion
                    | Self::SynchronousConsume
                    | Self::SynchronousTokenAlias
                    | Self::AllocationWithoutEffect
                    | Self::AsynchronousConsume
                    | Self::TransformedCommit(_)
                    | Self::ReleaseReadAccess => unreachable!("malformed declarations are rejected before execution"),
                }
            }
        }

        let parameter = ArrayReference::new(Array::uninitialized(ArrayType::new_static(DataType::I32, [2])).unwrap());
        let masked_parameter = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let masked_validity = ArrayReference::new(Array::vector(vec![true, false]).unwrap());
        let context = QualifiedKernelContext::<AllocationExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::from([(masked_parameter.id(), masked_validity)]),
                parameter_roots: BTreeMap::from([
                    (parameter.id(), ParameterRootAccess::Mutable),
                    (masked_parameter.id(), ParameterRootAccess::Mutable),
                ]),
                seen_roots: Rc::new(RefCell::new(BTreeSet::from([parameter.id(), masked_parameter.id()]))),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                maximum_steps: Some(100),
                remaining_steps: Rc::new(Cell::new(100)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        };
        context.register_uninitialized(parameter.id(), &ArrayType::new_static(DataType::I32, [2])).unwrap();

        // Reading an uninitialized write-only parameter root fails dynamically.
        let parameter_read_error = context
            .bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(parameter.clone())])
            .unwrap_err();
        assert_eq!(
            parameter_read_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UninitializedRead { operation: REFERENCE_READ_OPERATION_NAME }),
        );

        // `Release` rejects both ordinary and masked kernel parameter references with the parameter release diagnostic
        // rather than `UnmaskedWindowAccess`.
        let masked_read_error = context
            .bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(masked_parameter.clone())])
            .unwrap_err();
        assert_eq!(
            masked_read_error.downcast_custom::<KernelMemoryError>(),
            Some(&KernelMemoryError::UnmaskedWindowAccess { operation: REFERENCE_READ_OPERATION_NAME }),
        );
        for parameter_reference in [&parameter, &masked_parameter] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(AllocationExtension::Release { freeze: true }),
                    vec![],
                    &[ArrayIrValue::Reference(parameter_reference.clone())],
                ),
                Err(ProgramError::MalformedProgram(
                    "`test_local_release` cannot release a kernel parameter reference".to_owned(),
                )),
            );
        }

        // `ScratchOperation` starts uninitialized, supports masked partial reads only on initialized elements, and
        // becomes fully readable once the remaining element is initialized via `TileStoreOperation`.
        let scratch = context
            .bind(
                KernelOperation::Scratch(ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap()),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        let scratch_read_error =
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&scratch)).unwrap_err();
        assert_eq!(
            scratch_read_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UninitializedRead { operation: REFERENCE_READ_OPERATION_NAME }),
        );

        // Initialize element `0` via `TileStoreOperation` and verify `TileLoadOperation` accepts `[0:1]` while
        // rejecting `[1:2]` and full `ReferenceReadOperation`.
        assert_eq!(
            context.bind(
                TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    scratch.clone(),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![42i32]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    scratch.clone(),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![42i32]).unwrap())]),
        );
        let uninitialized_tile_error = context
            .bind(
                TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    scratch.clone(),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
                ],
            )
            .unwrap_err();
        assert_eq!(
            uninitialized_tile_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UninitializedRead { operation: TILE_LOAD_OPERATION_NAME }),
        );

        // Masked load selecting only the initialized element `[true, false]` succeeds, while `[true, true]` fails.
        assert_eq!(
            context.bind(
                MaskedLoadOperation::new(),
                vec![],
                &[
                    scratch.clone(),
                    ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![42i32, -2]).unwrap())]),
        );
        let masked_uninitialized_error = context
            .bind(
                MaskedLoadOperation::new(),
                vec![],
                &[
                    scratch.clone(),
                    ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                ],
            )
            .unwrap_err();
        assert_eq!(
            masked_uninitialized_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UninitializedRead { operation: MASKED_LOAD_OPERATION_NAME }),
        );

        // `WindowMaskOperation` + `MaskedStoreOperation` initializes the entire allocation.
        let mask = context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&scratch)).unwrap().remove(0);
        assert_eq!(
            context.bind(
                MaskedStoreOperation::new(),
                vec![],
                &[scratch.clone(), ArrayIrValue::Array(Array::vector(vec![7i32, 9]).unwrap()), mask],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&scratch)),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![7i32, 9]).unwrap())]),
        );

        // Extension `Allocation` also starts uninitialized and can be released without being written, while releasing
        // a sliced view of it is rejected.
        let allocated = context
            .bind(KernelOperation::Extension(AllocationExtension::Allocate(None)), vec![], &[])
            .unwrap()
            .remove(0);
        let allocated_read_error =
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&allocated)).unwrap_err();
        assert_eq!(
            allocated_read_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UninitializedRead { operation: REFERENCE_READ_OPERATION_NAME }),
        );
        let ArrayIrValue::Reference(allocated_reference) = &allocated else { unreachable!() };
        let viewed = allocated_reference
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Release { freeze: true }),
                vec![],
                &[ArrayIrValue::Reference(viewed.clone())],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_local_release` released reference must be a storage root reference".to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Release { freeze: true }),
                vec![],
                std::slice::from_ref(&allocated),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&allocated)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&allocated)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], &[ArrayIrValue::Reference(viewed)]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );

        let frozen_scratch = context
            .bind(
                KernelOperation::Scratch(ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap()),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        assert_eq!(
            context.bind(
                ReferenceWriteOperation::new(),
                vec![],
                &[frozen_scratch.clone(), ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap())],
            ),
            Ok(vec![]),
        );
        let ArrayIrValue::Reference(frozen_scratch_reference) = &frozen_scratch else { unreachable!() };
        assert!(context.state.seen_roots.borrow().contains(&frozen_scratch_reference.id()));
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], std::slice::from_ref(&frozen_scratch)),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap())]),
        );
        assert!(!context.state.seen_roots.borrow().contains(&frozen_scratch_reference.id()));
        assert!(!context.state.uninitialized.borrow().contains_key(&frozen_scratch_reference.id()));
        assert!(
            context
                .state
                .region_allocations
                .borrow()
                .iter()
                .all(|(_, tracked, _)| tracked.id() != frozen_scratch_reference.id()),
        );
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&frozen_scratch)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        let frozen_scratch_view = frozen_scratch_reference
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], &[ArrayIrValue::Reference(frozen_scratch_view.clone())]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        for (target, start) in [(frozen_scratch.clone(), 2), (ArrayIrValue::Reference(frozen_scratch_view), 1)] {
            assert_eq!(
                context.bind(
                    TileStoreOperation::new(vec![1], BoundaryPolicy::Masked).unwrap(),
                    vec![],
                    &[
                        target,
                        ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()),
                        ArrayIrValue::Array(Array::vector(vec![99i32]).unwrap()),
                    ],
                ),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }

        // `WindowMaskOperation` also rejects a frozen masked parameter tile root and its views instead of reading only
        // the separate `validity` entry.
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], &[ArrayIrValue::Reference(masked_parameter.clone())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap())]),
        );
        let masked_parameter_view = masked_parameter
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();
        masked_parameter.freeze().unwrap();
        for target in [masked_parameter, masked_parameter_view] {
            assert_eq!(
                context.bind(WindowMaskOperation::new(), vec![], &[ArrayIrValue::Reference(target)]),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }

        // `Release` freezes the allocation even when `Release::interpret` omits calling `freeze()` itself, and a
        // subsequent `Release` of that already released allocation fails with `ReferenceError::Frozen`.
        let allocated_unfrozen = context
            .bind(KernelOperation::Extension(AllocationExtension::Allocate(None)), vec![], &[])
            .unwrap()
            .remove(0);
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Release { freeze: false }),
                vec![],
                std::slice::from_ref(&allocated_unfrozen),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Release { freeze: false }),
                vec![],
                std::slice::from_ref(&allocated_unfrozen),
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&allocated_unfrozen)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );

        // `Allocation` rejects non-root reference views without registering their backing root.
        let backing = ArrayReference::new(Array::uninitialized(ArrayType::new_static(DataType::I32, [3])).unwrap());
        let viewed_allocation = backing
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] })
            .unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Allocate(Some(viewed_allocation))),
                vec![],
                &[],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_local_allocate` allocation output 0 must be a storage root physical array reference".to_owned(),
            )),
        );
        assert!(!context.state.uninitialized.borrow().contains_key(&backing.id()));

        // `Allocation` rejects already frozen, previously released, and previously seen live references.
        let pre_frozen = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        pre_frozen.freeze().unwrap();
        let ArrayIrValue::Reference(allocated_unfrozen_reference) = &allocated_unfrozen else { unreachable!() };
        for non_live in [pre_frozen, allocated_reference.clone(), allocated_unfrozen_reference.clone()] {
            assert_eq!(
                context.bind(KernelOperation::Extension(AllocationExtension::Allocate(Some(non_live))), vec![], &[]),
                Err(ProgramError::MalformedProgram(
                    "`test_local_allocate` allocation output 0 must be a live storage root reference".to_owned(),
                )),
            );
        }
        let portable_local = context
            .bind(ReferenceNewOperation::new(), vec![], &[ArrayIrValue::Array(Array::vector(vec![3i32, 4]).unwrap())])
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(portable_local_reference) = &portable_local else { unreachable!() };
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::Allocate(Some(portable_local_reference.clone()))),
                vec![],
                &[],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_local_allocate` allocation output 0 must be a fresh storage root reference".to_owned(),
            )),
        );

        // Extension `Allocation` outputs that exit a region without an explicit `Release` also reclaim their
        // `uninitialized` flags on region exit while remaining in `seen_roots` so their `ReferenceId` cannot be reused.
        let region_allocation_context = test_context::<AllocationExtension>(definition(false, false).references());
        let region_backing =
            ArrayReference::new(Array::uninitialized(ArrayType::new_static(DataType::I32, [2])).unwrap());
        let region_backing_id = region_backing.id();
        let mut allocation_region = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<AllocationExtension>>::new();
        allocation_region
            .add_instruction(
                KernelOperation::Extension(AllocationExtension::Allocate(Some(region_backing.clone()))),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let allocation_program = allocation_region
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        assert_eq!(
            region_allocation_context.replay_region(allocation_program.entry_region_ref(), vec![], false),
            Ok(vec![]),
        );
        assert!(!region_allocation_context.state.uninitialized.borrow().contains_key(&region_backing_id));
        assert!(region_allocation_context.state.seen_roots.borrow().contains(&region_backing_id));
        assert!(region_allocation_context.state.region_allocations.borrow().is_empty());
        assert_eq!(region_backing.read(), Err(ProgramError::custom(ReferenceError::Frozen)));

        // Releasing a pending copy token fails reservation validation with `PendingCopyAccess`, whereas releasing a
        // non-pending `Token` or `Zero` allocation fails with `MalformedProgram`.
        let copy_destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let pending_token = context
            .bind(AsyncCopyOperation::new(), vec![], &[scratch.clone(), ArrayIrValue::Reference(copy_destination)])
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(pending_token_reference) = &pending_token else { unreachable!() };
        let pending_release_error = context
            .bind(
                KernelOperation::Extension(AllocationExtension::Release { freeze: true }),
                vec![],
                std::slice::from_ref(&pending_token),
            )
            .unwrap_err();
        assert_eq!(
            pending_release_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: "test_local_release",
                token: pending_token_reference.id(),
            }),
        );
        assert_eq!(context.bind(WaitOperation, vec![], &[pending_token]), Ok(vec![]));

        for data_type in [DataType::Token, DataType::Zero] {
            let non_physical = ArrayReference::new(Array::new(ArrayType::scalar(data_type), vec![]).unwrap());
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(AllocationExtension::Release { freeze: true }),
                    vec![],
                    &[ArrayIrValue::Reference(non_physical)],
                ),
                Err(ProgramError::MalformedProgram(
                    "extension `test_local_release` release requires a physical non-token allocation".to_owned(),
                )),
            );
        }

        // Malformed extension region, effect, alias, and completion transform declarations are rejected dynamically.
        let nested_program = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<AllocationExtension>>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::WithNestedRegion), vec![nested_program], &[]),
            Err(ProgramError::MalformedProgram(
                "extension `test_with_nested_region` cannot carry nested regions inside a kernel body".to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::SynchronousConsume),
                vec![],
                std::slice::from_ref(&scratch),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_synchronous_consume` cannot allocate or consume references with synchronous memory \
                 semantics"
                    .to_owned(),
            )),
        );
        let idle_token = ArrayIrValue::Reference(ArrayReference::new(
            Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap(),
        ));
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::SynchronousTokenAlias),
                vec![],
                std::slice::from_ref(&idle_token),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_synchronous_token_alias` cannot alias token references with synchronous memory \
                 semantics"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::AllocationWithoutEffect), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "extension `test_allocation_without_effect` allocation must declare only its allocated output with no \
                 accesses or aliases"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::AsynchronousConsume),
                vec![],
                std::slice::from_ref(&scratch),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_asynchronous_consume` asynchronous operation must allocate only its completion output \
                 without consuming or aliasing references"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::TransformedCommit(vec![
                    ArrayReferenceTransform::Slice { axes: vec![] },
                ])),
                vec![],
                std::slice::from_ref(&idle_token),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_transformed_commit` commit completion access cannot apply reference transforms"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AllocationExtension::ReleaseReadAccess),
                vec![],
                std::slice::from_ref(&scratch),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_release_read_access` wait or release must consume only its declared reference with no \
                 aliases"
                    .to_owned(),
            )),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_async_completion() {
        // Construct the private context directly to verify the runtime defense independently of static rejection.
        let context = test_context::<NoKernelExtension>(definition(false, false).references());
        let source = ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap());
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());

        // `AsyncCopy` rejects both root and viewed frozen destinations before allocating or registering a token.
        let frozen_destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let frozen_destination_view = frozen_destination
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] })
            .unwrap();
        frozen_destination.freeze().unwrap();
        for target in [&frozen_destination, &frozen_destination_view] {
            assert_eq!(
                context.bind(
                    AsyncCopyOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(source.clone()), ArrayIrValue::Reference(target.clone())],
                ),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }
        assert!(context.state.pending_copies.borrow().is_empty());

        let token = context
            .bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(source.clone()), ArrayIrValue::Reference(destination.clone())],
            )
            .unwrap()
            .remove(0);
        assert_eq!(destination.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));

        // `WaitOperation` rejects a viewed completion token while leaving the pending copy intact.
        let ArrayIrValue::Reference(reference) = &token else { unreachable!() };
        let viewed_token = reference.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        assert_eq!(
            context.bind(WaitOperation, vec![], &[ArrayIrValue::Reference(viewed_token)]),
            Err(ProgramError::MalformedProgram(format!(
                "`{WAIT_OPERATION_NAME}` completion token must be a storage root reference",
            ))),
        );
        assert_eq!(context.state.pending_copies.borrow().len(), 1);

        assert_eq!(context.bind(WaitOperation, vec![], std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![11i32, 13]).unwrap()));
        assert!(!context.state.seen_roots.borrow().contains(&reference.id()));
        let error = context.bind(WaitOperation, vec![], std::slice::from_ref(&token)).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UnknownCopyToken { token: reference.id() }),
        );
        assert_eq!(error.to_string(), "async copy completion token is unknown or already consumed");

        // If `destination.write` fails during `WaitOperation`, the popped `PendingCopy` is restored.
        let failing_destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let failing_token = context
            .bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(source.clone()), ArrayIrValue::Reference(failing_destination.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(failing_reference) = &failing_token else { unreachable!() };
        failing_destination.freeze().unwrap();
        assert_eq!(
            context.bind(WaitOperation, vec![], std::slice::from_ref(&failing_token)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&failing_reference.id()));

        // If `token` is already frozen, `WaitOperation` fails with `ReferenceError::Frozen` before popping
        // `PendingCopy`, writing `scratch_destination`, or marking its elements initialized.
        let scratch_destination = context
            .bind(ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap(), vec![], &[])
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(scratch_reference) = &scratch_destination else { unreachable!() };
        let frozen_token = context
            .bind(AsyncCopyOperation::new(), vec![], &[ArrayIrValue::Reference(source), scratch_destination.clone()])
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(frozen_token_reference) = &frozen_token else { unreachable!() };
        frozen_token_reference.freeze().unwrap();
        assert_eq!(
            context.bind(WaitOperation, vec![], std::slice::from_ref(&frozen_token)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&frozen_token_reference.id()));
        assert_eq!(scratch_reference.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));
        assert_eq!(
            context
                .state
                .uninitialized
                .borrow()
                .get(&scratch_reference.id())
                .map(|(_, initialized)| initialized.clone()),
            Some(vec![false, false]),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_async_completion_transforms() {
        let context = test_context::<NoKernelExtension>(definition(false, false).references());
        let source = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 11, 13]).unwrap());
        let destination = ArrayReference::new(Array::matrix(3, 2, vec![0i32; 6]).unwrap());
        let operation = AsyncCopyOperation::new()
            .with_source_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }])
            .with_destination_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]);
        let token = context
            .bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(source),
                    ArrayIrValue::Reference(destination.clone()),
                    ArrayIrValue::Array(Array::scalar(1i64).unwrap()),
                    ArrayIrValue::Array(Array::scalar(2i64).unwrap()),
                ],
            )
            .unwrap()
            .remove(0);
        assert_eq!(destination.read(), Ok(Array::matrix(3, 2, vec![0i32; 6]).unwrap()));
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::matrix(3, 2, vec![0i32, 0, 0, 0, 11, 13]).unwrap()));
    }

    #[test]
    fn test_qualified_kernel_context_bind_async_reservations() {
        let context = test_context::<NoKernelExtension>(definition(false, false).references());
        let root = ArrayReference::new(Array::vector(vec![10i32, 20, 30, 40, 50, 60]).unwrap());

        // Overlapping source and destination slices of the same root fail before any pending copy is registered.
        let overlapping = AsyncCopyOperation::new()
            .with_source_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 3, 1)] }])
            .with_destination_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(2, 3, 1)],
            }]);
        let overlap_error = context
            .bind(overlapping, vec![], &[ArrayIrValue::Reference(root.clone()), ArrayIrValue::Reference(root.clone())])
            .unwrap_err();
        assert_eq!(
            overlap_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::OverlappingCopy { operation: ASYNC_COPY_OPERATION_NAME }),
        );
        assert!(context.state.pending_copies.borrow().is_empty());

        // Start a disjoint copy from `[0:2]` into `[2:4]`, leaving `[4:6]` unreserved.
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }])
            .with_destination_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(2, 2, 1)],
            }]);
        let token = context
            .bind(copy, vec![], &[ArrayIrValue::Reference(root.clone()), ArrayIrValue::Reference(root.clone())])
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(token_reference) = &token else { unreachable!() };
        let token_id = token_reference.id();

        // Reading the reserved source `[0:2]` and writing the disjoint slice `[4:6]` are permitted.
        let read_source = ReferenceReadOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }]);
        assert_eq!(
            context.bind(read_source, vec![], &[ArrayIrValue::Reference(root.clone())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10i32, 20]).unwrap())]),
        );
        let write_disjoint = ReferenceWriteOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(4, 2, 1)] }]);
        assert_eq!(
            context.bind(
                write_disjoint,
                vec![],
                &[ArrayIrValue::Reference(root.clone()), ArrayIrValue::Array(Array::vector(vec![70i32, 80]).unwrap())],
            ),
            Ok(vec![]),
        );

        // Masked writes whose active bits avoid `[0:4]` are also permitted, including an all-`false` mask directly
        // over `[0:4]`.
        assert_eq!(
            context.bind(
                MaskedStoreOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(root.clone()),
                    ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4, 90, 100]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false, false, false, false, true, true]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        let inactive_reserved_store = MaskedStoreOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] }]);
        assert_eq!(
            context.bind(
                inactive_reserved_store,
                vec![],
                &[
                    ArrayIrValue::Reference(root.clone()),
                    ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false; 4]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );

        // Mutating the pending source, reading or writing the pending destination, freezing the root, or accessing the
        // pending token outside `wait` all fail with `PendingCopyAccess`.
        let write_source = ReferenceWriteOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 1, 1)] }]);
        let source_error = context
            .bind(
                write_source,
                vec![],
                &[ArrayIrValue::Reference(root.clone()), ArrayIrValue::Array(Array::vector(vec![99i32]).unwrap())],
            )
            .unwrap_err();
        assert_eq!(
            source_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_WRITE_OPERATION_NAME,
                token: token_id,
            }),
        );

        let read_destination = ReferenceReadOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] }]);
        let destination_error =
            context.bind(read_destination, vec![], &[ArrayIrValue::Reference(root.clone())]).unwrap_err();
        assert_eq!(
            destination_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token_id,
            }),
        );

        let freeze_root_error = context
            .bind(ReferenceFreezeOperation::new(), vec![], &[ArrayIrValue::Reference(root.clone())])
            .unwrap_err();
        assert_eq!(
            freeze_root_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
                token: token_id,
            }),
        );

        let freeze_token_error =
            context.bind(ReferenceFreezeOperation::new(), vec![], std::slice::from_ref(&token)).unwrap_err();
        assert_eq!(
            freeze_token_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
                token: token_id,
            }),
        );

        // Passing the pending token at a non-access reference input slot (e.g., `window_mask` or a `condition` region
        // argument) also fails with `PendingCopyAccess`.
        let window_mask_token_error =
            context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&token)).unwrap_err();
        assert_eq!(
            window_mask_token_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: WINDOW_MASK_OPERATION_NAME,
                token: token_id,
            }),
        );

        let token_branch = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        };
        let condition_token_error = context
            .bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![token_branch.clone(), token_branch],
                &[ArrayIrValue::Array(Array::scalar(true).unwrap()), token.clone()],
            )
            .unwrap_err();
        assert_eq!(
            condition_token_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: CONDITION_OPERATION_NAME,
                token: token_id,
            }),
        );

        // Completing the copy retires its reservations and publishes the captured source elements.
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(root.read(), Ok(Array::vector(vec![10i32, 20, 10, 20, 90, 100]).unwrap()));

        // On a rank-2 root, composed `Slice` and static `Index` transforms map active mask elements back to root
        // coordinates before checking reservation overlap.
        let matrix = ArrayReference::new(Array::matrix(3, 3, vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap());
        let matrix_copy = AsyncCopyOperation::new()
            .with_source_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 2, 1)],
            }])
            .with_destination_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(1, 1, 1), ArraySliceAxis::new(1, 2, 1)],
            }]);
        let matrix_token = context
            .bind(
                matrix_copy,
                vec![],
                &[ArrayIrValue::Reference(matrix.clone()), ArrayIrValue::Reference(matrix.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(matrix_token_reference) = &matrix_token else { unreachable!() };
        let matrix_token_id = matrix_token_reference.id();

        let composed_store = MaskedStoreOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1), ArraySliceAxis::new(0, 3, 1)] },
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
        ]);
        assert_eq!(
            context.bind(
                composed_store.clone(),
                vec![],
                &[
                    ArrayIrValue::Reference(matrix.clone()),
                    ArrayIrValue::Array(Array::vector(vec![40i32, 50, 60]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![true, false, false]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        let composed_overlap_error = context
            .bind(
                composed_store,
                vec![],
                &[
                    ArrayIrValue::Reference(matrix.clone()),
                    ArrayIrValue::Array(Array::vector(vec![40i32, 50, 60]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false, true, false]).unwrap()),
                ],
            )
            .unwrap_err();
        assert_eq!(
            composed_overlap_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: MASKED_STORE_OPERATION_NAME,
                token: matrix_token_id,
            }),
        );
        assert_eq!(context.bind(WaitOperation, vec![], &[matrix_token]), Ok(vec![]));
        assert_eq!(matrix.read(), Ok(Array::matrix(3, 3, vec![1i32, 2, 3, 40, 1, 2, 7, 8, 9]).unwrap()));
    }

    #[test]
    fn test_qualified_kernel_context_bind_region_scoped_pending_copies() {
        /// Synchronous test extension that starts a portable `AsyncCopyOperation` through `driver.bind` and records
        /// its completion token reference so callers can verify monotonic sibling scope isolation after region failure.
        #[derive(Clone, Debug)]
        struct LeakedCopyExtension {
            /// Source reference passed to `AsyncCopyOperation`.
            source: ArrayReference<Array>,

            /// Destination reference reserved by `AsyncCopyOperation`.
            destination: ArrayReference<Array>,

            /// Slot receiving the completion token reference produced by `AsyncCopyOperation`.
            token: Rc<RefCell<Option<ArrayIrValue<Array>>>>,
        }

        impl Operation for LeakedCopyExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "test_leaked_copy"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
            }
        }

        impl ReferenceAccessOperation for LeakedCopyExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test leaked copy extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for LeakedCopyExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>>
            for LeakedCopyExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = inputs;
                let token = driver
                    .bind(
                        context,
                        KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
                        AttachedRegions::Empty,
                        &[
                            ArrayIrValue::Reference(self.source.clone()),
                            ArrayIrValue::Reference(self.destination.clone()),
                        ],
                    )?
                    .remove(0);
                *self.token.borrow_mut() = Some(token);
                Ok(vec![])
            }
        }

        let context = test_context::<NoKernelExtension>(definition(false, false).references());
        let source = ArrayReference::new(Array::scalar(11i32).unwrap());
        let destination = ArrayReference::new(Array::scalar(0i32).unwrap());

        // Start a copy in scope `0` and verify that a nested region in scope `1` cannot complete it.
        let outer_token = context
            .bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(source.clone()), ArrayIrValue::Reference(destination.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(outer_token_reference) = &outer_token else { unreachable!() };
        let outer_token_id = outer_token_reference.id();

        let mut wait_region = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let token_input =
            wait_region.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        wait_region.add_instruction(WaitOperation, vec![], vec![token_input], None).unwrap();
        let wait_program = wait_region
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let cross_region_error = context
            .replay_region(wait_program.entry_region_ref(), vec![outer_token.clone()], false)
            .unwrap_err();
        assert_eq!(
            cross_region_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::IncompatibleCompletion {
                operation: WAIT_OPERATION_NAME,
                token: outer_token_id,
            }),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);
        assert_eq!(context.state.pending_copies.borrow().len(), 1);

        // Complete the outer copy in scope `0` where it was started.
        assert_eq!(context.bind(WaitOperation, vec![], &[outer_token]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::scalar(11i32).unwrap()));

        // A nested region that starts its own copy and exits without waiting fails immediately on region exit with
        // `PendingCopies` while restoring `region_scope`.
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let mut leak_region = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let nested_source = leak_region.add_input(reference_type.clone());
        let nested_destination = leak_region.add_input(reference_type.clone());
        leak_region
            .add_instruction(AsyncCopyOperation::new(), vec![], vec![nested_source, nested_destination], None)
            .unwrap();
        let leak_program = leak_region
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();

        let leak_error = context
            .replay_region(
                leak_program.entry_region_ref(),
                vec![ArrayIrValue::Reference(source), ArrayIrValue::Reference(destination)],
                false,
            )
            .unwrap_err();
        assert_eq!(
            leak_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![] }),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 2);

        // After a failed `replay_region` leaks a pending copy in scope `1`, monotonic sibling scopes isolate that
        // leaked token so scope `2` cannot `Wait` it, conflicting accesses still fail with `PendingCopyAccess`, and a
        // sibling `replay_region` performing no copies of its own succeeds cleanly.
        let sibling_context = test_context::<LeakedCopyExtension>(definition(false, false).references());
        let sibling_source = ArrayReference::new(Array::scalar(23i32).unwrap());
        let sibling_destination = ArrayReference::new(Array::scalar(0i32).unwrap());
        let captured_token = Rc::new(RefCell::new(None));
        let mut first_sibling = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>::new();
        first_sibling
            .add_instruction(
                KernelOperation::Extension(LeakedCopyExtension {
                    source: sibling_source,
                    destination: sibling_destination.clone(),
                    token: captured_token.clone(),
                }),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let first_sibling_program = first_sibling
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let first_sibling_error =
            sibling_context.replay_region(first_sibling_program.entry_region_ref(), vec![], false).unwrap_err();
        assert_eq!(
            first_sibling_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![] }),
        );
        assert_eq!(sibling_context.state.region_scope.get(), 0);
        assert_eq!(sibling_context.state.next_region_scope.get(), 1);

        let leaked_token = captured_token.borrow_mut().take().unwrap();
        let ArrayIrValue::Reference(leaked_token_reference) = &leaked_token else { unreachable!() };
        let leaked_token_id = leaked_token_reference.id();

        let mut sibling_wait = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>::new();
        let sibling_token_input =
            sibling_wait.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        sibling_wait.add_instruction(WaitOperation, vec![], vec![sibling_token_input], None).unwrap();
        let sibling_wait_program = sibling_wait
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        let sibling_wait_error = sibling_context
            .replay_region(sibling_wait_program.entry_region_ref(), vec![leaked_token], false)
            .unwrap_err();
        assert_eq!(
            sibling_wait_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::IncompatibleCompletion {
                operation: WAIT_OPERATION_NAME,
                token: leaked_token_id,
            }),
        );
        assert_eq!(sibling_context.state.region_scope.get(), 0);
        assert_eq!(sibling_context.state.next_region_scope.get(), 2);

        let mut sibling_read = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>::new();
        let reserved_input = sibling_read.add_input(reference_type);
        let read_value = sibling_read
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![reserved_input], None)
            .unwrap()[0];
        let sibling_read_program = sibling_read
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![read_value],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let sibling_read_error = sibling_context
            .replay_region(
                sibling_read_program.entry_region_ref(),
                vec![ArrayIrValue::Reference(sibling_destination)],
                false,
            )
            .unwrap_err();
        assert_eq!(
            sibling_read_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: leaked_token_id,
            }),
        );
        assert_eq!(sibling_context.state.region_scope.get(), 0);
        assert_eq!(sibling_context.state.next_region_scope.get(), 3);

        let mut clean_sibling = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<LeakedCopyExtension>>::new();
        let zero = clean_sibling
            .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::I32)), vec![], vec![], None)
            .unwrap()[0];
        let clean_sibling_program = clean_sibling
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![zero], vec![], vec![Placeholder])
            .unwrap();
        assert_eq!(
            sibling_context.replay_region(clean_sibling_program.entry_region_ref(), vec![], false),
            Ok(vec![ArrayIrValue::Array(Array::scalar(0i32).unwrap())]),
        );
        assert_eq!(sibling_context.state.region_scope.get(), 0);
        assert_eq!(sibling_context.state.next_region_scope.get(), 4);
        assert_eq!(sibling_context.state.pending_copies.borrow().len(), 1);
    }

    #[test]
    fn test_qualified_kernel_context_bind_completion_protocols() {
        // Construct the private context directly to verify the runtime defense independently of qualification, which
        // rejects the same pairings before replay. A commit or wait of another protocol leaves its token pending.
        let context = test_context::<TestExtension>(definition(false, false).references());
        let bind = |operation: KernelOperation<TestExtension>, inputs: &[ArrayIrValue<Array>]| {
            context.bind(operation, vec![], inputs)
        };
        let error = |operation: KernelOperation<TestExtension>, token: &ArrayIrValue<Array>| {
            let error = bind(operation, std::slice::from_ref(token)).unwrap_err();
            error.downcast_custom::<KernelInterpretationError>().cloned()
        };
        let incompatible = |operation: &'static str, token: &ArrayIrValue<Array>| {
            let ArrayIrValue::Reference(token) = token else { unreachable!() };
            Some(KernelInterpretationError::IncompatibleCompletion { operation, token: token.id() })
        };
        let source = ArrayIrValue::Reference(ArrayReference::new(Array::vector(vec![3i32, 5]).unwrap()));
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let wait = || KernelOperation::<TestExtension>::Wait(WaitOperation);
        let commit = |strict| KernelOperation::Extension(TestExtension::Commit { strict });
        let extension_wait = |strict| KernelOperation::Extension(TestExtension::Wait { strict });

        // An extension commit or wait cannot complete a portable copy, which the portable wait still completes.
        let token = bind(
            KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
            &[source.clone(), ArrayIrValue::Reference(destination.clone())],
        )
        .unwrap()
        .remove(0);
        assert_eq!(error(commit(false), &token), incompatible("test_commit", &token));
        assert_eq!(error(extension_wait(false), &token), incompatible("test_wait", &token));
        assert_eq!(destination.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));
        assert_eq!(bind(wait(), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![3i32, 5]).unwrap()));

        // The portable wait cannot complete an extension token, which the extension wait still completes after any
        // number of commits, and a token cannot be completed again after its wait.
        let update = |strict| {
            let inputs = [source.clone(), source.clone(), ArrayIrValue::Reference(destination.clone())];
            bind(KernelOperation::Extension(TestExtension::Update { strict }), &inputs).unwrap().remove(0)
        };
        let token = update(false);
        assert_eq!(error(wait(), &token), incompatible(WAIT_OPERATION_NAME, &token));
        assert_eq!(bind(commit(false), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(bind(commit(false), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(bind(extension_wait(false), std::slice::from_ref(&token)), Ok(vec![]));
        let ArrayIrValue::Reference(reference) = &token else { unreachable!() };
        assert_eq!(
            error(extension_wait(false), &token),
            Some(KernelInterpretationError::UnknownCopyToken { token: reference.id() }),
        );

        // The strict protocol requires exactly one commit of its own protocol before the wait.
        let token = update(true);
        assert_eq!(error(extension_wait(true), &token), incompatible("test_wait", &token));
        assert_eq!(error(commit(false), &token), incompatible("test_commit", &token));
        assert_eq!(bind(commit(true), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(error(commit(true), &token), incompatible("test_commit", &token));
        assert_eq!(error(extension_wait(false), &token), incompatible("test_wait", &token));
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert_eq!(bind(extension_wait(true), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(context.state.pending_copies.borrow().len(), 0);
    }

    #[test]
    fn test_qualified_kernel_context_bind_extension_completion_invariants() {
        /// Test extension exercising fresh root token checks, input liveness and non-consumption invariants,
        /// simultaneous release rejection, deferred write publication through `driver.bind`, and commit and wait
        /// transitions that leave pending state intact on failure.
        #[derive(Clone, Debug)]
        enum InvariantExtension {
            /// Synchronous operation taking one reference input with an optional declared access and optionally
            /// freezing that input inside `interpret`.
            Synchronous {
                /// Optional declared [`ReferenceAccessMode`] on input `0`.
                access_mode: Option<ReferenceAccessMode>,

                /// Whether `interpret` freezes input `0`.
                freeze_input: bool,
            },

            /// Allocation operation taking one non-access reference input, recording its newly allocated root identity,
            /// and optionally freezing input `0` inside `interpret`.
            Allocation {
                /// Slot recording the [`ReferenceId`] of the fresh allocation constructed by `interpret`.
                allocated: Rc<RefCell<Option<ReferenceId>>>,

                /// Whether `interpret` illegally freezes input `0`.
                freeze_extra_input: bool,
            },

            /// Asynchronous producer returning either a fresh token, a viewed token, its input token, a prebuilt
            /// token, or a shared live token slot, optionally reserving or freezing input `0`.
            Asynchronous {
                /// Whether the returned completion output is wrapped in an empty slice view instead of a storage root.
                viewed: bool,

                /// Whether the operation returns its first input reference instead of allocating a fresh token.
                reuse_input: bool,

                /// Whether input `0` is a reserved destination `i32` reference written at `Wait` time.
                reserve_destination: bool,

                /// Whether `interpret` freezes input `0` before returning its completion token.
                freeze_input: bool,

                /// Optional prebuilt token reference returned directly by `interpret`.
                prebuilt: Option<ArrayReference<Array>>,

                /// Optional shared slot returning an existing live token across grid points when present.
                shared: Option<Rc<RefCell<Option<ArrayReference<Array>>>>>,
            },

            /// Strict commit that optionally fails, freezes its token, or freezes an extra reference input during
            /// `interpret`.
            Commit {
                /// Whether `interpret` injects an execution failure after validation.
                fail: bool,

                /// Whether `interpret` illegally freezes the observed completion token.
                freeze: bool,

                /// Whether the operation accepts an extra input at index `1` and freezes it inside `interpret`.
                freeze_extra_input: bool,
            },

            /// Strict wait that optionally fails during `interpret`, omits `freeze()`, poisons its token, freezes an
            /// extra reference input, returns custom outputs, or publishes a deferred write through `driver.bind`.
            Wait {
                /// Whether `interpret` injects an execution failure instead of completing the token.
                fail: bool,

                /// Whether `interpret` freezes the completed token itself.
                freeze: bool,

                /// Whether `interpret` poisons the completed token instead of freezing it.
                poison: bool,

                /// Whether the operation accepts an extra input at index `1` and freezes it inside `interpret`.
                freeze_extra_input: bool,

                /// Output types declared by `infer_output_types`.
                inferred_outputs: Vec<ArrayIrType>,

                /// Output values returned by `interpret`.
                actual_outputs: Vec<ArrayIrValue<Array>>,

                /// Optional destination reference and scalar value published through `driver.bind` during `Wait`.
                publish: Option<(ArrayReference<Array>, i32)>,
            },

            /// Local allocation release accepting an optional extra input at index `1` and optionally freezing that
            /// extra input without freezing input `0` inside `interpret`.
            Release {
                /// Whether the operation accepts an extra input at index `1`.
                extra_input: bool,

                /// Whether `interpret` illegally freezes input `1`.
                freeze_extra_input: bool,
            },
        }

        impl Operation for InvariantExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Synchronous { .. } => "test_invariant_sync",
                    Self::Allocation { .. } => "test_invariant_allocate",
                    Self::Asynchronous { .. } => "test_invariant_async",
                    Self::Commit { .. } => "test_invariant_commit",
                    Self::Wait { .. } => "test_invariant_wait",
                    Self::Release { .. } => "test_invariant_release",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = region_interfaces;
                match self {
                    Self::Synchronous { .. } => {
                        if input_types.len() != 1 {
                            return Err(TypeError::invalid("sync expects one input"));
                        }
                        Ok(vec![])
                    }
                    Self::Allocation { .. } => {
                        if input_types.len() != 1 {
                            return Err(TypeError::invalid("allocation expects one input"));
                        }
                        Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)))])
                    }
                    Self::Asynchronous { reuse_input, reserve_destination, .. } => {
                        let expected = usize::from(*reuse_input) + usize::from(*reserve_destination);
                        if input_types.len() != expected {
                            return Err(TypeError::invalid("unexpected async input count"));
                        }
                        Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))])
                    }
                    Self::Commit { freeze_extra_input, .. } => {
                        if input_types.len() != 1 + usize::from(*freeze_extra_input) {
                            return Err(TypeError::invalid("completion expects matching inputs"));
                        }
                        Ok(vec![])
                    }
                    Self::Wait { freeze_extra_input, inferred_outputs, .. } => {
                        if input_types.len() != 1 + usize::from(*freeze_extra_input) {
                            return Err(TypeError::invalid("completion expects matching inputs"));
                        }
                        Ok(inferred_outputs.clone())
                    }
                    Self::Release { extra_input, .. } => {
                        if input_types.len() != 1 + usize::from(*extra_input) {
                            return Err(TypeError::invalid("release expects matching inputs"));
                        }
                        Ok(vec![])
                    }
                }
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let effects = match self {
                    Self::Synchronous { access_mode: None, .. } => return Cow::Borrowed(Effects::empty()),
                    Self::Synchronous { access_mode: Some(mode), .. } => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: *mode }]
                    }
                    Self::Allocation { .. } | Self::Asynchronous { reserve_destination: false, .. } => {
                        vec![ReferenceEffect::Allocate { output_index: 0 }]
                    }
                    Self::Asynchronous { reserve_destination: true, .. } => vec![
                        ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write },
                        ReferenceEffect::Allocate { output_index: 0 },
                    ],
                    Self::Commit { .. } => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                    }
                    Self::Wait { .. } | Self::Release { .. } => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }]
                    }
                };
                Cow::Owned(Effects::new(EffectClasses::NONE, effects).unwrap())
            }
        }

        impl ReferenceAccessOperation for InvariantExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                match self {
                    Self::Synchronous { .. } | Self::Allocation { .. } => 1,
                    Self::Asynchronous { reuse_input, reserve_destination, .. } => {
                        usize::from(*reuse_input) + usize::from(*reserve_destination)
                    }
                    Self::Commit { freeze_extra_input, .. } | Self::Wait { freeze_extra_input, .. } => {
                        1 + usize::from(*freeze_extra_input)
                    }
                    Self::Release { extra_input, .. } => 1 + usize::from(*extra_input),
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                match self {
                    Self::Synchronous { access_mode: None, .. }
                    | Self::Allocation { .. }
                    | Self::Asynchronous { reserve_destination: false, .. } => None,
                    Self::Synchronous { access_mode: Some(_), .. }
                    | Self::Asynchronous { reserve_destination: true, .. }
                    | Self::Commit { .. }
                    | Self::Wait { .. }
                    | Self::Release { .. } => {
                        let end = self.base_input_count();
                        (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], end..end))
                    }
                }
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for InvariantExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                let protocol = KernelExtensionCompletionProtocol::new("test.invariants").with_required_commit();
                Ok(match self {
                    Self::Synchronous { .. } => KernelExtensionMemorySemantics::Synchronous,
                    Self::Allocation { .. } => KernelExtensionMemorySemantics::Allocation { output_index: 0 },
                    Self::Asynchronous { .. } => {
                        KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                    }
                    Self::Commit { .. } => {
                        KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                    }
                    Self::Wait { .. } => KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol },
                    Self::Release { .. } => KernelExtensionMemorySemantics::Release { input_index: 0 },
                })
            }

            fn replay_cost(&self) -> Option<usize> {
                Some(2)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<InvariantExtension>>>
            for InvariantExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<InvariantExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<InvariantExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                match self {
                    Self::Synchronous { freeze_input, .. } => {
                        if *freeze_input {
                            let [ArrayIrValue::Reference(reference)] = inputs else { unreachable!() };
                            reference.freeze()?;
                        }
                        Ok(vec![])
                    }
                    Self::Allocation { allocated, freeze_extra_input } => {
                        if *freeze_extra_input {
                            let [ArrayIrValue::Reference(extra)] = inputs else { unreachable!() };
                            extra.freeze()?;
                        }
                        let reference = ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32))?);
                        *allocated.borrow_mut() = Some(reference.id());
                        Ok(vec![ArrayIrValue::Reference(reference)])
                    }
                    Self::Asynchronous { viewed, reuse_input, freeze_input, prebuilt, shared, .. } => {
                        if *freeze_input {
                            let ArrayIrValue::Reference(reference) = &inputs[0] else { unreachable!() };
                            reference.freeze()?;
                        }
                        if let Some(token) = prebuilt {
                            return Ok(vec![ArrayIrValue::Reference(token.clone())]);
                        }
                        if let Some(slot) = shared {
                            let mut borrowed = slot.borrow_mut();
                            if let Some(existing) = borrowed.as_ref()
                                && existing.lock_storage().is_ok()
                            {
                                return Ok(vec![ArrayIrValue::Reference(existing.clone())]);
                            }
                            let token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                            *borrowed = Some(token.clone());
                            return Ok(vec![ArrayIrValue::Reference(token)]);
                        }
                        if *reuse_input {
                            return Ok(vec![inputs[0].clone()]);
                        }
                        let mut token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                        if *viewed {
                            token = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] })?;
                        }
                        Ok(vec![ArrayIrValue::Reference(token)])
                    }
                    Self::Commit { fail, freeze, freeze_extra_input } => {
                        if *fail {
                            return Err(ProgramError::UnsupportedOperation {
                                message: "injected extension failure".to_owned(),
                            });
                        }
                        if *freeze {
                            let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };
                            token.freeze()?;
                        }
                        if *freeze_extra_input {
                            let ArrayIrValue::Reference(extra) = &inputs[1] else { unreachable!() };
                            extra.freeze()?;
                        }
                        Ok(vec![])
                    }
                    Self::Wait { fail, freeze, poison, freeze_extra_input, actual_outputs, publish, .. } => {
                        if *fail {
                            return Err(ProgramError::UnsupportedOperation {
                                message: "injected extension failure".to_owned(),
                            });
                        }
                        if let Some((destination, value)) = publish {
                            driver.bind(
                                context,
                                KernelOperation::Portable(ArrayIrOperation::from(ReferenceWriteOperation::new())),
                                AttachedRegions::Empty,
                                &[
                                    ArrayIrValue::Reference(destination.clone()),
                                    ArrayIrValue::Array(Array::scalar(*value)?),
                                ],
                            )?;
                        }
                        if *freeze {
                            let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };
                            token.freeze()?;
                        }
                        if *poison {
                            let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };
                            token
                                .lock_storage()?
                                .wait_until_ready()
                                .unwrap()
                                .take()
                                .unwrap()
                                .1
                                .poison("injected token poison");
                        }
                        if *freeze_extra_input {
                            let ArrayIrValue::Reference(extra) = &inputs[1] else { unreachable!() };
                            extra.freeze()?;
                        }
                        Ok(actual_outputs.clone())
                    }
                    Self::Release { freeze_extra_input, .. } => {
                        if *freeze_extra_input {
                            let ArrayIrValue::Reference(extra) = &inputs[1] else { unreachable!() };
                            extra.freeze()?;
                        }
                        Ok(vec![])
                    }
                }
            }
        }

        let context = test_context::<InvariantExtension>(definition(false, false).references());

        // Returning a reference view instead of a storage root fails without registering a pending token.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: true,
                    reuse_input: false,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_async` completion output 0 must be a storage root scalar token reference".to_owned(),
            )),
        );
        assert!(context.state.pending_copies.borrow().is_empty());

        // Allocate a pending token with a reserved uninitialized destination, and verify reusing an input reference
        // fails with `MalformedProgram`.
        let destination = ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32)).unwrap());
        context.register_uninitialized(destination.id(), &ArrayType::scalar(DataType::I32)).unwrap();
        let token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: true,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[ArrayIrValue::Reference(destination.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(token_reference) = &token else { unreachable!() };
        let pending_reuse_error = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: true,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                std::slice::from_ref(&token),
            )
            .unwrap_err();
        assert_eq!(
            pending_reuse_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: "test_invariant_async",
                token: token_reference.id(),
            }),
        );
        let idle_token = ArrayIrValue::Reference(ArrayReference::new(
            Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap(),
        ));
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: true,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                std::slice::from_ref(&idle_token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_async` completion output 0 must be a fresh token reference".to_owned(),
            )),
        );
        assert_eq!(context.state.pending_copies.borrow().len(), 1);

        // Viewed completion tokens, descriptor validation failures, and `interpret` failures on `Commit` leave
        // `committed == false`, so a subsequent valid `Commit` still succeeds under the protocol that requires one.
        let viewed_token = ArrayIrValue::Reference(
            token_reference.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap(),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&viewed_token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_commit` completion token must be a storage root reference".to_owned(),
            )),
        );
        let extra = ArrayIrValue::Array(Array::scalar(0i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                &[token.clone(), extra],
            ),
            Err(ProgramError::MalformedProgram(
                "operation `test_invariant_commit` reference transforms require 1 inputs but the instruction has 2"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: true,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Ok(vec![]),
        );

        // Viewed completion tokens, `interpret` failures, and `validate_extension_outputs` count or type mismatches on
        // `Wait` keep or restore the committed token and destination reservation in `pending_copies`.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: true,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&viewed_token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` completion token must be a storage root reference".to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: true,
                    freeze: true,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![ArrayIrValue::Array(Array::scalar(1i32).unwrap())],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` returned 1 outputs but inferred 0 output types".to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
                    actual_outputs: vec![ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` output 0 has type `f32[]` instead of inferred type `i32[]`".to_owned(),
            )),
        );
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        let reserved_read_error = context
            .bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(destination.clone())])
            .unwrap_err();
        assert_eq!(
            reserved_read_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token_reference.id(),
            }),
        );

        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: true,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: Some((destination.clone(), 77)),
                }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Ok(vec![]),
        );
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(destination)]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(77i32).unwrap())]),
        );

        // `Wait` freezes the consumed token even when `Wait::interpret` omits calling `token.freeze()` itself.
        let unfrozen_token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&unfrozen_token),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&unfrozen_token),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&unfrozen_token)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], std::slice::from_ref(&unfrozen_token)),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );

        // `Asynchronous` rejects already frozen, previously retired, and previously seen live token references.
        let pre_frozen_token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap());
        pre_frozen_token.freeze().unwrap();
        let ArrayIrValue::Reference(unfrozen_token_reference) = &unfrozen_token else { unreachable!() };
        for non_live in [pre_frozen_token, token_reference.clone(), unfrozen_token_reference.clone()] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(InvariantExtension::Asynchronous {
                        viewed: false,
                        reuse_input: false,
                        reserve_destination: false,
                        freeze_input: false,
                        prebuilt: Some(non_live),
                        shared: None,
                    }),
                    vec![],
                    &[],
                ),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_async` completion output 0 must be a live token reference".to_owned(),
                )),
            );
        }
        let ArrayIrValue::Reference(idle_token_reference) = &idle_token else { unreachable!() };
        let portable_token = context
            .bind(
                ReferenceNewOperation::new(),
                vec![],
                &[ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(portable_token_reference) = &portable_token else { unreachable!() };
        for seen_live in [idle_token_reference.clone(), portable_token_reference.clone()] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(InvariantExtension::Asynchronous {
                        viewed: false,
                        reuse_input: false,
                        reserve_destination: false,
                        freeze_input: false,
                        prebuilt: Some(seen_live),
                        shared: None,
                    }),
                    vec![],
                    &[],
                ),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_async` completion output 0 must be a fresh token reference".to_owned(),
                )),
            );
        }

        // `Synchronous`, `Allocation`, and `Asynchronous` reject both accessed and non-access frozen inputs before
        // `interpret` and reject freezing any previously live reference input during `interpret`.
        let frozen_input = ArrayReference::new(Array::scalar(3i32).unwrap());
        let frozen_input_view = frozen_input.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        frozen_input.freeze().unwrap();
        let rejected_frozen_allocation = Rc::new(RefCell::new(None));
        let uninitialized_count = context.state.uninitialized.borrow().len();
        for target in [&frozen_input, &frozen_input_view] {
            let input_value = ArrayIrValue::Reference(target.clone());
            for access_mode in [None, Some(ReferenceAccessMode::Write)] {
                assert_eq!(
                    context.bind(
                        KernelOperation::Extension(InvariantExtension::Synchronous {
                            access_mode,
                            freeze_input: false,
                        }),
                        vec![],
                        std::slice::from_ref(&input_value),
                    ),
                    Err(ProgramError::custom(ReferenceError::Frozen)),
                );
            }
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(InvariantExtension::Allocation {
                        allocated: rejected_frozen_allocation.clone(),
                        freeze_extra_input: false,
                    }),
                    vec![],
                    std::slice::from_ref(&input_value),
                ),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
            for (reuse_input, reserve_destination) in [(true, false), (false, true)] {
                assert_eq!(
                    context.bind(
                        KernelOperation::Extension(InvariantExtension::Asynchronous {
                            viewed: false,
                            reuse_input,
                            reserve_destination,
                            freeze_input: false,
                            prebuilt: None,
                            shared: None,
                        }),
                        vec![],
                        std::slice::from_ref(&input_value),
                    ),
                    Err(ProgramError::custom(ReferenceError::Frozen)),
                );
            }
        }
        assert_eq!(*rejected_frozen_allocation.borrow(), None);
        assert_eq!(context.state.uninitialized.borrow().len(), uninitialized_count);
        assert!(context.state.pending_copies.borrow().is_empty());

        for access_mode in [None, Some(ReferenceAccessMode::Write)] {
            let live_input = ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32)).unwrap());
            context.register_uninitialized(live_input.id(), &ArrayType::scalar(DataType::I32)).unwrap();
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(InvariantExtension::Synchronous { access_mode, freeze_input: true }),
                    vec![],
                    &[ArrayIrValue::Reference(live_input.clone())],
                ),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_sync` cannot consume reference input 0".to_owned(),
                )),
            );
            assert_eq!(
                context
                    .state
                    .uninitialized
                    .borrow()
                    .get(&live_input.id())
                    .map(|(_, initialized)| initialized.clone()),
                Some(vec![false]),
            );
        }

        let allocated_id = Rc::new(RefCell::new(None));
        let live_allocation_input = ArrayReference::new(Array::scalar(5i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Allocation {
                    allocated: allocated_id.clone(),
                    freeze_extra_input: true,
                }),
                vec![],
                &[ArrayIrValue::Reference(live_allocation_input)],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_allocate` cannot consume reference input 0".to_owned(),
            )),
        );
        let rejected_allocation_id = allocated_id.borrow().unwrap();
        assert!(!context.state.seen_roots.borrow().contains(&rejected_allocation_id));
        assert!(!context.state.uninitialized.borrow().contains_key(&rejected_allocation_id));

        let rejected_async_slot = Rc::new(RefCell::new(None));
        let live_async_input = ArrayReference::new(Array::scalar(5i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: true,
                    freeze_input: true,
                    prebuilt: None,
                    shared: Some(rejected_async_slot.clone()),
                }),
                vec![],
                &[ArrayIrValue::Reference(live_async_input)],
            ),
            Err(ProgramError::MalformedProgram("`test_invariant_async` cannot consume reference input 0".to_owned())),
        );
        let rejected_token_id = rejected_async_slot.borrow().as_ref().unwrap().id();
        assert!(!context.state.seen_roots.borrow().contains(&rejected_token_id));
        assert!(context.state.pending_copies.borrow().is_empty());

        // `Commit` rejects freezing its token before marking it committed, both `Commit` and `Wait` reject an already
        // frozen pending token with `ReferenceError::Frozen` before mutating `pending_copies`, and poisoning `token`
        // during `Wait::interpret` restores `pending_copies` and leaves reserved destinations uninitialized.
        let consumed_commit_token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(consumed_commit_reference) = &consumed_commit_token else { unreachable!() };
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: true,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&consumed_commit_token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_commit` cannot consume its completion token reference".to_owned(),
            )),
        );
        assert!(!context.state.pending_copies.borrow()[&consumed_commit_reference.id()].committed);
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&consumed_commit_token),
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );

        let frozen_wait_token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(frozen_wait_reference) = &frozen_wait_token else { unreachable!() };
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&frozen_wait_token),
            ),
            Ok(vec![]),
        );
        frozen_wait_reference.freeze().unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&frozen_wait_token),
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&frozen_wait_reference.id()));

        let poisoned_wait_destination =
            ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32)).unwrap());
        context
            .register_uninitialized(poisoned_wait_destination.id(), &ArrayType::scalar(DataType::I32))
            .unwrap();
        let poisoned_wait_token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: true,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[ArrayIrValue::Reference(poisoned_wait_destination.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(poisoned_wait_reference) = &poisoned_wait_token else { unreachable!() };
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&poisoned_wait_token),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: true,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                std::slice::from_ref(&poisoned_wait_token),
            ),
            Err(ProgramError::custom(ReferenceError::ExecutionPoisoned { reason: "injected token poison".to_owned() })),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&poisoned_wait_reference.id()));
        assert_eq!(
            context
                .state
                .uninitialized
                .borrow()
                .get(&poisoned_wait_destination.id())
                .map(|(_, initialized)| initialized.clone()),
            Some(vec![false]),
        );

        // `Commit`, `Wait`, and `Release` reject already frozen or newly consumed extra reference inputs without
        // mutating completion or allocation state, and `Release` rejects passing the released reference simultaneously
        // at another input slot.
        let extra_destination = ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32)).unwrap());
        context.register_uninitialized(extra_destination.id(), &ArrayType::scalar(DataType::I32)).unwrap();
        let extra_token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: true,
                    freeze_input: false,
                    prebuilt: None,
                    shared: None,
                }),
                vec![],
                &[ArrayIrValue::Reference(extra_destination.clone())],
            )
            .unwrap()
            .remove(0);
        let ArrayIrValue::Reference(extra_token_reference) = &extra_token else { unreachable!() };
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: true,
                }),
                vec![],
                &[extra_token.clone(), ArrayIrValue::Reference(frozen_input.clone())],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(!context.state.pending_copies.borrow()[&extra_token_reference.id()].committed);

        let live_commit_extra = ArrayReference::new(Array::scalar(6i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: true,
                }),
                vec![],
                &[extra_token.clone(), ArrayIrValue::Reference(live_commit_extra)],
            ),
            Err(ProgramError::MalformedProgram("`test_invariant_commit` cannot consume reference input 1".to_owned())),
        );
        assert!(!context.state.pending_copies.borrow()[&extra_token_reference.id()].committed);

        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&extra_token),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: true,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: Some((extra_destination.clone(), 91)),
                }),
                vec![],
                &[extra_token.clone(), ArrayIrValue::Reference(frozen_input.clone())],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&extra_token_reference.id()));

        let live_wait_extra = ArrayReference::new(Array::scalar(7i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: false,
                    poison: false,
                    freeze_extra_input: true,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                &[extra_token.clone(), ArrayIrValue::Reference(live_wait_extra)],
            ),
            Err(ProgramError::MalformedProgram("`test_invariant_wait` cannot consume reference input 1".to_owned())),
        );
        assert!(extra_token_reference.lock_storage().is_ok());
        assert!(context.state.pending_copies.borrow().contains_key(&extra_token_reference.id()));
        assert_eq!(
            context
                .state
                .uninitialized
                .borrow()
                .get(&extra_destination.id())
                .map(|(_, initialized)| initialized.clone()),
            Some(vec![false]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: true,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: Some((extra_destination.clone(), 91)),
                }),
                vec![],
                std::slice::from_ref(&extra_token),
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(extra_destination)]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(91i32).unwrap())]),
        );

        let unconsumed_allocation_input = ArrayReference::new(Array::scalar(8i32).unwrap());
        let local_allocation = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Allocation {
                    allocated: allocated_id,
                    freeze_extra_input: false,
                }),
                vec![],
                &[ArrayIrValue::Reference(unconsumed_allocation_input.clone())],
            )
            .unwrap()
            .remove(0);
        assert!(unconsumed_allocation_input.lock_storage().is_ok());
        let ArrayIrValue::Reference(local_allocation_reference) = &local_allocation else { unreachable!() };
        let local_allocation_view =
            local_allocation_reference.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        for duplicate in [local_allocation.clone(), ArrayIrValue::Reference(local_allocation_view)] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(InvariantExtension::Release {
                        extra_input: true,
                        freeze_extra_input: false,
                    }),
                    vec![],
                    &[local_allocation.clone(), duplicate],
                ),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_release` cannot use and release the same reference in one instruction".to_owned(),
                )),
            );
        }
        assert!(local_allocation_reference.lock_storage().is_ok());
        assert!(context.state.uninitialized.borrow().contains_key(&local_allocation_reference.id()));

        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Release {
                    extra_input: true,
                    freeze_extra_input: false,
                }),
                vec![],
                &[local_allocation.clone(), ArrayIrValue::Reference(frozen_input)],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(local_allocation_reference.lock_storage().is_ok());
        assert!(context.state.uninitialized.borrow().contains_key(&local_allocation_reference.id()));

        let live_release_extra = ArrayReference::new(Array::scalar(9i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Release { extra_input: true, freeze_extra_input: true }),
                vec![],
                &[local_allocation.clone(), ArrayIrValue::Reference(live_release_extra)],
            ),
            Err(ProgramError::MalformedProgram("`test_invariant_release` cannot consume reference input 1".to_owned())),
        );
        assert!(local_allocation_reference.lock_storage().is_ok());
        assert!(context.state.uninitialized.borrow().contains_key(&local_allocation_reference.id()));

        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Release {
                    extra_input: false,
                    freeze_extra_input: false,
                }),
                vec![],
                std::slice::from_ref(&local_allocation),
            ),
            Ok(vec![]),
        );
        assert_eq!(local_allocation_reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
        assert!(!context.state.uninitialized.borrow().contains_key(&local_allocation_reference.id()));

        // `seen_roots` is shared across all grid points of an invocation, so reusing a live token produced by another
        // grid point fails in every interleaved schedule of `interpret_interleavings`.
        let shared = Rc::new(RefCell::new(None));
        let shared_call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<InvariantExtension>>::new();
        builder.add_input(ArrayIrType::Dimension(shared_call.coordinate_types()[0].clone()));
        let produced = builder
            .add_instruction(
                KernelOperation::Extension(InvariantExtension::Asynchronous {
                    viewed: false,
                    reuse_input: false,
                    reserve_destination: false,
                    freeze_input: false,
                    prebuilt: None,
                    shared: Some(shared),
                }),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                KernelOperation::Extension(InvariantExtension::Commit {
                    fail: false,
                    freeze: false,
                    freeze_extra_input: false,
                }),
                vec![],
                vec![produced],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                KernelOperation::Extension(InvariantExtension::Wait {
                    fail: false,
                    freeze: true,
                    poison: false,
                    freeze_extra_input: false,
                    inferred_outputs: vec![],
                    actual_outputs: vec![],
                    publish: None,
                }),
                vec![],
                vec![produced],
                None,
            )
            .unwrap();
        let shared_definition =
            KernelDefinition::new(shared_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(shared_definition.interpret(vec![], 2), Ok(vec![]));
        let interleavings = shared_definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 20).unwrap();
        assert_eq!(interleavings.len(), 20);
        for execution in interleavings {
            if matches!(execution.order(), [0, 0, 0, 1, 1, 1] | [1, 1, 1, 0, 0, 0]) {
                assert_eq!(execution.result(), &Ok(vec![]));
            } else {
                assert_eq!(
                    execution.result(),
                    &Err(ProgramError::MalformedProgram(
                        "`test_invariant_async` completion output 0 must be a fresh token reference".to_owned(),
                    )),
                );
            }
        }
    }

    #[test]
    fn test_qualified_kernel_context_bind_masked_views_project_validity() {
        let reference = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap());
        let validity = ArrayReference::new(Array::matrix(2, 2, vec![false, false, true, false]).unwrap());
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::from([(reference.id(), validity)]),
                parameter_roots: BTreeMap::new(),
                seen_roots: Rc::new(RefCell::new(BTreeSet::new())),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                maximum_steps: Some(10),
                remaining_steps: Rc::new(Cell::new(10)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        };
        let operation = MaskedLoadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(1),
        }]);
        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(reference),
                    ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![3i32, -2]).unwrap())]),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_non_reference_at_reference_access_slot() {
        let trace = Rc::new(RefCell::new(KernelTraceState::default()));
        let context = QualifiedKernelContext::<TestExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::new(),
                parameter_roots: BTreeMap::new(),
                seen_roots: Rc::new(RefCell::new(BTreeSet::new())),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![2],
                scheduled: false,
                maximum_steps: Some(10),
                remaining_steps: Rc::new(Cell::new(10)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: Some(trace.clone()),
            }),
        };
        let array = ArrayIrValue::Array(Array::scalar(1i32).unwrap());

        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&array)),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_READ_OPERATION_NAME}` input 0 must be an array reference",
            )))),
        );
        assert_eq!(context.state.remaining_steps.get(), 9);

        assert_eq!(
            context.bind(
                KernelOperation::Extension(TestExtension::Commit { strict: false }),
                vec![],
                std::slice::from_ref(&array),
            ),
            Err(ProgramError::Type(TypeError::invalid("`test_commit` input 0 must be an array reference"))),
        );
        assert_eq!(context.state.remaining_steps.get(), 8);

        assert_eq!(
            trace.borrow().entries,
            vec![
                KernelTraceEntry {
                    coordinate: vec![2],
                    operation: REFERENCE_READ_OPERATION_NAME,
                    provenance: Provenance::unknown(),
                    accesses: vec![],
                    pending_copies: vec![],
                },
                KernelTraceEntry {
                    coordinate: vec![2],
                    operation: "test_commit",
                    provenance: Provenance::unknown(),
                    accesses: vec![],
                    pending_copies: vec![],
                },
            ],
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_parameter_access_invariants() {
        /// Synchronous extension declaring either a read or an atomic additive access on input `0` while dynamically
        /// binding either `reference_write` or `reference_atomic_add_update` on that parameter reference.
        #[derive(Copy, Clone, Debug)]
        enum DynamicMutationExtension {
            /// Statically reads input `0` so `KernelDefinition` classifies a `ReadWrite` parameter as `Unmutated`.
            Unmutated {
                /// Whether `interpret` dynamically binds an atomic additive update instead of a plain write.
                atomic: bool,
            },

            /// Statically atomically accumulates into input `0` so `KernelDefinition` classifies a `ReadWrite`
            /// parameter as `AtomicOnly`.
            AtomicOnly {
                /// Whether `interpret` dynamically binds an atomic additive update instead of a plain write.
                atomic: bool,
            },
        }

        impl Operation for DynamicMutationExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Unmutated { .. } => "test_dynamic_unmutated",
                    Self::AtomicOnly { .. } => "test_dynamic_atomic_only",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = region_interfaces;
                if input_types != [ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)))] {
                    return Err(TypeError::invalid("expected one scalar i32 reference input"));
                }
                Ok(vec![])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let mode = match self {
                    Self::Unmutated { .. } => ReferenceAccessMode::Read,
                    Self::AtomicOnly { .. } => ReferenceAccessMode::AtomicAccumulate,
                };
                Cow::Owned(
                    Effects::new(
                        EffectClasses::single(EffectClass::UnorderedIo),
                        vec![ReferenceEffect::Access { input_index: 0, mode }],
                    )
                    .unwrap(),
                )
            }
        }

        impl ReferenceAccessOperation for DynamicMutationExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                1
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1))
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test dynamic mutation extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for DynamicMutationExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }

            fn replay_cost(&self) -> Option<usize> {
                Some(2)
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<DynamicMutationExtension>>>
            for DynamicMutationExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<DynamicMutationExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<DynamicMutationExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let atomic = match self {
                    Self::Unmutated { atomic } | Self::AtomicOnly { atomic } => *atomic,
                };
                let operation = if atomic {
                    KernelOperation::Portable(ArrayIrOperation::from(ReferenceAtomicAddUpdateOperation::new()))
                } else {
                    KernelOperation::Portable(ArrayIrOperation::from(ReferenceWriteOperation::new()))
                };
                driver.bind(
                    context,
                    operation,
                    AttachedRegions::Empty,
                    &[inputs[0].clone(), ArrayIrValue::Array(Array::scalar(5i32)?)],
                )
            }
        }

        let read_only = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let unmutated = ArrayReference::new(Array::vector(vec![15i32, 25]).unwrap());
        let atomic_only = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let write_only = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let read_write = ArrayReference::new(Array::vector(vec![30i32, 40]).unwrap());
        let local = ArrayReference::new(Array::vector(vec![50i32, 60]).unwrap());
        let parameter_roots = BTreeMap::from([
            (read_only.id(), ParameterRootAccess::ReadOnly),
            (unmutated.id(), ParameterRootAccess::Unmutated),
            (atomic_only.id(), ParameterRootAccess::AtomicOnly),
            (write_only.id(), ParameterRootAccess::Mutable),
            (read_write.id(), ParameterRootAccess::Mutable),
        ]);
        let seen_roots = Rc::new(RefCell::new(parameter_roots.keys().copied().collect()));
        let context = QualifiedKernelContext::<TestExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::new(),
                parameter_roots,
                seen_roots,
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                maximum_steps: Some(200),
                remaining_steps: Rc::new(Cell::new(200)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        };

        // Consuming any kernel parameter root or view with `reference_freeze` fails dynamically without freezing it.
        let read_write_view = read_write
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();
        for parameter in [&read_only, &unmutated, &atomic_only, &write_only, &read_write, &read_write_view] {
            assert_eq!(
                context.bind(ReferenceFreezeOperation::new(), vec![], &[ArrayIrValue::Reference(parameter.clone())]),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_FREEZE_OPERATION_NAME}` cannot consume a kernel parameter reference",
                ))),
            );
        }

        // Mutating a read-only or statically unmutated `ReadWrite` parameter root fails across portable, kernel
        // memory, and extension operations.
        let replacement = ArrayIrValue::Array(Array::vector(vec![99i32, 100]).unwrap());
        let mask = ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap());
        for (parameter, kind) in [(&read_only, "a read-only"), (&unmutated, "an unmutated")] {
            assert_eq!(
                context.bind(
                    ReferenceWriteOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_WRITE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    ReferenceSwapOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_SWAP_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    ReferenceAddUpdateOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_ADD_UPDATE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    ReferenceAtomicAddUpdateOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                    vec![],
                    &[
                        ArrayIrValue::Reference(parameter.clone()),
                        ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                        ArrayIrValue::Array(Array::vector(vec![99i32]).unwrap()),
                    ],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{TILE_STORE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    MaskedStoreOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone(), mask.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{MASKED_STORE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    MaskedAtomicAddUpdateOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(parameter.clone()), replacement.clone(), mask.clone()],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    AsyncCopyOperation::new(),
                    vec![],
                    &[ArrayIrValue::Reference(local.clone()), ArrayIrValue::Reference(parameter.clone())],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`{ASYNC_COPY_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(TestExtension::CopyInto {
                        source_first: true,
                        transforms: [vec![], vec![]],
                    }),
                    vec![],
                    &[ArrayIrValue::Reference(local.clone()), ArrayIrValue::Reference(parameter.clone())],
                ),
                Err(ProgramError::MalformedProgram(format!(
                    "`test_copy_into` cannot mutate {kind} kernel parameter reference",
                ))),
            );
        }

        // Statically atomic-only `ReadWrite` parameters reject both reads and non-atomic mutations while admitting
        // atomic additive accumulations.
        let atomic_error = |operation: &str| {
            Err(ProgramError::MalformedProgram(format!(
                "`{operation}` can only atomically accumulate into an atomic-only kernel parameter reference",
            )))
        };
        assert_eq!(
            context.bind(
                ReferenceWriteOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), replacement.clone()],
            ),
            atomic_error(REFERENCE_WRITE_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                ReferenceSwapOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), replacement.clone()],
            ),
            atomic_error(REFERENCE_SWAP_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                ReferenceAddUpdateOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), replacement.clone()],
            ),
            atomic_error(REFERENCE_ADD_UPDATE_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    ArrayIrValue::Reference(atomic_only.clone()),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![99i32]).unwrap()),
                ],
            ),
            atomic_error(TILE_STORE_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                MaskedStoreOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), replacement.clone(), mask.clone()],
            ),
            atomic_error(MASKED_STORE_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(local.clone()), ArrayIrValue::Reference(atomic_only.clone())],
            ),
            atomic_error(ASYNC_COPY_OPERATION_NAME),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(TestExtension::CopyInto {
                    source_first: true,
                    transforms: [vec![], vec![]],
                }),
                vec![],
                &[ArrayIrValue::Reference(local), ArrayIrValue::Reference(atomic_only.clone())],
            ),
            atomic_error("test_copy_into"),
        );

        let increment = ArrayIrValue::Array(Array::vector(vec![10i32, 20]).unwrap());
        assert_eq!(
            context.bind(
                ReferenceAtomicAddUpdateOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), increment.clone()],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(atomic_only.clone()), increment, mask],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(atomic_only.clone())]),
            atomic_error(REFERENCE_READ_OPERATION_NAME),
        );
        assert_eq!(atomic_only.read().unwrap(), Array::vector(vec![21i32, 22]).unwrap());

        // Reading `read_only` and `unmutated` and mutating `write_only` and `read_write` remain permitted.
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(read_only)]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10i32, 20]).unwrap())]),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(unmutated)]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![15i32, 25]).unwrap())]),
        );
        assert_eq!(
            context.bind(
                ReferenceWriteOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(write_only), replacement.clone()],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(ReferenceWriteOperation::new(), vec![], &[ArrayIrValue::Reference(read_write), replacement]),
            Ok(vec![]),
        );

        // End-to-end replay derives `Unmutated` and `AtomicOnly` for `ReadWrite` parameters across both ordinary and
        // scheduled execution.
        let build_definition = |extension: DynamicMutationExtension| {
            let call = mapped_call(
                Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
                vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
                vec![],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DynamicMutationExtension>>::new();
            let parameter = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            builder
                .add_instruction(KernelOperation::Extension(extension), vec![], vec![parameter], None)
                .unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            KernelDefinition::new(call, body).unwrap()
        };

        let options = KernelDebugOptions::new();
        let initial = Array::scalar(3i32).unwrap();
        for (extension, expected) in [
            (
                DynamicMutationExtension::Unmutated { atomic: false },
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_WRITE_OPERATION_NAME}` cannot mutate an unmutated kernel parameter reference",
                ))),
            ),
            (
                DynamicMutationExtension::Unmutated { atomic: true },
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate an unmutated kernel parameter \
                     reference",
                ))),
            ),
            (
                DynamicMutationExtension::AtomicOnly { atomic: false },
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_WRITE_OPERATION_NAME}` can only atomically accumulate into an atomic-only kernel \
                     parameter reference",
                ))),
            ),
            (DynamicMutationExtension::AtomicOnly { atomic: true }, Ok(vec![Array::scalar(13i32).unwrap()])),
        ] {
            let definition = build_definition(extension);
            assert_eq!(definition.interpret(vec![initial.clone()], 2), expected);
            let interleavings = definition.interpret_interleavings(vec![initial.clone()], &options, 2).unwrap();
            assert_eq!(interleavings.len(), 2);
            for execution in interleavings {
                assert_eq!(execution.result(), &expected);
            }
        }
    }

    #[test]
    fn test_qualified_kernel_context_bind_extension_declarations_and_synchronous_aliases() {
        /// Test extension covering pre-execution declaration checks and synchronous runtime alias verification.
        #[derive(Clone, Debug)]
        enum AliasTestExtension {
            /// Valid synchronous alias returning its exact input reference.
            ValidAlias,

            /// Synchronous alias returning a fresh root reference of the same type.
            MismatchedRootAlias,

            /// Synchronous alias returning a slice view over the full extent of its input reference root.
            MismatchedPathAlias,

            /// Valid allocation whose `reference_output_identity_input` returns `Some` only out of bounds.
            ValidAllocate,

            /// Synchronous alias naming an out-of-bounds input index.
            AliasOutOfBoundsInput,

            /// Synchronous alias pairing a non-reference input with a reference output.
            AliasNonReferenceInput,

            /// Synchronous alias pairing a reference input with a non-reference output.
            AliasNonReferenceOutput,

            /// Synchronous alias over a `zero` referent.
            AliasZeroReferent,

            /// Synchronous alias pairing mismatched referent shapes.
            AliasShapeMismatch,

            /// Synchronous operation returning an unaccounted reference output.
            UnaccountedSynchronousOutput,

            /// Allocation whose declared output index is an array rather than a reference.
            AllocationNonReferenceOutput,

            /// Allocation whose declared reference output has an invalid referent.
            AllocationInvalidReferent(ArrayType),

            /// Asynchronous operation whose declared completion output is not `ref<token>`.
            AsynchronousInvalidOutput(ArrayIrType),

            /// Commit operation returning an unaccounted reference output.
            UnaccountedCommitOutput,

            /// Commit operation whose declared completion input is not `ref<token>`.
            CommitNonTokenInput,

            /// Commit operation declaring a consuming access instead of a read on its completion input.
            CommitInvalidEffect,

            /// Commit operation declaring a reference output alias.
            CommitWithAlias,

            /// Wait operation whose declared completion input is not `ref<token>`.
            WaitNonTokenInput,
        }

        impl Operation for AliasTestExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::ValidAlias | Self::MismatchedRootAlias | Self::MismatchedPathAlias => "test_sync_alias",
                    Self::ValidAllocate => "test_valid_allocate",
                    Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch => "test_invalid_alias",
                    Self::UnaccountedSynchronousOutput => "test_unaccounted_sync_output",
                    Self::AllocationNonReferenceOutput | Self::AllocationInvalidReferent(_) => {
                        "test_invalid_allocation"
                    }
                    Self::AsynchronousInvalidOutput(_) => "test_invalid_async",
                    Self::UnaccountedCommitOutput => "test_unaccounted_commit_output",
                    Self::CommitNonTokenInput | Self::CommitInvalidEffect | Self::CommitWithAlias => {
                        "test_invalid_commit"
                    }
                    Self::WaitNonTokenInput => "test_invalid_wait",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                let vector_reference =
                    ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])));
                Ok(match self {
                    Self::ValidAlias
                    | Self::MismatchedRootAlias
                    | Self::MismatchedPathAlias
                    | Self::AliasZeroReferent
                    | Self::CommitWithAlias => input_types.to_vec(),
                    Self::ValidAllocate
                    | Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::UnaccountedSynchronousOutput
                    | Self::UnaccountedCommitOutput => vec![vector_reference],
                    Self::AliasNonReferenceOutput | Self::AllocationNonReferenceOutput => {
                        vec![ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2]))]
                    }
                    Self::AliasShapeMismatch => {
                        vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [1])))]
                    }
                    Self::AllocationInvalidReferent(referent) => {
                        vec![ArrayIrType::Reference(ReferenceType::new(referent.clone()))]
                    }
                    Self::AsynchronousInvalidOutput(output_type) => vec![output_type.clone()],
                    Self::CommitNonTokenInput | Self::CommitInvalidEffect | Self::WaitNonTokenInput => vec![],
                })
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let effects = match self {
                    Self::ValidAlias
                    | Self::MismatchedRootAlias
                    | Self::MismatchedPathAlias
                    | Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch
                    | Self::UnaccountedSynchronousOutput => return Cow::Borrowed(Effects::empty()),
                    Self::ValidAllocate
                    | Self::AllocationNonReferenceOutput
                    | Self::AllocationInvalidReferent(_)
                    | Self::AsynchronousInvalidOutput(_) => vec![ReferenceEffect::Allocate { output_index: 0 }],
                    Self::UnaccountedCommitOutput | Self::CommitNonTokenInput | Self::CommitWithAlias => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                    }
                    Self::CommitInvalidEffect | Self::WaitNonTokenInput => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }]
                    }
                };
                Cow::Owned(Effects::new(EffectClasses::NONE, effects).unwrap())
            }

            fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
                match self {
                    Self::ValidAlias
                    | Self::MismatchedRootAlias
                    | Self::MismatchedPathAlias
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch
                    | Self::CommitWithAlias => Some(if output_index == 0 { 0 } else { 99 }),
                    Self::ValidAllocate => (output_index >= 1).then_some(99),
                    Self::AliasOutOfBoundsInput => (output_index == 0).then_some(3),
                    _ => None,
                }
            }
        }

        impl ReferenceAccessOperation for AliasTestExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                match self {
                    Self::ValidAlias
                    | Self::MismatchedRootAlias
                    | Self::MismatchedPathAlias
                    | Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch
                    | Self::UnaccountedCommitOutput
                    | Self::CommitNonTokenInput
                    | Self::CommitInvalidEffect
                    | Self::CommitWithAlias
                    | Self::WaitNonTokenInput => 1,
                    Self::ValidAllocate
                    | Self::UnaccountedSynchronousOutput
                    | Self::AllocationNonReferenceOutput
                    | Self::AllocationInvalidReferent(_)
                    | Self::AsynchronousInvalidOutput(_) => 0,
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                match self {
                    Self::UnaccountedCommitOutput
                    | Self::CommitNonTokenInput
                    | Self::CommitInvalidEffect
                    | Self::CommitWithAlias
                    | Self::WaitNonTokenInput => (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1)),
                    _ => None,
                }
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test declaration extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for AliasTestExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                let protocol = KernelExtensionCompletionProtocol::new("test.alias");
                Ok(match self {
                    Self::ValidAlias
                    | Self::MismatchedRootAlias
                    | Self::MismatchedPathAlias
                    | Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch
                    | Self::UnaccountedSynchronousOutput => KernelExtensionMemorySemantics::Synchronous,
                    Self::ValidAllocate | Self::AllocationNonReferenceOutput | Self::AllocationInvalidReferent(_) => {
                        KernelExtensionMemorySemantics::Allocation { output_index: 0 }
                    }
                    Self::AsynchronousInvalidOutput(_) => {
                        KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                    }
                    Self::UnaccountedCommitOutput
                    | Self::CommitNonTokenInput
                    | Self::CommitInvalidEffect
                    | Self::CommitWithAlias => {
                        KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                    }
                    Self::WaitNonTokenInput => {
                        KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }
                    }
                })
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<AliasTestExtension>>>
            for AliasTestExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<AliasTestExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<AliasTestExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = (context, driver);
                match self {
                    Self::ValidAlias => Ok(vec![inputs[0].clone()]),
                    Self::MismatchedRootAlias => {
                        Ok(vec![ArrayIrValue::Reference(ArrayReference::new(Array::vector(vec![0i32, 0])?))])
                    }
                    Self::MismatchedPathAlias => {
                        let [ArrayIrValue::Reference(reference)] = inputs else { unreachable!() };
                        let sliced = reference.with_transform(ArrayReferenceTransform::Slice {
                            axes: vec![ArraySliceAxis::new(0, 2, 1)],
                        })?;
                        Ok(vec![ArrayIrValue::Reference(sliced)])
                    }
                    Self::ValidAllocate => Ok(vec![ArrayIrValue::Reference(ArrayReference::new(
                        Array::uninitialized(ArrayType::new_static(DataType::I32, [2]))?,
                    ))]),
                    Self::AliasOutOfBoundsInput
                    | Self::AliasNonReferenceInput
                    | Self::AliasNonReferenceOutput
                    | Self::AliasZeroReferent
                    | Self::AliasShapeMismatch
                    | Self::UnaccountedSynchronousOutput
                    | Self::AllocationNonReferenceOutput
                    | Self::AllocationInvalidReferent(_)
                    | Self::AsynchronousInvalidOutput(_)
                    | Self::UnaccountedCommitOutput
                    | Self::CommitNonTokenInput
                    | Self::CommitInvalidEffect
                    | Self::CommitWithAlias
                    | Self::WaitNonTokenInput => unreachable!("malformed declarations are rejected before execution"),
                }
            }
        }

        let context = test_context::<AliasTestExtension>(definition(false, false).references());
        let root = ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap());
        let root_value = ArrayIrValue::Reference(root.clone());
        let sliced_value = ArrayIrValue::Reference(
            root.with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
                .unwrap(),
        );
        let idle_token = ArrayIrValue::Reference(ArrayReference::new(
            Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap(),
        ));

        // Valid synchronous aliases preserve root and path across both storage roots and views, and out-of-bounds
        // `reference_output_identity_input` indices are never consulted.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::ValidAlias),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Ok(vec![root_value.clone()]),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::ValidAlias),
                vec![],
                std::slice::from_ref(&sliced_value),
            ),
            Ok(vec![sliced_value]),
        );
        let frozen_alias_root = ArrayReference::new(Array::vector(vec![17i32, 19]).unwrap());
        frozen_alias_root.freeze().unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::ValidAlias),
                vec![],
                &[ArrayIrValue::Reference(frozen_alias_root)],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        let allocated_outputs =
            context.bind(KernelOperation::Extension(AliasTestExtension::ValidAllocate), vec![], &[]).unwrap();
        let [ArrayIrValue::Reference(allocated)] = allocated_outputs.as_slice() else { unreachable!() };
        assert!(allocated.is_storage_root());
        let expected_referent = ArrayType::new_static(DataType::I32, [2]);
        assert_eq!(allocated.r#type().into_owned(), ReferenceType::new(expected_referent.clone()));
        assert_eq!(
            context
                .state
                .uninitialized
                .borrow()
                .get(&allocated.id())
                .map(|(addressing, initialized)| (addressing.r#type().clone(), initialized.clone())),
            Some((expected_referent, vec![false, false])),
        );

        // Synchronous runtime alias root or path mismatches fail after output type checking.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::MismatchedRootAlias),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_sync_alias` output 0 must alias reference input 0 with the same root and path".to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::MismatchedPathAlias),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_sync_alias` output 0 must alias reference input 0 with the same root and path".to_owned(),
            )),
        );

        // Pre-execution declaration checks reject invalid alias pairings, unaccounted reference outputs, invalid
        // allocation referents, and non-token completion inputs and outputs before `interpret` runs.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::AliasOutOfBoundsInput),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_alias` reference alias output 0 and input 3 must both be array references"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::AliasNonReferenceInput),
                vec![],
                &[ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap())],
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_alias` reference alias output 0 and input 0 must both be array references"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::AliasNonReferenceOutput),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_alias` reference alias output 0 and input 0 must both be array references"
                    .to_owned(),
            )),
        );
        let zero_reference = ArrayIrValue::Reference(ArrayReference::new(
            Array::new(ArrayType::scalar(DataType::Zero), vec![]).unwrap(),
        ));
        assert_eq!(
            context.bind(KernelOperation::Extension(AliasTestExtension::AliasZeroReferent), vec![], &[zero_reference]),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_alias` cannot alias zero references with synchronous memory semantics"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::AliasShapeMismatch),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_alias` reference alias output 0 and input 0 must have matching referent \
                 shapes"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(KernelOperation::Extension(AliasTestExtension::UnaccountedSynchronousOutput), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "extension `test_unaccounted_sync_output` reference output 0 must declare an allocation or input alias"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(KernelOperation::Extension(AliasTestExtension::AllocationNonReferenceOutput), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_allocation` allocation output 0 must be an array reference".to_owned(),
            )),
        );
        for invalid_referent in [
            ArrayType::scalar(DataType::Token),
            ArrayType::scalar(DataType::Zero),
            ArrayType::new(
                DataType::I32,
                Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::unbounded()).into()]),
            ),
            ArrayType::new_static(DataType::I32, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![0]))),
        ] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(AliasTestExtension::AllocationInvalidReferent(invalid_referent)),
                    vec![],
                    &[],
                ),
                Err(ProgramError::MalformedProgram(
                    "extension `test_invalid_allocation` allocation output 0 requires a physical addressable array \
                     referent"
                        .to_owned(),
                )),
            );
        }
        for invalid_completion in [
            ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::Token, [1]))),
        ] {
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(AliasTestExtension::AsynchronousInvalidOutput(invalid_completion)),
                    vec![],
                    &[],
                ),
                Err(ProgramError::MalformedProgram(
                    "extension `test_invalid_async` completion output 0 must be a scalar token reference".to_owned(),
                )),
            );
        }
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::UnaccountedCommitOutput),
                vec![],
                std::slice::from_ref(&idle_token),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_unaccounted_commit_output` reference output 0 must declare an allocation or input \
                 alias"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::CommitNonTokenInput),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_commit` completion input 0 must be a scalar token reference".to_owned(),
            )),
        );
        for invalid_commit in [AliasTestExtension::CommitInvalidEffect, AliasTestExtension::CommitWithAlias] {
            assert_eq!(
                context.bind(KernelOperation::Extension(invalid_commit), vec![], std::slice::from_ref(&idle_token)),
                Err(ProgramError::MalformedProgram(
                    "extension `test_invalid_commit` commit must read only its declared completion reference with no \
                     aliases"
                        .to_owned(),
                )),
            );
        }
        assert_eq!(
            context.bind(
                KernelOperation::Extension(AliasTestExtension::WaitNonTokenInput),
                vec![],
                std::slice::from_ref(&root_value),
            ),
            Err(ProgramError::MalformedProgram(
                "extension `test_invalid_wait` completion input 0 must be a scalar token reference".to_owned(),
            )),
        );
    }

    #[test]
    fn test_qualified_kernel_context_bind_scheduled_extension_replay_cost() {
        /// Test extension whose outer variant has a positive replay cost and dynamically binds an inner variant with a
        /// configurable `replay_cost()`.
        #[derive(Copy, Clone, Debug)]
        enum ReplayCostExtension {
            /// Outer operation admitted by static schedule planning (i.e., `replay_cost() == Some(2)`).
            Outer(Option<usize>),

            /// Dynamically bound inner operation returning the configured `replay_cost()`.
            Inner(Option<usize>),
        }

        impl Operation for ReplayCostExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Outer(_) => "test_replay_cost_outer",
                    Self::Inner(_) => "test_replay_cost_inner",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
            }
        }

        impl ReferenceAccessOperation for ReplayCostExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation {
                    message: "test replay cost extension has no reference transforms".to_owned(),
                })
            }
        }

        impl KernelExtension for ReplayCostExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }

            fn replay_cost(&self) -> Option<usize> {
                match self {
                    Self::Outer(_) => Some(2),
                    Self::Inner(cost) => *cost,
                }
            }
        }

        impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<ReplayCostExtension>>>
            for ReplayCostExtension
        {
            fn interpret<
                D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<ReplayCostExtension>>>,
            >(
                &self,
                context: &EagerContext<ArrayIrValue<Array>, KernelOperation<ReplayCostExtension>>,
                driver: &D,
                inputs: &[ArrayIrValue<Array>],
            ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
                let _ = inputs;
                match self {
                    Self::Outer(cost) => driver.bind(
                        context,
                        KernelOperation::Extension(Self::Inner(*cost)),
                        AttachedRegions::Empty,
                        &[],
                    ),
                    Self::Inner(_) => Ok(vec![]),
                }
            }
        }

        let scheduled_context = QualifiedKernelContext::<ReplayCostExtension> {
            eager: EagerContext::new(),
            state: Rc::new(QualifiedKernelContextState {
                validity: BTreeMap::new(),
                parameter_roots: BTreeMap::new(),
                seen_roots: Rc::new(RefCell::new(BTreeSet::new())),
                uninitialized: Rc::new(RefCell::new(BTreeMap::new())),
                references: Rc::new(definition(false, false).references().clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: true,
                maximum_steps: Some(10),
                remaining_steps: Rc::new(Cell::new(10)),
                nan_checks: false,
                infinity_checks: false,
                provenance: Rc::new(ProvenanceState::new()),
                pending_copies: RefCell::new(BTreeMap::new()),
                trace: None,
            }),
        };

        let unknown_error = scheduled_context
            .bind(KernelOperation::Extension(ReplayCostExtension::Inner(None)), vec![], &[])
            .unwrap_err();
        assert_eq!(
            unknown_error.downcast_custom::<KernelSchedulingError>(),
            Some(&KernelSchedulingError::Unsupported { reason: "extension operations of unknown replay cost" }),
        );
        let zero_error = scheduled_context
            .bind(KernelOperation::Extension(ReplayCostExtension::Inner(Some(0))), vec![], &[])
            .unwrap_err();
        assert_eq!(
            zero_error.downcast_custom::<KernelSchedulingError>(),
            Some(&KernelSchedulingError::Unsupported { reason: "extension operations without a positive replay cost" }),
        );
        assert_eq!(
            scheduled_context.bind(KernelOperation::Extension(ReplayCostExtension::Inner(Some(1))), vec![], &[]),
            Ok(vec![]),
        );

        let build_definition = |cost: Option<usize>| {
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<ReplayCostExtension>>::new();
            builder
                .add_instruction(KernelOperation::Extension(ReplayCostExtension::Outer(cost)), vec![], vec![], None)
                .unwrap();
            let body =
                builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
            KernelDefinition::new(call, body).unwrap()
        };

        let options = KernelDebugOptions::new();
        for (cost, expected_reason) in [
            (None, Some("extension operations of unknown replay cost")),
            (Some(0), Some("extension operations without a positive replay cost")),
            (Some(1), None),
        ] {
            let definition = build_definition(cost);
            assert_eq!(definition.interpret(vec![], 1), Ok(vec![]));
            let interleavings = definition.interpret_interleavings(vec![], &options, 1).unwrap();
            assert_eq!(interleavings.len(), 1);
            match expected_reason {
                Some(reason) => assert_eq!(
                    interleavings[0].result().as_ref().unwrap_err().downcast_custom::<KernelSchedulingError>(),
                    Some(&KernelSchedulingError::Unsupported { reason }),
                ),
                None => assert_eq!(interleavings[0].result(), &Ok(vec![])),
            }
        }
    }
}
