//! Host interpreter for qualified kernel calls, which executes kernels on host [`Array`]s through canonical references
//! and program replay.
//!
//! The host interpreter provides the reference semantics of a kernel. It qualifies a [`KernelCallOperation`] together
//! with its attached body, allocates private reference storage, and then replays the verified body once per grid point.
//! It requires no device and no compiler, so it serves both as the executable specification against which compiled
//! kernels are checked and as a debugger for kernel bodies.
//!
//! # Qualification and Storage
//!
//! [Scalar prefetch specialization](KernelDefinition::specialize_prefetch) binds scalar inputs before the interpreter
//! qualifies a launch. Grid extents must be static. Qualification checks definite initialization, output coverage, and
//! freedom from data races. Windows may overlap when the grid orders the accesses or the accesses are compatible (e.g.,
//! atomic updates). The resulting [`KernelReferenceSummary`] identifies swaps whose old values are unused and can be
//! lowered to stores.
//!
//! Input arrays remain immutable. Every invocation owns one private [`ArrayReference`] root per kernel parameter, which
//! starts from the input array of a read-only or read-write parameter and from uninitialized storage for a write-only
//! parameter. Only the completed roots of writable parameters become outputs, and a failure never publishes a partially
//! updated array.
//!
//! [`Array::uninitialized`] allocates write-only roots, private tiles, and scratch storage without requiring a numeric
//! zero, which some types (e.g., [`DataType::F8E8M0FNU`]) cannot represent. The interpreter tracks initialization per
//! element for write-only roots and tiles, scratch storage, and local extension allocations. This catches reads of
//! unwritten elements even in operations bound dynamically by a rule. Such reads fail with
//! [`KernelInterpretationError::UninitializedRead`]. If an extension's
//! [read condition](KernelExtension::read_condition_input) is false, its read-write accesses may overwrite
//! uninitialized elements. The interpreter still reserves those elements until the operation completes. A nested
//! region can borrow an enclosing allocation but cannot consume it. On exit, it transfers returned allocations to
//! its caller and retires the rest.
//!
//! # Grid Point Replay
//!
//! For each grid point, the interpreter evaluates every parameter mapping at the point's coordinates and builds the
//! window that the body receives for that parameter.
//!
//!   - An in-bounds window is a view of the root through the window's valid transform, so it aliases the root and every
//!     write to it updates the root directly.
//!   - A masked window is a private uninitialized tile whose type is the referent type of the parameter's body type.
//!     The tile loads the valid region of the root before the body runs and records which of its elements are valid.
//!     Unless its parameter is read-only, it publishes its valid region back to the root after the body completes, so
//!     private padding is never published.
//!
//! The body then receives these windows followed by the grid point's coordinates. Masked loads, stores, swaps, and
//! atomic additive updates on a masked window intersect their explicit mask with the validity of the elements that they
//! select. Any other access that reads a selection of a masked window containing invalid elements fails with
//! [`KernelMemoryError::UnmaskedWindowAccess`]. A swap whose old value is never used is lowered to a store by
//! qualification, so replay executes it as the equivalent [`ReferenceWriteOperation`] or [`MaskedStoreOperation`],
//! which reads nothing. Its trace entry records a write, and its unused output is uninitialized storage that the
//! numerical checks never inspect. A [`WindowMaskOperation`](crate::WindowMaskOperation) returns the validity of the
//! elements that its reference selects without accessing storage, and every element of a window without recorded
//! validity (e.g., an in-bounds window) is valid. A `scratch` instruction allocates fresh uninitialized storage on
//! every binding.
//!
//! An [`AsyncCopyOperation`](crate::memory::AsyncCopyOperation) captures the initialized source elements when it is
//! issued, reserves its source against mutation and its destination against any access, and records a pending copy
//! under a fresh completion token. Conflicts between the source and destination fail with
//! [`KernelInterpretationError::OverlappingCopy`]. Conflicts with an outstanding reservation fail with
//! [`KernelInterpretationError::PendingCopyAccess`]. A matching [`WaitOperation`](crate::WaitOperation) in the same
//! region publishes the captured value. An unknown or consumed token produces
//! [`KernelInterpretationError::UnknownCopyToken`]. Leaving a region or grid point with outstanding copies started
//! there produces [`KernelInterpretationError::PendingCopies`] before publication of its windows.
//!
//! An asynchronous extension supplies a fresh root token and performs its own data movement. The interpreter reserves
//! the declared accesses until an extension wait consumes the token. For a [slice](KernelExtension::reference_slice),
//! the interpreter resolves the index when issuing the operation. Only the selected elements are reserved and only
//! writes to those elements become visible at the wait. Commits and waits must match the producer's
//! [protocol](KernelExtensionMemorySemantics::Asynchronous) and region. A mismatch, including mixing portable and
//! extension tokens, produces [`KernelInterpretationError::IncompatibleCompletion`]. The interpreter lifts the retiring
//! reservations while a wait rule runs so the rule can bind its deferred writes. If the rule or its output checks fail,
//! the interpreter restores the pending record. This cannot undo side effects that the rule itself has already
//! performed.
//!
//! Ordinary host interpretation runs grid points one at a time. When parallel grid points update the same value
//! atomically, different interleavings of their instructions can produce different floating-point outputs.
//! [`KernelDefinition::interpret_interleavings`] and [`KernelDefinition::interpret_random_interleavings`] explore these
//! interleavings for supported kernels.
//!
//! All bindings, including those issued by rules, run through a private context that records the optional trace,
//! charges a step, and applies numerical and memory checks. Canonical eager rules enter nested regions through
//! [`RegionInterpreter`] in the same context. Each region entry also consumes a step.
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::interpret`] bounds the work of [launch qualification](crate::initialization), including grid
//!     enumeration and analysis of first and later cases for carried windows. Replay has no step limit. Ordinary
//!     [`Program::interpret`](ryft_core::Program::interpret) of a `kernel_call` uses the same path with
//!     [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`].
//!   - [`KernelDefinition::interpret_with_options`] applies the grid point limit, optional step limit, and numerical
//!     checks of [`KernelDebugOptions`] without recording a trace. Exceeding the grid point limit produces
//!     [`KernelInterpretationError::ProgramLimit`] before qualification, even for a grid that needs no enumeration.
//!   - [`KernelDefinition::interpret_with_trace`] applies the same [`KernelDebugOptions`] and additionally records a
//!     [`KernelTraceEntry`] for every attempted operation binding, restricted to the grid point selected by
//!     [`KernelDebugOptions::with_coordinate_filter`] when configured, with a [`KernelTraceAccess`] for each of its
//!     reference accesses.
//!
//! The interpreter records a binding after attempting to resolve its reference views and before applying its effects.
//! If a view cannot be resolved (e.g., a dynamic index into an empty axis), the entry lists the accesses resolved
//! before the failure. The binding still consumes a replay step. To investigate a failure, retain the trace before
//! propagating the execution result.
//!
//! Optional NaN and infinity checks inspect ordinary operation inputs and outputs and the elements updated by in-place
//! additions and atomic operations. They cover complex components and low-precision floating-point formats. The checks
//! skip other reference storage, including uninitialized scratch. Widening values for diagnostics preserves operation
//! precision and rounding.
//!
//! ```rust
//! # use ryft_core::{Array, ProgramError};
//! # use ryft_kernels::{KernelDebugOptions, KernelDefinition};
//! #
//! # fn inspect(definition: &KernelDefinition, inputs: Vec<Array>) -> Result<(), ProgramError> {
//! let options = KernelDebugOptions::new().with_maximum_steps(10_000).with_nan_checks(true);
//! let mut trace = Vec::new();
//! let result = definition.interpret_with_trace(inputs, &options, &mut trace);
//!
//! for entry in trace {
//!     eprintln!("{entry}");
//! }
//!
//! let outputs = result?;
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::{Display, Formatter};
use std::rc::Rc;

use thiserror::Error;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReference, ArrayReferenceTransform,
    ArraySliceAxis, ArrayType, AttachedRegions, Complex, Concretizable, Context, DataType, DimensionValue, Domain,
    EagerContext, Effects, InstructionId, InterpretableOperation, InterpretationDriver, Operation, ProgramError,
    Provenance, ProvenanceScope, ProvenanceState, ReferenceAccessMode, ReferenceError, ReferenceId,
    ReferenceWriteOperation, RegionDriver, RegionInterpreter, RegionRef, TypeError, Typed, ValueResolution,
    WeakReference, validated_reference_access_descriptors,
};

use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
use crate::initialization::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelInitializationError, RegionRefKernelInitializationExtension,
    is_unsupported_portable_operation, slice_axes_overlap,
};
use crate::mappings::BoundaryPolicy;
use crate::memory::{KernelMemoryError, MaskedStoreOperation, WINDOW_MASK_OPERATION_NAME};
use crate::operations::{
    KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics, KernelOperation,
    is_completion_compatible,
};
use crate::scheduling::{KernelSchedulingError, validate_extension_replay_cost};
use crate::validation::{KernelParameterAccess, KernelParameterSummary, KernelReferenceSummary, KernelSwapLowering};

/// Failure of the host interpreter while it replays a qualified kernel body. The replay fails when an enabled numerical
/// check finds a NaN or infinity, when the asynchronous copy protocol or definite initialization contract is violated
/// at runtime, or when a debug entry point exceeds its grid point or replay step limit. Qualification failures are
/// reported separately as [`KernelInitializationError`]s. The debugging limits and checks never alter the device
/// semantics of the kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelInterpretationError {
    #[error(
        "nan in `{operation}` {position} {value} element {element} of type `{data_type}` at grid point {coordinate:?}"
    )]
    NaN {
        operation: &'static str,
        position: &'static str,
        value: usize,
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
        position: &'static str,
        value: usize,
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
/// [`KernelDefinition::interpret_interleavings`], and [`KernelDefinition::interpret_random_interleavings`] apply a step
/// limit when [`KernelDebugOptions::maximum_steps`] is [`Some`]. [`KernelDefinition::interpret`],
/// [`KernelCall`](crate::authoring::KernelCall) for host arrays, and ordinary program interpretation of a `kernel_call`
/// replay without one, because kernel bodies admit only bounded loops. This limit is excluded from semantic identity.
pub const DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS: usize = 1_000_000;

/// Debugging choices that affect only host interpretation through [`KernelDefinition::interpret_with_options`],
/// [`KernelDefinition::interpret_with_trace`], [`KernelDefinition::interpret_interleavings`], and
/// [`KernelDefinition::interpret_random_interleavings`]. Mandatory bounds, race, and initialization validation cannot
/// be disabled. Numerical checks inspect ordinary floating-point and complex array inputs before each operation and
/// its array outputs afterward. They also inspect the elements updated by in-place additions and atomic operations,
/// including synchronous extensions. Other reference storage is never read for these checks. The checks preserve the
/// data type, rounding and accumulation of each operation. These options do not affect kernel or compiler identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelDebugOptions {
    /// Maximum logical grid size admitted before storage is allocated.
    maximum_programs: usize,

    /// Maximum operation bindings and region entries across the invocation, or [`None`] when unbounded.
    maximum_steps: Option<usize>,

    /// Rejects NaNs in the inspected values.
    nan_checks: bool,

    /// Rejects infinities in the inspected values.
    infinity_checks: bool,

    /// Optional logical grid coordinate to which trace entry collection is restricted.
    coordinate_filter: Option<Vec<usize>>,
}

impl KernelDebugOptions {
    /// Limits replay to [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`] grid points and
    /// [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`] steps. Numerical checks and trace filtering are disabled.
    #[inline]
    pub const fn new() -> Self {
        Self {
            maximum_programs: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            maximum_steps: Some(DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS),
            nan_checks: false,
            infinity_checks: false,
            coordinate_filter: None,
        }
    }

    /// Returns these options with `maximum_programs` as the maximum logical grid size admitted before qualification or
    /// storage allocation. A launch with more grid points fails with [`KernelInterpretationError::ProgramLimit`], even
    /// when qualification would not enumerate them. The default is [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`].
    #[inline]
    pub const fn with_maximum_programs(mut self, maximum_programs: usize) -> Self {
        self.maximum_programs = maximum_programs;
        self
    }

    /// Returns these options with `maximum_steps` as the maximum number of operation bindings and region entries across
    /// the invocation. Zero permits an empty grid but rejects the first body entry of a non-empty launch. The default
    /// is [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`].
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

    /// Returns these options with NaN checking enabled when `nan_checks` is `true` and disabled otherwise. Enabling the
    /// check causes interpretation to fail with [`KernelInterpretationError::NaN`] at the first inspected element that
    /// is NaN or whose real or imaginary component is NaN. Infinities are allowed unless [`Self::with_infinity_checks`]
    /// is also enabled. NaN checking is disabled by default.
    #[inline]
    pub const fn with_nan_checks(mut self, nan_checks: bool) -> Self {
        self.nan_checks = nan_checks;
        self
    }

    /// Returns these options with infinity checking enabled when `infinity_checks` is `true` and disabled otherwise.
    /// When enabled, interpretation fails with [`KernelInterpretationError::Infinity`] at the first inspected element
    /// that is positive or negative infinity or whose real or imaginary component is infinite. Infinity checking is
    /// disabled by default.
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

    /// Returns whether interpretation [rejects NaNs](Self::with_nan_checks).
    #[inline]
    pub const fn nan_checks(&self) -> bool {
        self.nan_checks
    }

    /// Returns whether interpretation [rejects infinities](Self::with_infinity_checks).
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
/// [`KernelDefinition::interpret_interleavings`], and [`KernelDefinition::interpret_random_interleavings`] record. Each
/// entry precedes the operation's effects. If reference selection fails, the trace retains the attempted binding and
/// the accesses whose views were resolved before the failure. The trace numbers storage roots in the order they first
/// appear in recorded entries, starting at zero. Accesses and pending completion tokens share these numbers across grid
/// points. Budget checks for region entries do not create operation entries.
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

    /// Sorted root numbers of the completion tokens pending at this grid point before the operation starts.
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

    /// Returns the root numbers of the completion tokens pending at this grid point before the operation starts, in
    /// ascending order. For a successful wait, [`KernelTraceAccess::root`] on the consuming access identifies the token
    /// that the wait removes from this list.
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

    /// Allocation number assigned when this root first appears in the trace.
    root: usize,

    /// Canonical transform path from this allocation to the selected elements, rendered as the [`Display`] form of each
    /// [`ArrayReferenceTransform`] prefixed with `/` (e.g., `/slice(axes=[0:2])`). An empty path selects the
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

    /// Returns the allocation number assigned when this root first appears in the trace.
    #[inline]
    pub fn root(&self) -> usize {
        self.root
    }

    /// Returns the canonical transform path from the allocation to the selected elements, rendered as the [`Display`]
    /// form of each [`ArrayReferenceTransform`] prefixed with `/` (e.g., `/slice(axes=[0:2])`). An empty path selects
    /// the complete allocation.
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
    /// Interprets this definition on host arrays after checking initialization, output coverage, and races. The inputs
    /// and outputs follow the functional signature, so [`KernelParameterAccess::WriteOnly`] parameters consume no input
    /// and [`KernelParameterAccess::ReadOnly`] parameters produce no output. A failure never publishes a partially
    /// updated array or mutates an input. After scalar prefetch specialization,
    /// [launch qualification](crate::initialization) skips enumeration for separable tilings using each grid coordinate
    /// at most once, for [mixed-radix tilings](crate::BlockMapping::has_mixed_radix_tiling) and for certain read-only
    /// and read-write parameters whose starts are affine in at most one input. For example, with unit blocks and
    /// diagonal element starts `(i, i)`, both block axes use `i`. A read-only parameter with that mapping qualifies
    /// with any `maximum_programs`, while a write-only one requires enumerating the grid, because the union of its
    /// windows must cover the output. Grid points are not capped when no parameter requires enumeration, and replay has
    /// no step limit because kernel bodies admit only bounded loops. Use [`Self::interpret_with_options`] to
    /// bound both.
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
    #[inline]
    pub fn interpret(&self, inputs: Vec<Array>, maximum_programs: usize) -> Result<Vec<Array>, ProgramError> {
        self.specialize_for_execution(inputs)?.replay(KernelExecutionOptions::new(maximum_programs))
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
    /// [`KernelDebugOptions::maximum_steps`] is [`Some`] and replay exceeds it, a [`KernelInterpretationError::NaN`]
    /// when NaN checks are enabled and an inspected value contains a NaN, and a [`KernelInterpretationError::Infinity`]
    /// when infinity checks are enabled and an inspected value contains positive or negative infinity.
    #[inline]
    pub fn interpret_with_options(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
    ) -> Result<Vec<Array>, ProgramError> {
        self.specialize_for_execution(inputs)?.replay(KernelExecutionOptions::debug(options))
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
    #[inline]
    pub fn interpret_with_trace(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        trace: &mut Vec<KernelTraceEntry>,
    ) -> Result<Vec<Array>, ProgramError> {
        trace.clear();
        self.specialize_for_execution(inputs)?.replay_with_trace(options, None, trace)
    }

    /// Validates the inputs and infers output placement before specializing away scalar prefetch inputs. The returned
    /// invocation retains any manual axis variation contributed by the prefetch inputs.
    pub(crate) fn specialize_for_execution(
        &self,
        mut inputs: Vec<Array>,
    ) -> Result<KernelInvocation<'_, Extension>, ProgramError> {
        let input_types =
            inputs.iter().map(|input| ArrayIrType::Array(input.r#type().into_owned())).collect::<Vec<_>>();

        // Construction has already checked the body interface. Only the actual input placements can vary.
        let output_types = self.operation().output_types_for(&input_types)?;
        let prefetch_count = self.operation().prefetch_types().len();
        if prefetch_count == 0 {
            return Ok(KernelInvocation { definition: Cow::Borrowed(self), inputs, output_types });
        }

        let prefetched = inputs
            .split_off(inputs.len() - prefetch_count)
            .into_iter()
            .zip(self.operation().prefetch_types())
            .map(|(array, r#type)| with_sharding_of(array, r#type))
            .collect::<Result<Vec<_>, _>>()?;

        let specialized = self.specialize_prefetch(&prefetched).map_err(ProgramError::custom)?;
        Ok(KernelInvocation { definition: Cow::Owned(specialized), inputs, output_types })
    }
}

impl KernelParameter {
    /// Resolves the valid part of the window at `coordinate` using the mapping program's dimension types.
    fn window_transform(&self, coordinate: &[usize]) -> Result<ArrayReferenceTransform, ProgramError> {
        let mapping = self.mapping();
        let inputs = mapping.window_inputs(coordinate)?;
        let dimensions = self
            .r#type()
            .static_dimensions()
            .ok_or_else(|| TypeError::invalid("kernel windows require a static full array shape"))?;
        let window = mapping.evaluate(&inputs, &dimensions).map_err(ProgramError::custom)?;
        Ok(window.valid_transform().clone())
    }
}

impl KernelCallOperation {
    /// Evaluates and validates the in-bounds [`ArrayReferenceTransform`]s and grid coordinate [`DimensionValue`]s for
    /// every grid point in `points` once, so the scheduler can replay multiple interleavings without interpreting the
    /// parameter mappings again.
    pub(crate) fn prepare_scheduled_windows(&self, points: Vec<Vec<usize>>) -> Result<ScheduledWindows, ProgramError> {
        let mut transforms = Vec::with_capacity(points.len());
        let mut coordinates = Vec::with_capacity(points.len());

        for coordinate in &points {
            let point_transforms = self
                .parameters()
                .iter()
                .map(|parameter| parameter.window_transform(coordinate))
                .collect::<Result<Vec<_>, _>>()?;

            transforms.push(point_transforms);
            coordinates.push(self.coordinate_inputs(coordinate)?);
        }

        Ok(ScheduledWindows { points, transforms, coordinates })
    }

    /// Constructs the dimension inputs that follow the parameter windows in the kernel body.
    fn coordinate_inputs(&self, coordinate: &[usize]) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        self.coordinate_types()
            .iter()
            .zip(coordinate)
            .map(|(r#type, &index)| Ok(ArrayIrValue::Dimension(DimensionValue::new(r#type.clone(), index)?)))
            .collect()
    }

    /// Starts a body with checked inputs. Scalar prefetch inputs have already been specialized away. Ordinary replay
    /// qualifies the body here and runs every grid point. Scheduled replay uses the qualification shared by all
    /// interleavings and leaves its bodies suspended, as does a body that stops at its exchange points.
    fn launch<'o, Extension>(
        &'o self,
        eager: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'o, ArrayIrValue<Array>, KernelOperation<Extension>>,
        mut inputs: impl Iterator<Item = Array>,
        options: &KernelExecutionOptions<'_>,
    ) -> Result<KernelLaunch<'o, Extension>, ProgramError>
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
        debug_assert!(self.prefetch_types().is_empty());

        // Without the other devices, a received array would silently keep its previous contents.
        if !options.exchanges && body.instructions().iter().any(|instruction| instruction.operation().is_exchange()) {
            return Err(ProgramError::UnsupportedOperation {
                message: "a kernel with exchange points requires `PeerProtocol::interpret`".to_owned(),
            });
        }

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

                let references = body
                    .validate_kernel_initialization(self, options.qualification_budget)
                    .map_err(ProgramError::custom)?;

                generated_points = points;

                (&mut generated_points, Rc::new(references))
            }
        };

        let initialization = Rc::new(RefCell::new(HashMap::new()));

        let roots = self
            .parameters()
            .iter()
            .map(|parameter| {
                // The checked functional signature supplies one input for each readable parameter.
                let array = match parameter.access() {
                    KernelParameterAccess::ReadOnly | KernelParameterAccess::ReadWrite => inputs.next().unwrap(),
                    KernelParameterAccess::WriteOnly => Array::uninitialized(parameter.r#type().into_owned())?,
                };

                // The body sees the physical parameter type. A placed input differs from it only in its sharding and
                // therefore shares its storage.
                let root = ArrayReference::new(with_sharding_of(array, parameter.r#type().as_ref())?);
                if parameter.access() == KernelParameterAccess::WriteOnly {
                    initialization.borrow_mut().insert(root.id(), InitializationMask::new(&parameter.r#type())?);
                }

                Ok(root)
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;

        // The root of a masked tile changes between grid points, but its allowed accesses do not.
        let accesses = self
            .parameters()
            .iter()
            .enumerate()
            .map(|(index, parameter)| {
                let summary = references.parameter(index).ok_or_else(|| {
                    ProgramError::MalformedProgram(format!("kernel parameter {index} has no reference summary"))
                })?;
                Ok(ParameterRootAccess::new(parameter.access(), summary))
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;

        let seen_roots = Rc::new(RefCell::new(roots.iter().map(ArrayReference::id).collect::<BTreeSet<_>>()));
        let remaining_steps = Rc::new(Cell::new(options.maximum_steps.unwrap_or(0)));
        let provenance = Rc::new(ProvenanceState::new());

        let mut bodies = Vec::new();
        for (point_index, coordinate) in points.into_iter().enumerate() {
            let mut validity = BTreeMap::new();
            let mut publications = Vec::new();
            let mut parameter_roots = BTreeMap::new();

            let mut windows = self
                .parameters()
                .iter()
                .enumerate()
                .zip(&roots)
                .map(|((parameter_index, parameter), root)| {
                    let transform = match options.scheduled {
                        Some(scheduled) => scheduled.windows.transforms[point_index][parameter_index].clone(),
                        None => parameter.window_transform(&coordinate)?,
                    };
                    let source = root.with_transform(transform)?;

                    let reference = if parameter.mapping().boundary_policy() == BoundaryPolicy::Masked {
                        let tile_type = parameter.referent_type();
                        let tile = ArrayReference::new(Array::uninitialized(tile_type.clone())?);
                        let valid_dimensions = source
                            .r#type()
                            .referent()
                            .static_dimensions()
                            .ok_or_else(|| TypeError::invalid("kernel windows require a static referent shape"))?;
                        let selected = tile.with_transform(ArrayReferenceTransform::Slice {
                            axes: valid_dimensions.iter().map(|&extent| ArraySliceAxis::new(0, extent, 1)).collect(),
                        })?;

                        // A carried write-only window holds what the previous step along its carry axis published, so
                        // every tile loads its valid elements. The root of a write-only parameter starts with the zero
                        // bytes of uninitialized storage, so the load is deterministic, and qualification admits no
                        // read of any other write-only tile before the body writes the elements it reads.
                        if parameter.access() == KernelParameterAccess::WriteOnly {
                            initialization.borrow_mut().insert(tile.id(), InitializationMask::new(tile_type)?);
                        }

                        copy_window(&source, &selected, &mut initialization.borrow_mut())?;

                        let mask_type = tile_type.clone().with_data_type(DataType::Boolean).with_layout(None);
                        let addressing = ArrayAddressing::new(mask_type.clone())?;
                        let mut index = vec![0; tile_type.rank()];
                        let mut elements = Vec::with_capacity(addressing.element_count());
                        for _ in 0..addressing.element_count() {
                            elements.push(index.iter().zip(&valid_dimensions).all(|(&index, &extent)| index < extent));
                            addressing.advance_index(&mut index);
                        }

                        validity.insert(tile.id(), ArrayReference::new(Array::from_elements(mask_type, &elements)?));

                        if parameter.access() != KernelParameterAccess::ReadOnly {
                            publications.push((selected, source));
                        }

                        tile
                    } else {
                        source
                    };

                    parameter_roots.insert(reference.id(), accesses[parameter_index]);

                    let value = ArrayIrValue::Reference(reference);
                    if value.r#type().as_ref() != &parameter.body_type() {
                        return Err(ProgramError::MalformedProgram(
                            "kernel window type differs from its declared canonical body type".to_owned(),
                        ));
                    }

                    Ok(value)
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;

            match options.scheduled {
                Some(scheduled) => windows.extend(scheduled.windows.coordinates[point_index].iter().cloned()),
                None => windows.extend(self.coordinate_inputs(&coordinate)?),
            }

            seen_roots.borrow_mut().extend(parameter_roots.keys().copied());
            let context = KernelContext {
                eager: *eager,
                state: Rc::new(KernelContextState {
                    validity,
                    parameter_roots,
                    seen_roots: seen_roots.clone(),
                    initialization: initialization.clone(),
                    references: references.clone(),
                    instruction: Cell::new(None),
                    region_scope: Cell::new(0),
                    next_region_scope: Cell::new(0),
                    region_allocations: RefCell::new(Vec::new()),
                    coordinate,
                    scheduled: options.scheduled.is_some(),
                    exchanges: options.exchanges,
                    maximum_steps: options.maximum_steps,
                    remaining_steps: remaining_steps.clone(),
                    nan_checks: options.nan_checks,
                    infinity_checks: options.infinity_checks,
                    provenance: provenance.clone(),
                    pending_copies: RefCell::new(BTreeMap::new()),
                    trace: options.trace.clone(),
                }),
            };

            if options.scheduled.is_some() || options.exchanges {
                let interpreter = Some(RegionInterpreter::new(context.clone(), body, windows)?);
                bodies.push(SuspendedBody { context, position: 0, interpreter, publications });
                continue;
            }

            context.charge_step(self.name())?;
            context.replay_region(body, windows, true)?;
            context.validate_no_pending_copies(None)?;
            context.publish_windows(publications)?;
        }

        Ok(KernelLaunch { operation: self, body, roots, bodies })
    }
}

/// One grid point stopped between two instructions of its body.
struct SuspendedBody<'o, Extension: KernelExtension>
where
    KernelContext<Extension>: Context<Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
{
    /// Owner of the allocation records. A failed step consumes the interpreter, but cleanup still needs these records.
    context: KernelContext<Extension>,

    /// Index of the next instruction.
    position: usize,

    /// Values of the instructions that ran so far, or [`None`] once the body finished or failed.
    interpreter: Option<RegionInterpreter<'o, KernelContext<Extension>>>,

    /// Private tiles and the parameter windows that receive them after the last instruction.
    publications: Vec<(ArrayReference<Array>, ArrayReference<Array>)>,
}

/// Parameter storage of one launch and the bodies that still have instructions to run.
pub(crate) struct KernelLaunch<'o, Extension: KernelExtension>
where
    KernelContext<Extension>: Context<Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
{
    /// Call that declares the parameters.
    operation: &'o KernelCallOperation,

    /// Instructions shared by all bodies.
    body: RegionRef<'o, ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// One storage root per parameter in declaration order.
    roots: Vec<ArrayReference<Array>>,

    /// Suspended grid points in row-major order. The list is empty when the launch already ran every body.
    bodies: Vec<SuspendedBody<'o, Extension>>,
}

impl<'o, Extension> KernelLaunch<'o, Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Returns the storage of the outputs in the order of [`Self::finish`]. A peer protocol reads and writes it while
    /// the body is suspended.
    pub(crate) fn outputs(&self) -> impl Iterator<Item = &ArrayReference<Array>> {
        self.operation
            .parameters()
            .iter()
            .zip(&self.roots)
            .filter(|(parameter, _)| parameter.access() != KernelParameterAccess::ReadOnly)
            .map(|(_, root)| root)
    }

    /// Runs the instructions selected by `order`, which lists the grid point of each step.
    fn interleave(&mut self, order: &[usize]) -> Result<(), ProgramError> {
        self.release_on_error(|launch| {
            // The scheduler emits each instruction occurrence once, in program order within a point.
            for &program in order {
                launch.step(program)?;
                if launch.bodies[program].position == launch.body.instructions().len() {
                    launch.finish_body(program)?;
                }
            }

            // Empty bodies have no instruction occurrences, but entering each body still costs a step.
            for program in 0..launch.bodies.len() {
                if launch.bodies[program].interpreter.is_some() {
                    launch.finish_body(program)?;
                }
            }

            Ok(())
        })
    }

    /// Runs the only body up to and including its next exchange point, or to its end after the last one. The group then
    /// stores the received arrays before the next call, so the instruction itself has nothing left to do.
    pub(crate) fn resume(&mut self) -> Result<(), ProgramError> {
        self.release_on_error(|launch| {
            let instructions = launch.body.instructions();
            while let Some(instruction) = instructions.get(launch.bodies[0].position) {
                launch.step(0)?;
                if instruction.operation().is_exchange() {
                    return Ok(());
                }
            }
            launch.finish_body(0)
        })
    }

    /// Returns the completed outputs with the placement of `output_types`.
    pub(crate) fn finish(self, output_types: &[ArrayIrType]) -> Result<Vec<Array>, ProgramError> {
        self.outputs()
            .zip(output_types)
            .map(|(root, r#type)| with_sharding_of(root.freeze()?, <&ArrayType>::try_from(r#type)?))
            .collect()
    }

    /// Runs one instruction of one body.
    fn step(&mut self, program: usize) -> Result<(), ProgramError> {
        let SuspendedBody { context, position, interpreter, .. } = &mut self.bodies[program];
        if *position == 0 {
            context.charge_step(self.operation.name())?;
        }

        context.state.instruction.set(Some(InstructionId::new(self.body.id(), *position)));
        *interpreter = Some(interpreter.take().unwrap().step()?);
        *position += 1;
        Ok(())
    }

    /// Checks one body after its last instruction and publishes its private tiles.
    fn finish_body(&mut self, program: usize) -> Result<(), ProgramError> {
        let SuspendedBody { context, position, interpreter, publications } = &mut self.bodies[program];
        if *position == 0 {
            context.charge_step(self.operation.name())?;
        }

        context.validate_no_pending_copies(None)?;
        interpreter.take().unwrap().finish()?;
        context.release_region_allocations(0, None)?;
        context.publish_windows(std::mem::take(publications))
    }

    /// Releases every surviving handle if `run` fails, preserving the first error even if cleanup also fails.
    fn release_on_error(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError> {
        let result = run(self);
        if result.is_err() {
            for body in &self.bodies {
                let _ = body.context.release_region_allocations(0, None);
            }
        }
        result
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
        let output_types = self.infer_output_types(
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
            &driver.region_interfaces(),
        )?;

        let arrays = inputs.iter().map(|value| {
            let ArrayIrValue::Array(array) = value else {
                unreachable!("the validated outer signature contains only arrays");
            };
            array.clone()
        });

        if !self.prefetch_types().is_empty() {
            let definition = KernelDefinition::<Extension>::new(self.clone(), driver.region(0)?.to_program())
                .map_err(ProgramError::custom)?;
            return definition
                .interpret(arrays.collect(), DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS)
                .map(|outputs| outputs.into_iter().map(ArrayIrValue::Array).collect());
        }

        // The body of a staged call is replayed in the simplified form that a definition of it holds, so the
        // interpretation of a program does not depend on whether that program was simplified first.
        let body = driver.region(0)?.to_program().into_simplified()?;
        let options = KernelExecutionOptions::new(DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS);
        let outputs = self.launch(context, body.entry_region_ref(), arrays, &options)?.finish(&output_types)?;
        Ok(outputs.into_iter().map(ArrayIrValue::Array).collect())
    }
}

/// A [`KernelDefinition`] with its scalar prefetch inputs specialized and its original call signature checked once.
/// Interleavings share these inputs and output types. Each replay allocates fresh parameter roots.
pub(crate) struct KernelInvocation<'o, Extension: KernelExtension> {
    /// Definition whose body and mappings take only ordinary inputs and grid coordinates.
    definition: Cow<'o, KernelDefinition<Extension>>,

    /// Ordinary inputs in functional signature order.
    inputs: Vec<Array>,

    /// Output types inferred before specialization, including manual variation from scalar prefetch inputs.
    output_types: Vec<ArrayIrType>,
}

impl<Extension> KernelInvocation<'_, Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Returns the definition after specializing all scalar prefetch inputs.
    #[inline]
    pub(crate) fn definition(&self) -> &KernelDefinition<Extension> {
        &self.definition
    }

    /// Returns the types of the completed outputs, including their placement.
    #[inline]
    pub(crate) fn output_types(&self) -> &[ArrayIrType] {
        &self.output_types
    }

    /// Starts the body without running it so that a peer protocol can run its steps at each exchange point.
    /// Qualification is subject to the supplied budget.
    pub(crate) fn suspend(&self, qualification_budget: usize) -> Result<KernelLaunch<'_, Extension>, ProgramError> {
        self.launch(&KernelExecutionOptions { exchanges: true, ..KernelExecutionOptions::new(qualification_budget) })
    }

    /// Replays this invocation under the supplied qualification and execution limits.
    fn replay(&self, options: KernelExecutionOptions<'_>) -> Result<Vec<Array>, ProgramError> {
        let mut launch = self.launch(&options)?;
        if let Some(scheduled) = options.scheduled {
            launch.interleave(scheduled.order)?;
        }
        launch.finish(&self.output_types)
    }

    /// Binds the inputs of this invocation to fresh parameter storage.
    fn launch(&self, options: &KernelExecutionOptions<'_>) -> Result<KernelLaunch<'_, Extension>, ProgramError> {
        self.definition.operation().launch(
            &EagerContext::new(),
            self.definition.body().entry_region_ref(),
            self.inputs.iter().cloned(),
            options,
        )
    }

    /// Records attempted bindings even when replay fails. Only the scheduler supplies a [`ScheduledReplay`], after
    /// checking the flat body and preparing all windows for the selected interleavings.
    pub(crate) fn replay_with_trace(
        &self,
        options: &KernelDebugOptions,
        scheduled: Option<ScheduledReplay<'_>>,
        trace: &mut Vec<KernelTraceEntry>,
    ) -> Result<Vec<Array>, ProgramError> {
        let state = Rc::new(RefCell::new(KernelTraceState {
            coordinate_filter: options.coordinate_filter.clone(),
            ..Default::default()
        }));
        let result = self.replay(KernelExecutionOptions {
            trace: Some(state.clone()),
            scheduled,
            ..KernelExecutionOptions::debug(options)
        });
        *trace = std::mem::take(&mut state.borrow_mut().entries);
        result
    }
}

/// Precomputed in-bounds parameter window transforms and body coordinate inputs for every grid point of a launch,
/// shared across all interleavings explored by [`KernelDefinition::interpret_interleavings`] and
/// [`KernelDefinition::interpret_random_interleavings`].
pub(crate) struct ScheduledWindows {
    /// Logical grid point coordinates in row-major order.
    points: Vec<Vec<usize>>,

    /// Validated parameter window transforms per grid point, in parameter declaration order.
    transforms: Vec<Vec<ArrayReferenceTransform>>,

    /// Checked dimension values passed after parameter references per grid point.
    coordinates: Vec<Vec<ArrayIrValue<Array>>>,
}

/// One interleaving selected by the [scheduler](crate::scheduling), together with the validated reference summary and
/// precomputed parameter windows shared by all interleavings of the same launch.
#[derive(Copy, Clone)]
pub(crate) struct ScheduledReplay<'o> {
    /// The sequence of row-major grid point indices returned by [`crate::KernelInterleaving::order`]. Each index
    /// selects the grid point that executes its next body instruction.
    order: &'o [usize],

    /// Validated reference summary shared across all explored interleavings.
    references: &'o Rc<KernelReferenceSummary>,

    /// Precomputed parameter window transforms and grid coordinate inputs for each grid point.
    windows: &'o ScheduledWindows,
}

impl<'o> ScheduledReplay<'o> {
    /// Creates a [`ScheduledReplay`] borrowing `order`, `references`, and `windows`.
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
    /// Qualification budget passed to [`RegionRefKernelInitializationExtension::validate_kernel_initialization`] when
    /// `scheduled` is [`None`].
    qualification_budget: usize,

    /// Optional hard cap on total grid points enforced before qualification with
    /// [`KernelInterpretationError::ProgramLimit`].
    maximum_programs: Option<usize>,

    /// Optional cap on operation bindings and region entries across the invocation.
    maximum_steps: Option<usize>,

    /// Whether NaN checking is enabled for ordinary values and in-place accumulations.
    nan_checks: bool,

    /// Whether infinity checking is enabled for ordinary values and in-place accumulations.
    infinity_checks: bool,

    /// Optional trace collector shared across all grid points and nested regions of the invocation.
    trace: Option<Rc<RefCell<KernelTraceState>>>,

    /// The interleaving and shared launch data supplied by the scheduler. With [`None`], grid points run one at a time.
    scheduled: Option<ScheduledReplay<'o>>,

    /// Whether the caller resumes the body after each exchange point. Any other replay rejects such a body.
    exchanges: bool,
}

impl KernelExecutionOptions<'_> {
    /// Configures ordinary replay. Only qualification is subject to the supplied budget.
    fn new(qualification_budget: usize) -> Self {
        Self {
            qualification_budget,
            maximum_programs: None,
            maximum_steps: None,
            nan_checks: false,
            infinity_checks: false,
            trace: None,
            scheduled: None,
            exchanges: false,
        }
    }

    /// Debug replay also caps the logical grid size, even when qualification can avoid enumerating it.
    fn debug(options: &KernelDebugOptions) -> Self {
        Self {
            maximum_programs: Some(options.maximum_programs),
            maximum_steps: options.maximum_steps,
            nan_checks: options.nan_checks,
            infinity_checks: options.infinity_checks,
            ..Self::new(options.maximum_programs)
        }
    }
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

/// Host replay context for one logical grid point. The interpreter creates this context only after the entire kernel
/// body passes initialization qualification. Portable operations use their ordinary eager rules, and [`KernelDriver`]
/// routes nested regions and operations bound by those rules through the same context.
#[derive(Clone)]
pub(crate) struct KernelContext<Extension: KernelExtension> {
    /// Canonical eager arithmetic and reference semantics.
    eager: EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Shared configuration and mutable replay state for this logical grid point.
    state: Rc<KernelContextState>,
}

impl<Extension: KernelExtension> KernelContext<Extension> {
    /// Charges one bounded replay step before any instruction or region entry can perform effects, and fails with a
    /// [`KernelInterpretationError::StepLimit`] when the invocation has no steps left.
    fn charge_step(&self, operation: &'static str) -> Result<(), ProgramError> {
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

    /// Applies the enabled NaN and infinity checks to the floating-point and complex arrays in `values`. When
    /// `active_mask` is supplied, only elements whose mask entry is `true` participate in the checks.
    fn validate_numerics(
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

            // Promotion drops incompatible byte strides. Decode in logical order so indices agree with the mask.
            let (real, complex) = if data_type.is_complex() {
                (Vec::new(), array.promoted_to(DataType::C128)?.elements::<Complex<f64>>()?)
            } else {
                (array.promoted_to(DataType::F64)?.elements::<f64>()?, Vec::new())
            };

            for (element, scalar) in real.into_iter().map(Complex::from).chain(complex).enumerate() {
                if active_mask.is_some_and(|mask| !mask[element]) {
                    continue;
                }

                if self.state.nan_checks && (scalar.re.is_nan() || scalar.im.is_nan()) {
                    return Err(ProgramError::custom(KernelInterpretationError::NaN {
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

        Ok(())
    }

    /// In-place accumulations return no array to inspect. Read only the selected view, and only for active updates
    /// when a numerical check is enabled.
    fn validate_accumulation(
        &self,
        operation: &'static str,
        reference: &ArrayReference<Array>,
        mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        if (self.state.nan_checks || self.state.infinity_checks) && mask.is_none_or(|mask| mask.contains(&true)) {
            self.validate_numerics(operation, "output", &[ArrayIrValue::Array(reference.read()?)], mask)?;
        }
        Ok(())
    }

    /// Resolves the views used for tracing, initialization and outstanding reservations. A failed binding still traces
    /// the selections resolved before the error. Interpretation receives the original inputs so that the operation
    /// applies its transforms or slice exactly once. A slice is rejected unless its access is untransformed,
    /// synchronous or asynchronous, and selects from a whole local physical allocation.
    fn select_references(
        &self,
        operation: &KernelOperation<Extension>,
        inputs: &[ArrayIrValue<Array>],
        selected: &mut BTreeMap<usize, ArrayReference<Array>>,
    ) -> Result<(), ProgramError> {
        let descriptors = validated_reference_access_descriptors(operation, inputs.len())?;
        for (input_index, descriptor) in descriptors.iter().enumerate() {
            let slice = if let KernelOperation::Extension(extension) = operation
                && let Some(slice) = extension.reference_slice(input_index)
            {
                if !matches!(
                    extension.memory_semantics()?,
                    KernelExtensionMemorySemantics::Synchronous | KernelExtensionMemorySemantics::Asynchronous { .. },
                ) || descriptor.as_ref().is_none_or(|access| !access.transforms().is_empty())
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{}` slice at input {} requires an untransformed synchronous or asynchronous access",
                        operation.name(),
                        input_index,
                    )));
                }

                // A slice index must be an ordinary input, never a binding of another access's transforms.
                Some((slice, &inputs[..extension.base_input_count()]))
            } else {
                None
            };

            let Some(descriptor) = descriptor else { continue };
            let ArrayIrValue::Reference(reference) = &inputs[input_index] else {
                return Err(TypeError::invalid(format!(
                    "`{}` input {} must be an array reference",
                    operation.name(),
                    input_index,
                ))
                .into());
            };

            let reference = if let Some((slice, base_inputs)) = slice {
                if !reference.is_storage_root()
                    || matches!(reference.r#type().referent().data_type(), DataType::Token | DataType::Zero)
                    || !self.state.region_allocations.borrow().iter().any(|(_, root, _)| root.id() == reference.id())
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{}` slice at input {} requires a whole local physical allocation",
                        operation.name(),
                        input_index,
                    )));
                }

                slice.select(reference, base_inputs)?
            } else {
                reference.with_transforms(descriptor.transforms(), &inputs[descriptor.bindings()])?
            };

            selected.insert(input_index, reference);
        }

        Ok(())
    }

    /// Validates that none of the reference accesses in `effects` consume a kernel parameter reference or violate the
    /// [`ParameterRootAccess`] allowance of a read-only, statically unmutated, or statically atomic-only kernel
    /// parameter reference.
    fn validate_parameter_accesses(
        &self,
        effects: &Effects,
        reported_name: &'static str,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
    ) -> Result<(), ProgramError> {
        for (input_index, mode) in effects.reference_accesses() {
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

    /// Enforces the scheduled interpreter's scalar atomic restriction, including operations bound by rules. An
    /// asynchronous extension cannot defer an access to a parameter qualified for atomic updates only.
    fn validate_scheduled_accesses(
        &self,
        effects: &Effects,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        asynchronous: bool,
    ) -> Result<(), ProgramError> {
        if !self.state.scheduled {
            return Ok(());
        }

        for (input_index, mode) in effects.reference_accesses() {
            let reference = &selected_references[&input_index];
            if asynchronous && self.state.parameter_roots.get(&reference.id()) == Some(&ParameterRootAccess::AtomicOnly)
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

        Ok(())
    }

    /// Checks the selected inputs that an unmasked operation reads or consumes before invoking its rule.
    fn validate_unmasked_inputs(
        &self,
        effects: &Effects,
        reported_name: &'static str,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        read_condition: Option<bool>,
    ) -> Result<(), ProgramError> {
        for (input_index, mode) in effects.reference_accesses() {
            let reference = &selected_references[&input_index];
            if mode.is_consuming() {
                self.validate_consumption_scope(reported_name, reference.id())?;
            }

            if !writes_only(mode, read_condition) {
                self.validate_initialized(reported_name, reference, None)?;
            }
        }
        Ok(())
    }

    /// Validates that no unmasked reading or read-modify-write access in `effects` touches invalid padding elements of
    /// a masked parameter tile. Pure writes may fill private padding because only valid coordinates are published.
    fn validate_unmasked_window_accesses(
        &self,
        effects: &Effects,
        reported_name: &'static str,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        read_condition: Option<bool>,
    ) -> Result<(), ProgramError> {
        for (input_index, mode) in effects.reference_accesses() {
            if !writes_only(mode, read_condition)
                && let Some(reference) = selected_references.get(&input_index)
                && let Some(validity) = self.window_validity(reference)?
                && validity.elements::<bool>()?.iter().any(|valid| !valid)
            {
                return Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess { operation: reported_name }));
            }
        }
        Ok(())
    }

    /// Checks the allocation scope for dynamically bound operations, which can enter regions that were absent during
    /// static reference analysis. A nested region can borrow its parent's storage but cannot consume it.
    fn validate_consumption_scope(&self, operation: &'static str, id: ReferenceId) -> Result<(), ProgramError> {
        let scope = self.state.region_scope.get();

        // Suspended bodies run directly at scope zero. Like a region entered through `replay_region`, they own only
        // their local allocations, even when a rule supplies a previously unseen handle.
        if (scope != 0 || self.state.scheduled || self.state.exchanges)
            && !self
                .state
                .region_allocations
                .borrow()
                .iter()
                .any(|(owner, root, _)| *owner == scope && root.id() == id)
        {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation}` cannot consume a reference allocated in an enclosing region",
            )));
        }

        Ok(())
    }

    /// Copies the valid elements of each private tile back to its parameter window and retires the tile.
    fn publish_windows(
        &self,
        publications: Vec<(ArrayReference<Array>, ArrayReference<Array>)>,
    ) -> Result<(), ProgramError> {
        let mut initialization = self.state.initialization.borrow_mut();
        for (source, destination) in publications {
            copy_window(&source, &destination, &mut initialization)?;
            initialization.remove(&source.id());
        }
        Ok(())
    }

    /// Registers `id` as an initially uninitialized storage root with logical shape taken from `referent`.
    fn register_uninitialized(&self, id: ReferenceId, referent: &ArrayType) -> Result<(), ProgramError> {
        self.state.initialization.borrow_mut().insert(id, InitializationMask::new(referent)?);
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
        let initialization = self.state.initialization.borrow();
        let Some(mask) = initialization.get(&reference.id()) else {
            return Ok(());
        };

        let axes = reference.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
        let mut offset = 0;

        for range in mask.addressing.logical_element_ranges(&axes)? {
            let initialized = &mask.initialized[range];
            let valid = match active_mask {
                Some(active) => initialized.iter().zip(&active[offset..]).all(|(&ready, &active)| ready || !active),
                None => !initialized.contains(&false),
            };

            if !valid {
                return Err(ProgramError::custom(KernelInterpretationError::UninitializedRead { operation }));
            }

            offset += initialized.len();
        }

        Ok(())
    }

    /// Marks the active elements written through `reference` when its root tracks initialization.
    fn mark_initialized(
        &self,
        reference: &ArrayReference<Array>,
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        if let Some(mask) = self.state.initialization.borrow_mut().get_mut(&reference.id()) {
            let axes = reference.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
            mask.mark_initialized(&axes, active_mask)?;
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

    /// Validates that none of the reference inputs touch a pending completion token, except at
    /// `completion_input_index`, and none of its reference accesses conflict with any active source or destination
    /// reservation in `pending_copies`.
    fn validate_reservations(
        &self,
        effects: &Effects,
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

        for (input_index, mode) in effects.reference_accesses() {
            if completion_input_index == Some(input_index) {
                continue;
            }

            let Some(reference) = selected_references.get(&input_index) else {
                continue;
            };

            let access_axes = reference.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
            for (&token, pending) in pending_copies.iter() {
                for (reserved_id, reserved_axes, reserved_mode) in &pending.reservations {
                    if *reserved_id != reference.id() {
                        continue;
                    }

                    let conflicts = if mode.is_consuming() {
                        true
                    } else if (*reserved_mode == ReferenceAccessMode::Read && mode == ReferenceAccessMode::Read)
                        || !slice_axes_overlap(&access_axes, reserved_axes)
                    {
                        false
                    } else if let Some(mask) = active_mask {
                        // Both slices are in root coordinates. Indexed axes have extent one, so inserting them
                        // preserves the mask's row-major order. Decode only active elements.
                        mask.iter().enumerate().any(|(mut offset, &active)| {
                            active
                                && access_axes.iter().zip(reserved_axes).rev().all(|(access, reserved)| {
                                    let coordinate = access.start() + offset % access.size();
                                    offset /= access.size();
                                    (reserved.start()..reserved.start() + reserved.size()).contains(&coordinate)
                                })
                        })
                    } else {
                        true
                    };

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

    /// Checks that `token` is a live root token issued in the active region and that its producer accepts the requested
    /// commit or wait. A portable wait has no extension protocol.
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

        validate_live_reference(token, token)
    }

    /// Checks the copies started in one region, or all outstanding copies at the end of a grid point.
    fn validate_no_pending_copies(&self, scope: Option<usize>) -> Result<(), ProgramError> {
        let pending = self.state.pending_copies.borrow();
        let count = match scope {
            Some(scope) => pending.values().filter(|copy| copy.region_scope == scope).count(),
            None => pending.len(),
        };

        if count != 0 {
            return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                count,
                coordinate: self.state.coordinate.clone(),
            }));
        }
        Ok(())
    }
}

impl<Extension> KernelContext<Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Executes `operation` against `inputs` and `regions` after tracing, step charging, view resolution, and input
    /// numerical checks have succeeded, reporting diagnostics under `reported_name`. `verified_regions` records whether
    /// `regions` belong to the verified body of this invocation rather than a program built by a rule.
    fn execute(
        &self,
        operation: &KernelOperation<Extension>,
        reported_name: &'static str,
        regions: &AttachedRegions<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[ArrayIrValue<Array>],
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        verified_regions: bool,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        for input in inputs {
            if let ArrayIrValue::Reference(reference) = input {
                self.state.seen_roots.borrow_mut().insert(reference.id());
            }
        }

        operation.validate_region_interfaces(&regions.region_interfaces())?;

        // Portable rules check their own input types. Collect them only for operations that need kernel-specific
        // validation before calling the rule.
        let input_types = inputs.iter().map(|input| input.r#type().into_owned());
        let effects = operation.effects();
        let driver = KernelDriver { context: self, regions, operation: reported_name, verified: verified_regions };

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

                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(&effects, reported_name, selected_references, None)?;
                self.validate_scheduled_accesses(&effects, selected_references, false)?;
                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;
                self.validate_unmasked_inputs(&effects, reported_name, selected_references, None)?;

                let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                for output in &outputs {
                    if let ArrayIrValue::Reference(reference) = output {
                        self.state.seen_roots.borrow_mut().insert(reference.id());
                        if matches!(portable, ArrayIrOperation::ReferenceNew(_)) {
                            let root = reference.downgrade().unwrap();
                            self.state.region_allocations.borrow_mut().push((
                                self.state.region_scope.get(),
                                root,
                                true,
                            ));
                        }
                    }
                }

                for (input_index, mode) in effects.reference_accesses() {
                    let reference = &selected_references[&input_index];
                    if mode.is_consuming() {
                        self.retire_allocation(reference.id());
                    } else if mode != ReferenceAccessMode::Read {
                        self.mark_initialized(reference, None)?;
                    }
                }

                if matches!(
                    portable,
                    ArrayIrOperation::ReferenceAddUpdate(_) | ArrayIrOperation::ReferenceAtomicAddUpdate(_),
                ) {
                    self.validate_accumulation(reported_name, &selected_references[&0], None)?;
                }

                Ok(outputs)
            }
            KernelOperation::Call(_) | KernelOperation::Composite(_) | KernelOperation::CompositeTranspose(_) => {
                Err(ProgramError::UnsupportedOperation {
                    message: format!("kernel interpretation does not support `{reported_name}` inside a kernel body"),
                })
            }
            KernelOperation::Scratch(scratch) => {
                scratch.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;

                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;

                let storage = Array::uninitialized(scratch.referent().clone())?;
                let reference = ArrayReference::new(storage);
                let weak = reference.downgrade().unwrap();

                self.state.seen_roots.borrow_mut().insert(reference.id());
                self.register_uninitialized(reference.id(), scratch.referent())?;
                self.state.region_allocations.borrow_mut().push((self.state.region_scope.get(), weak, true));

                Ok(vec![ArrayIrValue::Reference(reference)])
            }
            KernelOperation::TileLoad(tile_load) => {
                tile_load.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;

                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(&effects, reported_name, selected_references, None)?;
                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;

                let source = &selected_references[&0];
                let axes = tile_axes(source, inputs, tile_load.block_shape(), tile_load.boundary_policy())?;
                let clipped = source.with_transform(ArrayReferenceTransform::Slice { axes })?;
                self.validate_initialized(reported_name, &clipped, None)?;

                operation.interpret(&self.eager, &driver, inputs)
            }
            KernelOperation::TileStore(tile_store) => {
                tile_store.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;

                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;

                let destination = &selected_references[&0];
                let axes = tile_axes(destination, inputs, tile_store.block_shape(), tile_store.boundary_policy())?;
                if axes.iter().any(|axis| axis.size() == 0) {
                    let ArrayIrValue::Reference(destination_base) = &inputs[0] else { unreachable!() };
                    validate_live_reference(destination_base, destination)?;
                    return Ok(vec![]);
                }

                let clipped = destination.with_transform(ArrayReferenceTransform::Slice { axes })?;
                let ArrayIrValue::Array(tile) = &inputs[tile_store.block_shape().len() + 1] else { unreachable!() };
                if tile_store.is_atomic() {
                    if self.state.scheduled
                        && clipped.r#type().referent().element_count()?.is_none_or(|count| count > 1)
                    {
                        return Err(ProgramError::custom(KernelSchedulingError::Unsupported {
                            reason: "non-scalar atomic updates",
                        }));
                    }

                    let validity = self.window_validity(&clipped)?.map(|mask| mask.elements::<bool>()).transpose()?;
                    let mask = validity.as_deref();

                    self.validate_initialized(reported_name, &clipped, mask)?;

                    tile_store.store(&clipped, tile, mask)?;

                    self.validate_accumulation(reported_name, &clipped, mask)?;
                } else {
                    tile_store.store(&clipped, tile, None)?;
                    self.mark_initialized(&clipped, None)?;
                }

                Ok(vec![])
            }
            KernelOperation::AsyncCopy(_) => {
                operation.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;

                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                self.validate_unmasked_window_accesses(&effects, reported_name, selected_references, None)?;
                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;

                let source = &selected_references[&0];
                let destination = &selected_references[&1];
                let ArrayIrValue::Reference(destination_base) = &inputs[1] else { unreachable!() };
                let source_axes = source.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
                let destination_axes =
                    destination.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
                let reservations = vec![
                    (source.id(), source_axes, ReferenceAccessMode::Read),
                    (destination.id(), destination_axes, ReferenceAccessMode::Write),
                ];

                if reservations_overlap(&reservations) {
                    return Err(ProgramError::custom(KernelInterpretationError::OverlappingCopy {
                        operation: reported_name,
                    }));
                }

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
                operation.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;

                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                self.validate_reservations(&effects, reported_name, inputs, selected_references, Some(0), None)?;

                let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };

                self.validate_completion(reported_name, token, None, false)?;

                let pending = self.state.pending_copies.borrow_mut().remove(&token.id()).ok_or_else(|| {
                    ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() })
                })?;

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
                operation.infer_output_types(&input_types.collect::<Vec<_>>(), &regions.region_interfaces())?;
                self.validate_parameter_accesses(&effects, reported_name, selected_references)?;
                let reference = &selected_references[&0];
                self.validate_scheduled_accesses(&effects, selected_references, false)?;

                let mask_index = if matches!(operation, KernelOperation::MaskedLoad(_)) { 1 } else { 2 };
                let ArrayIrValue::Array(mask) = &inputs[mask_index] else { unreachable!() };
                let mut effective_mask = mask.elements::<bool>()?;
                let mut mask_changed = false;
                if let Some(validity) = self.window_validity(reference)? {
                    for (requested, valid) in effective_mask.iter_mut().zip(validity.elements::<bool>()?) {
                        if *requested && !valid {
                            *requested = false;
                            mask_changed = true;
                        }
                    }
                }

                // Reuse the original inputs when the requested mask already excludes all padding.
                let mut adjusted_inputs = Cow::Borrowed(inputs);
                if mask_changed {
                    adjusted_inputs.to_mut()[mask_index] =
                        ArrayIrValue::Array(Array::from_elements(mask.r#type().into_owned(), &effective_mask)?);
                }

                self.validate_reservations(
                    &effects,
                    reported_name,
                    inputs,
                    selected_references,
                    None,
                    Some(&effective_mask),
                )?;

                if !matches!(operation, KernelOperation::MaskedStore(_)) {
                    self.validate_initialized(reported_name, reference, Some(&effective_mask))?;
                }

                let outputs = operation.interpret(&self.eager, &driver, &adjusted_inputs)?;

                if !matches!(operation, KernelOperation::MaskedLoad(_)) {
                    self.mark_initialized(reference, Some(&effective_mask))?;
                }

                if matches!(operation, KernelOperation::MaskedAtomicAddUpdate(_)) {
                    self.validate_accumulation(reported_name, reference, Some(&effective_mask))?;
                }

                Ok(outputs)
            }
            KernelOperation::WindowMask(window_mask) => {
                // The mask is the recorded validity of the tile that the reference views, restricted to that view, and
                // every element of a live reference without recorded validity is valid.
                self.validate_reservations(&effects, reported_name, inputs, selected_references, None, None)?;

                let output_types = window_mask.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;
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
            KernelOperation::Extension(extension) => self.execute_extension(
                extension,
                &driver,
                inputs,
                &input_types.collect::<Vec<_>>(),
                &effects,
                selected_references,
            ),
        }
    }

    /// Runs an extension rule under its declared memory semantics. A rule can bind operations dynamically, so replay
    /// checks its declarations and live handles even when the enclosing body passed qualification.
    fn execute_extension(
        &self,
        extension: &Extension,
        driver: &KernelDriver<'_, Extension>,
        inputs: &[ArrayIrValue<Array>],
        input_types: &[ArrayIrType],
        effects: &Effects,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let reported_name = driver.operation;
        if driver.region_count() != 0 {
            return Err(ProgramError::MalformedProgram(format!(
                "extension `{reported_name}` cannot carry nested regions inside a kernel body",
            )));
        }

        let expected_output_types = extension.infer_output_types(input_types, &[])?;
        let semantics = extension.memory_semantics()?;
        let read_condition = if let Some(index) = extension.read_condition_input() {
            if index >= extension.base_input_count()
                || !matches!(
                    input_types.get(index),
                    Some(ArrayIrType::Array(array)) if array.rank() == 0 && array.data_type() == DataType::Boolean,
                )
            {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{reported_name}` read condition must be a scalar Boolean input",
                )));
            }

            Some(inputs[index].concretize()?)
        } else {
            None
        };

        // Check the declared memory semantics against the reference effects, aliases, and inferred types.
        let mut allocations = effects.allocation_output_indices();
        let mut accesses = effects.reference_accesses();
        let mut aliases = expected_output_types.iter().enumerate().filter_map(|(index, output)| {
            extension.reference_output_identity_input(index).map(|input_index| (index, output, input_index))
        });

        match semantics {
            KernelExtensionMemorySemantics::Synchronous | KernelExtensionMemorySemantics::Exchange => {
                if allocations.next().is_some() || accesses.any(|(_, mode)| mode.is_consuming()) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` cannot allocate or consume references with synchronous memory \
                         semantics",
                    )));
                }

                for (output_index, output_type, input_index) in aliases {
                    let (ArrayIrType::Reference(output), Some(ArrayIrType::Reference(input))) =
                        (output_type, input_types.get(input_index))
                    else {
                        return Err(ProgramError::MalformedProgram(format!(
                            "extension `{reported_name}` reference alias output {output_index} and input {input_index} \
                             must both be array references",
                        )));
                    };

                    let output = output.referent();
                    let input = input.referent();
                    if output.data_type() == DataType::Token || input.data_type() == DataType::Token {
                        return Err(ProgramError::MalformedProgram(format!(
                            "extension `{reported_name}` cannot alias token references with synchronous memory \
                             semantics",
                        )));
                    }

                    if output.data_type() == DataType::Zero || input.data_type() == DataType::Zero {
                        return Err(ProgramError::MalformedProgram(format!(
                            "extension `{reported_name}` cannot alias zero references with synchronous memory \
                             semantics",
                        )));
                    }

                    if output.shape() != input.shape() {
                        return Err(ProgramError::MalformedProgram(format!(
                            "extension `{reported_name}` reference alias output {output_index} and input {input_index} \
                             must have matching referent shapes",
                        )));
                    }
                }
            }
            KernelExtensionMemorySemantics::Allocation { output_index } => {
                if !allocations.eq([output_index]) || accesses.next().is_some() || aliases.next().is_some() {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` allocation must declare only its allocated output with no \
                         accesses or aliases",
                    )));
                }

                let Some(ArrayIrType::Reference(reference)) = expected_output_types.get(output_index) else {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` allocation output {output_index} must be an array reference",
                    )));
                };

                if matches!(reference.referent().data_type(), DataType::Token | DataType::Zero)
                    || ArrayAddressing::new(reference.referent().clone()).is_err()
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` allocation output {output_index} requires a physical addressable \
                         array referent",
                    )));
                }
            }
            KernelExtensionMemorySemantics::Asynchronous { completion_output_index, .. } => {
                if !allocations.eq([completion_output_index])
                    || accesses.any(|(_, mode)| mode.is_consuming())
                    || aliases.next().is_some()
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` asynchronous operation must allocate only its completion output \
                         without consuming or aliasing references",
                    )));
                }

                if !matches!(
                    expected_output_types.get(completion_output_index),
                    Some(ArrayIrType::Reference(reference))
                        if reference.referent() == &ArrayType::scalar(DataType::Token),
                ) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` completion output {completion_output_index} must be a scalar \
                         token reference",
                    )));
                }
            }
            KernelExtensionMemorySemantics::Commit { completion_input_index, .. } => {
                if allocations.next().is_some()
                    || !accesses.eq([(completion_input_index, ReferenceAccessMode::Read)])
                    || aliases.next().is_some()
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` commit must read only its declared completion reference with no \
                         aliases",
                    )));
                }

                if extension
                    .reference_access_descriptor(completion_input_index)
                    .is_none_or(|descriptor| !descriptor.transforms().is_empty())
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` commit completion access cannot apply reference transforms",
                    )));
                }

                if !matches!(
                    input_types.get(completion_input_index),
                    Some(ArrayIrType::Reference(reference))
                        if reference.referent() == &ArrayType::scalar(DataType::Token),
                ) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` completion input {completion_input_index} must be a scalar token \
                         reference",
                    )));
                }
            }
            KernelExtensionMemorySemantics::Wait { completion_input_index: input_index, .. }
            | KernelExtensionMemorySemantics::Release { input_index } => {
                if allocations.next().is_some()
                    || !accesses.eq([(input_index, ReferenceAccessMode::Consume)])
                    || aliases.next().is_some()
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` wait or release must consume only its declared reference with no \
                         aliases",
                    )));
                }

                if matches!(semantics, KernelExtensionMemorySemantics::Wait { .. })
                    && !matches!(
                        input_types.get(input_index),
                        Some(ArrayIrType::Reference(reference))
                            if reference.referent() == &ArrayType::scalar(DataType::Token),
                    )
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "extension `{reported_name}` completion input {input_index} must be a scalar token reference",
                    )));
                }
            }
        }

        for (output_index, output_type) in expected_output_types.iter().enumerate() {
            if matches!(output_type, ArrayIrType::Reference(_))
                && !effects.allocation_output_indices().any(|index| index == output_index)
                && extension.reference_output_identity_input(output_index).is_none()
            {
                return Err(ProgramError::MalformedProgram(format!(
                    "extension `{reported_name}` reference output {output_index} must declare an allocation or input \
                     alias",
                )));
            }
        }

        if !matches!(semantics, KernelExtensionMemorySemantics::Release { .. }) {
            self.validate_parameter_accesses(effects, reported_name, selected_references)?;
            self.validate_unmasked_window_accesses(effects, reported_name, selected_references, read_condition)?;
        }

        if self.state.scheduled {
            validate_extension_replay_cost(extension).map_err(ProgramError::custom)?;
        }

        // Commit checks its token separately. Wait and release may consume their declared input. Every other reference
        // must be live on entry and survive the rule, including references without declared accesses.
        let mut reservations = Vec::new();
        let excluded_input = match semantics {
            KernelExtensionMemorySemantics::Synchronous
            | KernelExtensionMemorySemantics::Exchange
            | KernelExtensionMemorySemantics::Asynchronous { .. } => {
                let asynchronous = matches!(semantics, KernelExtensionMemorySemantics::Asynchronous { .. });
                self.validate_scheduled_accesses(effects, selected_references, asynchronous)?;
                self.validate_reservations(effects, reported_name, inputs, selected_references, None, None)?;

                // Sliced writes must be disjoint from all other accesses of the same operation, even when
                // the rule completes synchronously and never leaves an outstanding reservation.
                if asynchronous
                    || (selected_references.len() > 1
                        && selected_references.keys().any(|&input| extension.reference_slice(input).is_some()))
                {
                    reservations = effects
                        .reference_accesses()
                        .map(|(input_index, mode)| {
                            let reference = &selected_references[&input_index];
                            let axes =
                                reference.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
                            Ok((reference.id(), axes, mode))
                        })
                        .collect::<Result<Vec<_>, ProgramError>>()?;

                    if reservations_overlap(&reservations) {
                        return Err(if asynchronous {
                            ProgramError::custom(KernelInterpretationError::OverlappingCopy {
                                operation: reported_name,
                            })
                        } else {
                            ProgramError::MalformedProgram(format!(
                                "extension `{reported_name}` has a sliced write overlapping another access to the same \
                                 allocation",
                            ))
                        });
                    }
                }

                self.validate_unmasked_inputs(effects, reported_name, selected_references, read_condition)?;
                None
            }
            KernelExtensionMemorySemantics::Allocation { .. } => {
                self.validate_reservations(effects, reported_name, inputs, selected_references, None, None)?;
                None
            }
            KernelExtensionMemorySemantics::Commit { completion_input_index, protocol }
            | KernelExtensionMemorySemantics::Wait { completion_input_index, protocol } => {
                let Some(ArrayIrValue::Reference(token)) = inputs.get(completion_input_index) else {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` has no completion reference input {completion_input_index}",
                    )));
                };

                if selected_references.get(&completion_input_index).is_some_and(|view| !view.is_storage_root()) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` completion token must be a storage root reference",
                    )));
                }

                self.validate_reservations(
                    effects,
                    reported_name,
                    inputs,
                    selected_references,
                    Some(completion_input_index),
                    None,
                )?;

                let commit = matches!(semantics, KernelExtensionMemorySemantics::Commit { .. });

                self.validate_completion(reported_name, token, Some(protocol), commit)?;

                Some(completion_input_index)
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

                self.validate_reservations(effects, reported_name, inputs, selected_references, None, None)?;
                self.validate_consumption_scope(reported_name, allocation.id())?;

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

                validate_live_reference(allocation, selected)?;

                Some(input_index)
            }
        };

        let live_inputs = inputs.iter().enumerate().filter_map(|(index, input)| match input {
            ArrayIrValue::Reference(reference) if Some(index) != excluded_input => Some((index, reference)),
            _ => None,
        });

        for (index, reference) in live_inputs.clone() {
            validate_live_reference(reference, selected_references.get(&index).unwrap_or(reference))?;
        }

        match semantics {
            KernelExtensionMemorySemantics::Synchronous | KernelExtensionMemorySemantics::Exchange => {
                let outputs = extension.interpret(&self.eager, driver, inputs)?;
                let outputs =
                    self.validate_extension_outputs(reported_name, outputs, &expected_output_types, live_inputs, None)?;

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

                for (input_index, mode) in effects.reference_accesses() {
                    let reference = &selected_references[&input_index];
                    if mode != ReferenceAccessMode::Read {
                        self.mark_initialized(reference, None)?;
                    }
                    if matches!(mode, ReferenceAccessMode::Accumulate | ReferenceAccessMode::AtomicAccumulate) {
                        self.validate_accumulation(reported_name, reference, None)?;
                    }
                }

                Ok(outputs)
            }
            KernelExtensionMemorySemantics::Allocation { output_index } => {
                let outputs = extension.interpret(&self.eager, driver, inputs)?;

                let Some(ArrayIrValue::Reference(allocation)) = outputs.get(output_index) else {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` has no allocated reference output {output_index}",
                    )));
                };

                let referent = allocation.r#type().referent().clone();
                if !allocation.is_storage_root() || matches!(referent.data_type(), DataType::Token | DataType::Zero) {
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
                let allocation_weak = allocation.downgrade().unwrap();
                if self.state.parameter_roots.contains_key(&allocation_id)
                    || self.state.initialization.borrow().contains_key(&allocation_id)
                    || self.state.pending_copies.borrow().contains_key(&allocation_id)
                    || self.state.seen_roots.borrow().contains(&allocation_id)
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` allocation output {output_index} must be a fresh storage root \
                         reference",
                    )));
                }

                let outputs =
                    self.validate_extension_outputs(reported_name, outputs, &expected_output_types, live_inputs, None)?;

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
                let outputs = extension.interpret(&self.eager, driver, inputs)?;
                let Some(ArrayIrValue::Reference(token)) = outputs.get(completion_output_index) else {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` has no completion reference output {completion_output_index}",
                    )));
                };

                if !token.is_storage_root() || token.r#type().referent() != &ArrayType::scalar(DataType::Token) {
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
                    || self.state.initialization.borrow().contains_key(&token_id)
                    || self.state.pending_copies.borrow().contains_key(&token_id)
                    || self.state.seen_roots.borrow().contains(&token_id)
                {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{reported_name}` completion output {completion_output_index} must be a fresh token \
                         reference",
                    )));
                }

                let outputs =
                    self.validate_extension_outputs(reported_name, outputs, &expected_output_types, live_inputs, None)?;

                // The rule may have started another copy through its driver since the initial check.
                self.validate_reservations(effects, reported_name, inputs, selected_references, None, None)?;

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
            KernelExtensionMemorySemantics::Commit { completion_input_index, protocol }
            | KernelExtensionMemorySemantics::Wait { completion_input_index, protocol } => {
                let ArrayIrValue::Reference(token) = &inputs[completion_input_index] else {
                    unreachable!("the completion input was validated before running the rule");
                };

                let commit = matches!(semantics, KernelExtensionMemorySemantics::Commit { .. });
                if commit {
                    let outputs = extension.interpret(&self.eager, driver, inputs)?;
                    let outputs = self.validate_extension_outputs(
                        reported_name,
                        outputs,
                        &expected_output_types,
                        live_inputs,
                        Some(token),
                    )?;

                    // A nested binding may have completed the token or observed a required commit.
                    self.validate_completion(reported_name, token, Some(protocol), true)?;

                    let mut pending = self.state.pending_copies.borrow_mut();
                    let copy = pending.get_mut(&token.id()).ok_or_else(|| {
                        ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() })
                    })?;
                    copy.committed = true;

                    return Ok(outputs);
                }

                // Lift this copy's reservations so the wait rule can bind its deferred writes. Restore them if the
                // rule, output validation, or token retirement fails.
                let pending = self.state.pending_copies.borrow_mut().remove(&token.id()).ok_or_else(|| {
                    ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() })
                })?;
                let outputs = match extension.interpret(&self.eager, driver, inputs).and_then(|outputs| {
                    let outputs = self.validate_extension_outputs(
                        reported_name,
                        outputs,
                        &expected_output_types,
                        live_inputs,
                        None,
                    )?;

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
                    if *reserved_mode != ReferenceAccessMode::Read
                        && let Some(mask) = self.state.initialization.borrow_mut().get_mut(reserved_id)
                    {
                        mask.mark_initialized(reserved_axes, None)?;
                    }
                }

                Ok(outputs)
            }
            KernelExtensionMemorySemantics::Release { input_index } => {
                let ArrayIrValue::Reference(allocation) = &inputs[input_index] else {
                    unreachable!("the released input was validated before running the rule");
                };

                let outputs = extension.interpret(&self.eager, driver, inputs)?;
                let outputs =
                    self.validate_extension_outputs(reported_name, outputs, &expected_output_types, live_inputs, None)?;

                // A nested binding may now hold a reservation on the allocation.
                self.validate_reservations(effects, reported_name, inputs, selected_references, None, None)?;

                if let Err(error) = allocation.freeze()
                    && error.downcast_custom::<ReferenceError>() != Some(&ReferenceError::Frozen)
                {
                    return Err(error);
                }

                self.retire_allocation(allocation.id());

                Ok(outputs)
            }
        }
    }

    /// Checks an extension rule's output count, types, and values, then verifies that its commit token and all other
    /// reference inputs that must survive the rule are still live before recording any effects.
    fn validate_extension_outputs<'o>(
        &self,
        operation: &'static str,
        outputs: Vec<ArrayIrValue<Array>>,
        expected_types: &[ArrayIrType],
        live_inputs: impl Iterator<Item = (usize, &'o ArrayReference<Array>)>,
        commit_token: Option<&ArrayReference<Array>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        if outputs.len() != expected_types.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "`{}` returned {} outputs but inferred {} output types",
                operation,
                outputs.len(),
                expected_types.len(),
            )));
        }

        for (output_index, (output, expected_type)) in outputs.iter().zip(expected_types).enumerate() {
            if output.r#type().as_ref() != expected_type {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{}` output {} has type `{}` instead of inferred type `{}`",
                    operation,
                    output_index,
                    output.r#type(),
                    expected_type,
                )));
            }
        }

        self.validate_numerics(operation, "output", &outputs, None)?;

        if let Some(token) = commit_token
            && token.lock_storage().is_err()
        {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation}` cannot consume its completion token reference",
            )));
        }

        for (input_index, reference) in live_inputs {
            if validate_live_reference(reference, reference).is_err() {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{operation}` cannot consume reference input {input_index}",
                )));
            }
        }

        Ok(outputs)
    }
}

impl<Extension: KernelExtension> KernelContext<Extension>
where
    Self: Context<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
{
    /// Replays `region` in a fresh scope for pending copies and local allocations. Restores the enclosing scope and
    /// instruction even if replay or cleanup fails.
    fn replay_region(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: Vec<ArrayIrValue<Array>>,
        verified: bool,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let enclosing_instruction = self.state.instruction.get();
        let enclosing_scope = self.state.region_scope.get();
        let current_scope = self.state.next_region_scope.get() + 1;

        self.state.next_region_scope.set(current_scope);
        self.state.region_scope.set(current_scope);

        // Always clean up before propagating an error. A replay failure takes precedence over a cleanup failure.
        let replay = self.replay_instructions(region, inputs, verified);
        let release = self.release_region_allocations(
            current_scope,
            replay.as_deref().ok().map(|outputs| (enclosing_scope, outputs)),
        );

        self.state.instruction.set(enclosing_instruction);
        self.state.region_scope.set(enclosing_scope);

        let outputs = replay?;
        release?;
        Ok(outputs)
    }

    /// Replays the instructions in the active scope and checks that all copies started there have completed. For a
    /// verified region, [`Context::bind`] uses the original instruction identity to find its validated swap lowering
    /// even when replay renames type identities into a fresh arena.
    fn replay_instructions(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: Vec<ArrayIrValue<Array>>,
        verified: bool,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let mut interpreter = RegionInterpreter::new(self.clone(), region, inputs)?;

        for index in 0..region.instructions().len() {
            self.state.instruction.set(verified.then(|| InstructionId::new(region.id(), index)));
            interpreter = interpreter.step()?;
        }

        let outputs = interpreter.finish()?;
        self.validate_no_pending_copies(Some(self.state.region_scope.get()))?;
        Ok(outputs)
    }

    /// Retires a consumed allocation. An extension must never reuse an identity that it supplied earlier.
    fn retire_allocation(&self, id: ReferenceId) {
        self.state.initialization.borrow_mut().remove(&id);
        let mut allocations = self.state.region_allocations.borrow_mut();
        if let Some(index) = allocations.iter().position(|(_, root, _)| root.id() == id) {
            let (_, _, reclaim_seen_root) = allocations.swap_remove(index);
            if reclaim_seen_root {
                self.state.seen_roots.borrow_mut().remove(&id);
            }
        }
    }

    /// Transfers returned allocations to the enclosing scope and freezes any other surviving handles. Weak references
    /// let unused storage drop during replay. We retain identities supplied by extensions so that later loop iterations
    /// and grid points cannot reuse them.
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

            self.state.initialization.borrow_mut().remove(&id);

            if *reclaim_seen_root {
                self.state.seen_roots.borrow_mut().remove(&id);
            }

            false
        });

        first_error.map_or(Ok(()), |error| Err(ProgramError::custom(error)))
    }
}

impl<Extension: KernelExtension> Domain for KernelContext<Extension> {
    type Type = ArrayIrType;
    type Value = ArrayIrValue<Array>;
    type Constant = ArrayIrValue<Array>;
    type Operation = KernelOperation<Extension>;
}

impl<Extension> Context for KernelContext<Extension>
where
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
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
{
    #[inline]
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
        let store = operation.is_swap()
            && instruction.and_then(|instruction| self.state.references.swap_lowering(instruction))
                == Some(KernelSwapLowering::Store);

        // Trace and charge even a binding that fails to select a view (e.g., a dynamic index into an empty axis).
        let mut selected_references = BTreeMap::new();
        let selection = self.select_references(&operation, inputs, &mut selected_references);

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

        self.charge_step(reported_name)?;

        selection?;

        self.validate_numerics(reported_name, "input", inputs, None)?;

        if !store {
            let outputs =
                self.execute(&operation, reported_name, &regions, inputs, &selected_references, verified_regions)?;

            // Extension rules validate their outputs before committing their memory effects.
            if !matches!(operation, KernelOperation::Extension(_)) {
                self.validate_numerics(reported_name, "output", &outputs, None)?;
            }

            return Ok(outputs);
        }

        // A swap whose old value is never used executes as the equivalent store, so it never reads the reference and
        // its old value is never checked for NaNs or infinities. Its unused output is uninitialized storage of the old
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
            | KernelOperation::Extension(_)
            | KernelOperation::Composite(_)
            | KernelOperation::CompositeTranspose(_) => {
                unreachable!("only swaps have a validated store lowering")
            }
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

    #[inline]
    fn is_eager(&self) -> bool {
        true
    }

    #[inline]
    fn provenance(&self) -> Provenance {
        self.state.provenance.current()
    }

    #[inline]
    fn resolve(&self, value: &Self::Value) -> ValueResolution<Self::Constant> {
        ValueResolution::Constant(value.clone())
    }

    #[inline]
    fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, origin: Provenance, function: F) -> R {
        self.state.provenance.invoke_with_origin(origin, function)
    }

    #[inline]
    fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, scope: ProvenanceScope, function: F) -> R {
        self.state.provenance.invoke_with_scope(scope, function)
    }
}

/// Configuration and mutable replay state shared by all clones of a [`KernelContext`]. Keeping these fields in one
/// allocation lets nested regions share the state by cloning a single [`Rc`].
struct KernelContextState {
    /// Valid coordinates of each masked tile. Private physical padding never counts as readable full array storage.
    validity: BTreeMap<ReferenceId, ArrayReference<Array>>,

    /// Root identities and runtime [`ParameterRootAccess`] allowances of the kernel parameter references bound for this
    /// grid point, which operations may never consume, including through [`KernelExtensionMemorySemantics::Release`],
    /// may never mutate when read-only or statically unmutated, and may mutate only atomically when statically
    /// atomic-only.
    parameter_roots: BTreeMap<ReferenceId, ParameterRootAccess>,

    /// Storage root identities observed as parameter roots, parameter windows, operation reference inputs, or allocated
    /// reference outputs across this invocation, which [`KernelExtensionMemorySemantics::Allocation`] and
    /// [`KernelExtensionMemorySemantics::Asynchronous`] outputs may never reuse.
    seen_roots: Rc<RefCell<BTreeSet<ReferenceId>>>,

    /// Element initialization bitmaps for write-only parameter roots, masked write-only tiles,
    /// [`ScratchOperation`](crate::memory::ScratchOperation) allocations, and
    /// [`KernelExtensionMemorySemantics::Allocation`] outputs, shared across grid points so sequential carry windows
    /// preserve published initialization.
    initialization: Rc<RefCell<HashMap<ReferenceId, InitializationMask>>>,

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

    /// Weak handles to portable references, scratch storage, and extension allocations, paired with their owning region
    /// scope and whether replay may forget the root identity on exit.
    region_allocations: RefCell<Vec<(usize, WeakReference<Array>, bool)>>,

    /// Logical grid point coordinate being replayed for diagnostics and trace filtering.
    coordinate: Vec<usize>,

    /// Whether replay runs under an explicit instruction schedule from the schedule explorer.
    scheduled: bool,

    /// Whether the body stays suspended at its exchange points while a peer protocol runs.
    exchanges: bool,

    /// Optional host step limit of the whole invocation, retained for exact diagnostics.
    maximum_steps: Option<usize>,

    /// Remaining replay steps, shared across every grid point and nested region of this invocation.
    remaining_steps: Rc<Cell<usize>>,

    /// Whether NaN checking is enabled for ordinary values and in-place accumulations.
    nan_checks: bool,

    /// Whether infinity checking is enabled for ordinary values and in-place accumulations.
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

    /// Declared [`KernelParameterAccess::ReadWrite`] whose static body summary observes no mutating accesses,
    /// so qualification waived parallel disjointness and dynamic bindings may only read it.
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

/// Runs nested regions and operation bindings requested by eager interpretation rules in the same [`KernelContext`] as
/// the enclosing instruction.
struct KernelDriver<'r, Extension: KernelExtension> {
    /// Context that enforces the kernel's replay limits and reference checks for this grid point.
    context: &'r KernelContext<Extension>,

    /// Actual regions attached to the operation currently being interpreted.
    regions: &'r AttachedRegions<'r, ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Canonical operation whose region entry consumes a replay step.
    operation: &'static str,

    /// Whether [`Self::regions`] belong to the verified body of this invocation rather than a program built by a rule.
    verified: bool,
}

impl<Extension: KernelExtension> RegionDriver<ArrayIrValue<Array>, KernelOperation<Extension>>
    for KernelDriver<'_, Extension>
{
    #[inline]
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation<Extension>>>
    where
        Extension: 'r,
    {
        self.regions.regions()
    }

    #[inline]
    fn region_count(&self) -> usize {
        self.regions.region_count()
    }

    #[inline]
    fn region(
        &self,
        index: usize,
    ) -> Result<RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>, ProgramError> {
        self.regions.region(index)
    }
}

impl<Extension> InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>
    for KernelDriver<'_, Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    #[inline]
    fn interpret_region(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
        inputs: Vec<ArrayIrValue<Array>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = context;
        self.context.charge_step(self.operation)?;
        self.context.replay_region(self.region(index)?, inputs, self.verified)
    }

    #[inline]
    fn bind(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        operation: KernelOperation<Extension>,
        regions: AttachedRegions<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        // Operations that a rule binds on its own behalf are qualified exactly like the body's instructions, so they
        // consume replay steps and undergo the same reference and numerical checks.
        let _ = context;
        self.context.bind(operation, regions, inputs)
    }
}

/// Initialization of one storage root in logical row-major order. A dense mask supports arbitrary masked writes during
/// replay, including selections that static qualification cannot resolve.
struct InitializationMask {
    /// Maps root slices to contiguous runs of logical elements, independent of physical layout.
    addressing: ArrayAddressing,

    /// One flag per root element, set after a write or a completed copy.
    initialized: Vec<bool>,
}

impl InitializationMask {
    /// Creates a mask for a newly allocated root before any elements have been written.
    fn new(referent: &ArrayType) -> Result<Self, ProgramError> {
        let addressing = ArrayAddressing::new(referent.clone())?;
        let initialized = vec![false; addressing.element_count()];
        Ok(Self { addressing, initialized })
    }

    /// Marks the selected elements as initialized. An inactive element retains its previous state.
    fn mark_initialized(&mut self, axes: &[ArraySliceAxis], active_mask: Option<&[bool]>) -> Result<(), ProgramError> {
        let mut offset = 0;

        for range in self.addressing.logical_element_ranges(axes)? {
            let initialized = &mut self.initialized[range];
            if let Some(active) = active_mask {
                for (ready, &active) in initialized.iter_mut().zip(&active[offset..]) {
                    *ready |= active;
                }
                offset += initialized.len();
            } else {
                initialized.fill(true);
            }
        }
        Ok(())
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

/// Diagnostic for a selection that cannot be expressed in the coordinates of its storage root.
const INVALID_ROOT_SLICE: &str = "kernel reference must select a static unit-stride slice of its root";

/// Copies only valid selected coordinates between a logical edge tile and the original full array. Physical layout may
/// differ because the tile is private, but shape, data type, placement, and distributed dependencies must agree.
fn copy_window(
    source: &ArrayReference<Array>,
    destination: &ArrayReference<Array>,
    initialization: &mut HashMap<ReferenceId, InitializationMask>,
) -> Result<(), ProgramError> {
    let value = source.read()?;
    let destination_type = destination.r#type().referent().clone();
    if value.r#type().into_owned().with_layout(None) != destination_type.clone().with_layout(None) {
        return Err(TypeError::invalid("kernel edge tile and full array window have incompatible logical types").into());
    }

    destination.write(Array::from_logical_bytes(destination_type, &value.logical_bytes())?)?;

    // A private tile and its full array are distinct roots. Only write-only parameters need initialization tracking.
    // Their equally shaped selections have the same logical order even when their strides differ.
    let [source_mask, destination_mask] = initialization.get_disjoint_mut([&source.id(), &destination.id()]);
    if let (Some(source_mask), Some(destination_mask)) = (source_mask, destination_mask) {
        let source_axes = source.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
        let destination_axes = destination.root_slice_axes().ok_or_else(|| TypeError::invalid(INVALID_ROOT_SLICE))?;
        let from = source_mask.addressing.logical_element_ranges(&source_axes)?.flatten();
        let to = destination_mask.addressing.logical_element_ranges(&destination_axes)?.flatten();

        for (from, to) in from.zip(to) {
            destination_mask.initialized[to] = source_mask.initialized[from];
        }
    }

    Ok(())
}

/// Returns whether an access can overwrite uninitialized storage or private padding. Reservations always use
/// the declared access mode, regardless of the condition.
fn writes_only(mode: ReferenceAccessMode, read_condition: Option<bool>) -> bool {
    mode == ReferenceAccessMode::Write || (mode == ReferenceAccessMode::ReadWrite && read_condition == Some(false))
}

/// Returns whether two of the views in `reservations` overlap in one root and are not both reads.
fn reservations_overlap(reservations: &[(ReferenceId, Vec<ArraySliceAxis>, ReferenceAccessMode)]) -> bool {
    reservations.iter().enumerate().any(|(first_index, (first_id, first_axes, first_mode))| {
        reservations[first_index + 1..].iter().any(|(second_id, second_axes, second_mode)| {
            first_id == second_id
                && !(*first_mode == ReferenceAccessMode::Read && *second_mode == ReferenceAccessMode::Read)
                && slice_axes_overlap(first_axes, second_axes)
        })
    })
}

/// Checks liveness by locking the root. For a view, only the selected elements can be read to check liveness.
fn validate_live_reference(base: &ArrayReference<Array>, selected: &ArrayReference<Array>) -> Result<(), ProgramError> {
    if base.is_storage_root() {
        // Acquiring the lock checks liveness without reading storage. Release it immediately because a rule may access
        // the same root through an alias and the storage lock is not reentrant.
        drop(base.lock_storage()?);
    } else {
        let _ = selected.read()?;
    }
    Ok(())
}

/// Resolves the part of a tile load or store that participates in initialization tracking. The dimension inputs follow
/// the reference and precede any value or padding input.
fn tile_axes(
    reference: &ArrayReference<Array>,
    inputs: &[ArrayIrValue<Array>],
    block_shape: &[usize],
    boundary: BoundaryPolicy,
) -> Result<Vec<ArraySliceAxis>, ProgramError> {
    let shape = reference
        .r#type()
        .referent()
        .static_shape()
        .ok_or_else(|| TypeError::invalid("kernel tile access requires a static referent shape"))?;
    inputs[1..]
        .iter()
        .zip(block_shape)
        .zip(shape.dimensions())
        .enumerate()
        .map(|(axis, ((start, &block), &extent))| {
            let ArrayIrValue::Dimension(start) = start else { unreachable!() };
            boundary.window_axis(axis, start.extent(), block, extent).map_err(ProgramError::custom)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, ArrayOperation, ArrayReferenceTransformIndex, COMPARE_OPERATION_NAME,
        CONDITION_OPERATION_NAME, CompareOperation, ComparisonDirection, ConditionOperation,
        DIMENSION_FROM_SCALAR_OPERATION_NAME, DIMENSION_MUL_OPERATION_NAME, Dimension, DimensionBounds, DimensionError,
        DimensionMulOperation, DimensionToScalarOperation, DimensionType, DimensionVariable, DotOperation, EffectClass,
        EffectClasses, Layout, LogicalMesh, MAX_DIMENSION_EXTENT, Memory, MeshAxis, MeshAxisType, NotOperation,
        Placeholder, ProgramBuilder, REFERENCE_ADD_UPDATE_OPERATION_NAME, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
        REFERENCE_FREEZE_OPERATION_NAME, REFERENCE_READ_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME,
        REFERENCE_WRITE_OPERATION_NAME, ReduceOperation, ReductionKind, ReferenceAccessDescriptor,
        ReferenceAccessOperation, ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceEffect,
        ReferenceFreezeOperation, ReferenceNewOperation, ReferenceRead, ReferenceReadOperation, ReferenceRoot,
        ReferenceSwapOperation, ReferenceType, ReferenceWrite, RegionInterface, RegionSlot, SCAN_OPERATION_NAME,
        SUB_OPERATION_NAME, ScaledDotOperation, ScanOperation, Shape, Sharding, StridedLayout, TracingContext,
        WHILE_OPERATION_NAME, WhileOperation, ZeroOperation,
    };

    use crate::authoring::{KernelContextExtension, MappingExpression, ParameterWindow};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelError};
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
    use crate::mappings::{BlockMapping, BlockMappingError};
    use crate::memory::{
        ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
        MASKED_LOAD_OPERATION_NAME, MASKED_STORE_OPERATION_NAME, MASKED_SWAP_OPERATION_NAME,
        MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedSwapOperation, SCRATCH_OPERATION_NAME,
        ScratchOperation, WAIT_OPERATION_NAME, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::tests::TestExtension;
    use crate::operations::{KernelReferenceSlice, KernelSliceIndex, NoKernelExtension};

    use super::*;

    /// Concrete values used by kernel programs and the replay driver.
    type TestValue = ArrayIrValue<Array>;

    /// Builder for the body of a kernel or an attached region.
    type TestBuilder<Extension = NoKernelExtension> = ProgramBuilder<TestValue, KernelOperation<Extension>>;

    /// Execution domain of the interpretation rules that extensions supply.
    type TestEagerContext<Extension = NoKernelExtension> = EagerContext<TestValue, KernelOperation<Extension>>;

    /// Host context for binding operations directly without static qualification.
    type TestContext<Extension = NoKernelExtension> = KernelContext<Extension>;

    /// Exercises bindings that an interpretation rule creates outside the verified kernel body.
    #[derive(Clone, Debug)]
    enum TraceExtension {
        /// Attempts to read a missing reference so the driver must reject its malformed access layout.
        MalformedRead,

        /// Swaps a private scalar in a separate region arena and returns its original value.
        PrivateSwap,
    }

    impl Operation for TraceExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::MalformedRead => "test_malformed",
                Self::PrivateSwap => "test_private_swap",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            Ok(match self {
                Self::MalformedRead => vec![],
                Self::PrivateSwap => vec![ArrayType::scalar(DataType::I32).into()],
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            match self {
                // The operation has no outputs, so it needs an effect to survive simplification.
                Self::MalformedRead => Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo))),
                Self::PrivateSwap => Cow::Borrowed(Effects::empty()),
            }
        }
    }

    impl ReferenceAccessOperation for TraceExtension {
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
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference accesses".to_owned() })
        }
    }

    impl KernelExtension for TraceExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for TraceExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            let _ = inputs;
            match self {
                Self::MalformedRead => {
                    let operation = KernelOperation::from(ReferenceReadOperation::new());
                    driver.bind(context, operation, AttachedRegions::Empty, &[])
                }
                Self::PrivateSwap => {
                    let mut branch = TestBuilder::<TraceExtension>::new();
                    let reference = branch.add_input(ReferenceType::new(ArrayType::scalar(DataType::I32)).into());
                    let value = branch.add_constant(TestValue::Array(Array::scalar(7i32)?));
                    let old = branch
                        .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, value], None)?
                        .to_vec();
                    let branch =
                        branch.build::<Vec<TestValue>, Vec<TestValue>>(old, vec![Placeholder], vec![Placeholder])?;

                    let inputs = [
                        TestValue::Array(Array::scalar(true)?),
                        TestValue::Reference(ArrayReference::new(Array::scalar(99i32)?)),
                    ];
                    let condition = KernelOperation::from(ConditionOperation::new());
                    driver.bind(context, condition, AttachedRegions::from(vec![branch.clone(), branch]), &inputs)
                }
            }
        }
    }

    /// Scratch handles retained by the test so it can check their lifetime after each scheduled replay.
    #[derive(Debug, Default)]
    struct ScheduledScratch {
        /// Allocations made at the grid point's outer scope.
        outer: RefCell<Vec<ArrayReference<Array>>>,

        /// Allocations made in a dynamically bound branch.
        branch: RefCell<Vec<ArrayReference<Array>>>,

        /// Whether to fail on the second grid point to enter the outer rule in each interleaving.
        fail_second: bool,

        /// Number of times the outer rule has run across all interleavings.
        invocations: Cell<usize>,
    }

    impl ScheduledScratch {
        /// Checks that the interpreter released every surviving handle, including on failed interleavings.
        fn assert_released(&self, allocations: usize) {
            for handles in [&self.outer, &self.branch] {
                let handles = handles.borrow();
                assert_eq!(handles.len(), allocations);

                for reference in handles.iter() {
                    assert_eq!(reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
                    assert_eq!(reference.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
                }
            }
        }
    }

    /// Synchronous test extensions that bind operations through the interpreter during region or scheduled replay.
    #[derive(Clone, Debug)]
    enum ReplayExtension {
        /// Starts an unwaited copy at the first sequential grid point and fails if the next point runs.
        LeakingCopy,

        /// Starts an unwaited copy in a child region and exposes its completion token to sibling regions.
        CapturedCopy {
            /// Reference that remains reserved after the child exits.
            destination: ArrayReference<Array>,

            /// Completion token produced by the portable copy.
            token: Rc<RefCell<Option<TestValue>>>,
        },

        /// Passes an outer scratch reference through a dynamically bound condition and reads it after the branch.
        OuterScratch(Rc<ScheduledScratch>),

        /// Writes and reads scratch storage local to the branch.
        BranchScratch(Rc<ScheduledScratch>),
    }

    impl Operation for ReplayExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::LeakingCopy => "test_leaking_copy",
                Self::CapturedCopy { .. } => "test_captured_copy",
                Self::OuterScratch(_) => "test_scheduled_scratch_outer",
                Self::BranchScratch(_) => "test_scheduled_scratch_branch_local",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            match self {
                Self::LeakingCopy | Self::CapturedCopy { .. } => Ok(vec![]),
                Self::OuterScratch(_) | Self::BranchScratch(_) => {
                    Ok(vec![ArrayType::new_static(DataType::I32, [1]).into()])
                }
            }
        }

        fn effects(&self) -> Cow<'_, Effects> {
            // Keep the operation that starts a copy even though it has no outputs.
            Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)))
        }
    }

    impl ReferenceAccessOperation for ReplayExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            usize::from(matches!(self, Self::LeakingCopy))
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
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference accesses".to_owned() })
        }
    }

    impl KernelExtension for ReplayExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }

        fn replay_cost(&self) -> Option<usize> {
            match self {
                Self::LeakingCopy | Self::CapturedCopy { .. } => Some(2),
                Self::OuterScratch(_) => Some(10),
                Self::BranchScratch(_) => Some(4),
            }
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for ReplayExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            let tile = ArrayType::new_static(DataType::I32, [1]);
            let scratch = KernelOperation::Scratch(ScratchOperation::new(tile, 4).unwrap());
            let target = match self {
                Self::LeakingCopy | Self::CapturedCopy { .. } => {
                    let destination = if let Self::CapturedCopy { destination, .. } = self {
                        destination.clone()
                    } else {
                        let [TestValue::Dimension(coordinate)] = inputs else {
                            return Err(ProgramError::MalformedProgram("expected one dimension input".to_owned()));
                        };
                        if coordinate.extent() != 0 {
                            return Err(ProgramError::UnsupportedOperation {
                                message: "grid point 1 must not execute".to_owned(),
                            });
                        }
                        ArrayReference::new(Array::scalar(0i32)?)
                    };

                    let source = TestValue::Reference(ArrayReference::new(Array::scalar(1i32)?));
                    let mut outputs = driver.bind(
                        context,
                        KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
                        AttachedRegions::Empty,
                        &[source, TestValue::Reference(destination)],
                    )?;

                    if let Self::CapturedCopy { token, .. } = self {
                        *token.borrow_mut() = Some(outputs.remove(0));
                    }
                    return Ok(vec![]);
                }
                Self::OuterScratch(state) => {
                    state.invocations.set(state.invocations.get() + 1);
                    if state.fail_second && state.invocations.get().is_multiple_of(2) {
                        return Err(ProgramError::UnsupportedOperation {
                            message: "injected scheduled failure".to_owned(),
                        });
                    }

                    // A condition can only return a reference that it received. Pass the outer allocation through the
                    // branch, which also allocates a separate scratch reference of its own.
                    let scratch = driver.bind(context, scratch, AttachedRegions::Empty, &[])?.remove(0);
                    let TestValue::Reference(reference) = &scratch else { unreachable!() };
                    state.outer.borrow_mut().push(reference.clone());
                    let mut branch = TestBuilder::<Self>::new();
                    let target = branch.add_input(scratch.r#type().into_owned());

                    let value = branch.add_instruction(
                        KernelOperation::Extension(Self::BranchScratch(state.clone())),
                        vec![],
                        vec![],
                        None,
                    )?[0];
                    branch.add_instruction(ReferenceWriteOperation::new(), vec![], vec![target, value], None)?;
                    let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(
                        vec![target],
                        vec![Placeholder],
                        vec![Placeholder],
                    )?;

                    let returned = driver
                        .bind(
                            context,
                            KernelOperation::Portable(ArrayIrOperation::Condition(ConditionOperation::new())),
                            AttachedRegions::from(vec![branch.clone(), branch]),
                            &[TestValue::Array(Array::scalar(true)?), scratch],
                        )?
                        .remove(0);

                    // The branch allocation has been released while the outer allocation remains readable.
                    assert_eq!(
                        state.branch.borrow().last().unwrap().read(),
                        Err(ProgramError::custom(ReferenceError::Frozen)),
                    );
                    returned
                }
                Self::BranchScratch(state) => {
                    let scratch = driver.bind(context, scratch, AttachedRegions::Empty, &[])?.remove(0);
                    let TestValue::Reference(reference) = &scratch else { unreachable!() };
                    state.branch.borrow_mut().push(reference.clone());
                    driver.bind(
                        context,
                        KernelOperation::Portable(ArrayIrOperation::from(ReferenceWriteOperation::new())),
                        AttachedRegions::Empty,
                        &[scratch.clone(), TestValue::Array(Array::vector(vec![42i32])?)],
                    )?;
                    scratch
                }
            };
            driver.bind(
                context,
                KernelOperation::Portable(ArrayIrOperation::from(ReferenceReadOperation::new())),
                AttachedRegions::Empty,
                &[target],
            )
        }
    }

    /// Exercises local allocation and release, including memory declarations that must fail before execution.
    #[derive(Clone, Debug)]
    enum AllocationExtension {
        /// Allocates an `i32[2]` reference or returns the supplied handle to exercise root validation.
        Allocate(Option<ArrayReference<Array>>),

        /// Consumes a reference with or without freezing its storage in the extension rule.
        Release {
            /// Whether the extension calls `freeze` itself.
            freeze: bool,
        },

        /// Starts a copy to the allocation before the release rule returns.
        CopyOnRelease(Rc<RefCell<Option<TestValue>>>),

        /// Attaches a computation region to a synchronous operation.
        WithNestedRegion,

        /// Declares a consuming access with synchronous memory semantics.
        SynchronousConsume,

        /// Returns a token reference as a synchronous alias.
        SynchronousTokenAlias,

        /// Declares an allocation without an allocation effect.
        AllocationWithoutEffect,

        /// Declares a consuming access with asynchronous memory semantics.
        AsynchronousConsume,

        /// Applies transforms to the completion input of a commit.
        TransformedCommit(Vec<ArrayReferenceTransform>),

        /// Declares a release with a read effect.
        ReleaseReadAccess,
    }

    impl Operation for AllocationExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Allocate(_) => "test_local_allocate",
                Self::Release { .. } | Self::CopyOnRelease(_) => "test_local_release",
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
                | Self::CopyOnRelease(_)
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
                Self::Release { .. } | Self::CopyOnRelease(_) | Self::SynchronousConsume => {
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
                | Self::CopyOnRelease(_)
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
                | Self::CopyOnRelease(_)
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
                message: "test allocation extension does not support rewriting reference transforms".to_owned(),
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
                Self::Release { .. } | Self::CopyOnRelease(_) | Self::ReleaseReadAccess => {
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

    impl InterpretableOperation<TestEagerContext<Self>> for AllocationExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            match self {
                Self::Allocate(None) => {
                    let array = Array::uninitialized(ArrayType::new_static(DataType::I32, [2]))?;
                    Ok(vec![TestValue::Reference(ArrayReference::new(array))])
                }
                Self::Allocate(Some(reference)) => Ok(vec![TestValue::Reference(reference.clone())]),
                Self::CopyOnRelease(token) => {
                    let source = ArrayReference::new(Array::vector(vec![7i32, 9])?);
                    let mut outputs = driver.bind(
                        context,
                        KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
                        AttachedRegions::Empty,
                        &[TestValue::Reference(source), inputs[0].clone()],
                    )?;
                    *token.borrow_mut() = outputs.pop();
                    Ok(vec![])
                }
                Self::Release { freeze } => {
                    let [TestValue::Reference(reference)] = inputs else { unreachable!() };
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

    /// Selects the origin of the completion token returned by an asynchronous test operation.
    #[derive(Clone, Debug)]
    enum TokenSource {
        /// Allocate a fresh token with no reservations.
        Fresh,

        /// Return the input token as the completion.
        Input,

        /// Return a supplied reference without passing it as an input.
        Existing(ArrayReference<Array>),

        /// Reuse a token across grid points until a wait retires it.
        Shared(Rc<RefCell<Option<ArrayReference<Array>>>>),

        /// Reserve a write to input zero and allocate a fresh token.
        ReserveDestination,

        /// Write one element of input zero selected by input one and reserve it until the wait.
        ReserveSlice,

        /// Read input zero and update input one, reading its previous value only when the condition is true.
        ConditionalUpdate { condition: usize },

        /// Start a portable copy into the destination and retain its token before returning a distinct one.
        NestedCopy(Rc<RefCell<Option<ArrayReference<Array>>>>),

        /// Freeze the destination during interpretation and return the supplied fresh token.
        ConsumeDestination(ArrayReference<Array>),
    }

    /// Behavior of the extension's commit or wait rule after its inputs pass validation.
    #[derive(Clone, Debug)]
    enum CompletionAction {
        /// Leave the token live for the context to manage.
        KeepLive,

        /// Consume the completion token inside the rule.
        Freeze,

        /// Take and consume a second reference without declaring a consuming access.
        FreezeExtraInput,

        /// Return an error before any completion takes effect.
        Fail,

        /// Poison the token so that the context cannot freeze it.
        Poison,

        /// Declare and return independently specified outputs for validation by the context.
        Return { inferred: Vec<ArrayIrType>, actual: Vec<TestValue> },
    }

    /// Extension that can violate one lifetime, output or completion invariant during replay.
    #[derive(Clone, Debug)]
    enum InvariantExtension {
        /// Accept a reference with an optional access and optionally consume it.
        Synchronous { access_mode: Option<ReferenceAccessMode>, freeze_input: bool },

        /// Pair a synchronous read with a second access, optionally selecting slices of the two inputs.
        Pair { second: ReferenceAccessMode, slices: [Option<KernelReferenceSlice>; 2] },

        /// Select a slice of one read, with the supplied transforms and memory semantics.
        Slice { transforms: Vec<ArrayReferenceTransform>, semantics: KernelExtensionMemorySemantics },

        /// Record a new allocation's identity even if consuming an extra input prevents its registration.
        Allocation { allocated: Rc<RefCell<Option<ReferenceId>>>, freeze_input: bool },

        /// Start an operation whose completion requires one commit.
        Asynchronous(TokenSource),

        /// Observe the token of a pending asynchronous operation.
        Commit(CompletionAction),

        /// Optionally publish a scalar write through the interpretation driver before completing the token.
        Wait { action: CompletionAction, publish: Option<(ArrayReference<Array>, i32)> },

        /// Release an allocation and optionally consume an extra input.
        Release { extra_input: bool, freeze_extra_input: bool },
    }

    impl Operation for InvariantExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Synchronous { .. } | Self::Pair { .. } | Self::Slice { .. } => "test_invariant_sync",
                Self::Allocation { .. } => "test_invariant_allocate",
                Self::Asynchronous(_) => "test_invariant_async",
                Self::Commit(_) => "test_invariant_commit",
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
            if input_types.len() != self.base_input_count() {
                return Err(TypeError::invalid(format!("`{}` received an unexpected number of inputs", self.name())));
            }
            Ok(match self {
                Self::Allocation { .. } => vec![ReferenceType::new(ArrayType::scalar(DataType::I32)).into()],
                Self::Asynchronous(_) => vec![ReferenceType::new(ArrayType::scalar(DataType::Token)).into()],
                Self::Commit(CompletionAction::Return { inferred, .. })
                | Self::Wait { action: CompletionAction::Return { inferred, .. }, .. } => inferred.clone(),
                Self::Synchronous { .. }
                | Self::Pair { .. }
                | Self::Slice { .. }
                | Self::Commit(_)
                | Self::Wait { .. }
                | Self::Release { .. } => vec![],
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let effects = match self {
                Self::Synchronous { access_mode: None, .. } => return Cow::Borrowed(Effects::empty()),
                Self::Synchronous { access_mode: Some(mode), .. } => {
                    vec![ReferenceEffect::Access { input_index: 0, mode: *mode }]
                }
                Self::Pair { second, .. } => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: *second },
                ],
                Self::Asynchronous(TokenSource::ConditionalUpdate { .. }) => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::ReadWrite },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
                Self::Asynchronous(
                    TokenSource::ReserveDestination
                    | TokenSource::ReserveSlice
                    | TokenSource::NestedCopy(_)
                    | TokenSource::ConsumeDestination(_),
                ) => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
                Self::Allocation { .. } | Self::Asynchronous(_) => vec![ReferenceEffect::Allocate { output_index: 0 }],
                Self::Slice { .. } | Self::Commit(_) => {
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
                Self::Asynchronous(TokenSource::Fresh | TokenSource::Existing(_) | TokenSource::Shared(_)) => 0,
                Self::Pair { .. }
                | Self::Asynchronous(TokenSource::ReserveSlice)
                | Self::Commit(CompletionAction::FreezeExtraInput)
                | Self::Wait { action: CompletionAction::FreezeExtraInput, .. }
                | Self::Release { extra_input: true, .. } => 2,
                Self::Asynchronous(TokenSource::ConditionalUpdate { .. }) => 3,
                _ => 1,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            self.effects().reference_accesses().any(|(index, _)| index == input_index).then(|| {
                let end = self.base_input_count();
                let transforms = match self {
                    Self::Slice { transforms, .. } => transforms.as_slice(),
                    _ => &[],
                };
                ReferenceAccessDescriptor::new(transforms, end..end)
            })
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference transforms".to_owned() })
        }
    }

    impl KernelExtension for InvariantExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            let protocol = KernelExtensionCompletionProtocol::new("test.invariants").with_required_commit();
            Ok(match self {
                Self::Synchronous { .. } | Self::Pair { .. } => KernelExtensionMemorySemantics::Synchronous,
                Self::Slice { semantics, .. } => *semantics,
                Self::Allocation { .. } => KernelExtensionMemorySemantics::Allocation { output_index: 0 },
                Self::Asynchronous(_) => {
                    KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                }
                Self::Commit(_) => KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol },
                Self::Wait { .. } => KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol },
                Self::Release { .. } => KernelExtensionMemorySemantics::Release { input_index: 0 },
            })
        }

        fn read_condition_input(&self) -> Option<usize> {
            match self {
                Self::Asynchronous(TokenSource::ConditionalUpdate { condition }) => Some(*condition),
                _ => None,
            }
        }

        fn reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
            match self {
                Self::Pair { slices, .. } => slices.get(input_index).copied().flatten(),
                Self::Slice { .. } => Some(KernelReferenceSlice::new(0, 0, 1)),
                Self::Asynchronous(TokenSource::ReserveSlice) if input_index == 0 => {
                    Some(KernelReferenceSlice::new(0, 0, 1).with_index(KernelSliceIndex {
                        input: 1,
                        stride: 1,
                        count: 2,
                    }))
                }
                _ => None,
            }
        }

        fn replay_cost(&self) -> Option<usize> {
            Some(2)
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for InvariantExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            match self {
                Self::Synchronous { freeze_input, .. } => {
                    if *freeze_input {
                        let TestValue::Reference(reference) = &inputs[0] else { unreachable!() };
                        reference.freeze()?;
                    }
                }
                Self::Pair { .. } | Self::Slice { .. } => {}
                Self::Allocation { allocated, freeze_input } => {
                    if *freeze_input {
                        let TestValue::Reference(extra) = &inputs[0] else { unreachable!() };
                        extra.freeze()?;
                    }

                    let reference = ArrayReference::new(Array::uninitialized(ArrayType::scalar(DataType::I32))?);
                    *allocated.borrow_mut() = Some(reference.id());
                    return Ok(vec![TestValue::Reference(reference)]);
                }
                Self::Asynchronous(source) => {
                    let token = match source {
                        TokenSource::Fresh | TokenSource::ReserveDestination => completion_token(),
                        TokenSource::ReserveSlice => {
                            let TestValue::Reference(destination) = &inputs[0] else { unreachable!() };
                            let selected = self.reference_slice(0).unwrap().select(destination, inputs)?;
                            selected.write(Array::vector(vec![7i32])?)?;
                            completion_token()
                        }
                        TokenSource::ConditionalUpdate { condition } => {
                            let [TestValue::Reference(source), TestValue::Reference(destination), _] = inputs else {
                                unreachable!()
                            };
                            let mut value: i32 = source.read()?.concretize()?;
                            if inputs[*condition].concretize()? {
                                let previous: i32 = destination.read()?.concretize()?;
                                value += previous;
                            }
                            destination.write(Array::scalar(value)?)?;
                            completion_token()
                        }
                        TokenSource::Input => return Ok(vec![inputs[0].clone()]),
                        TokenSource::Existing(token) => token.clone(),
                        TokenSource::Shared(slot) => {
                            let mut slot = slot.borrow_mut();
                            if let Some(token) = slot.as_ref()
                                && token.lock_storage().is_ok()
                            {
                                return Ok(vec![TestValue::Reference(token.clone())]);
                            }

                            let token = completion_token();
                            *slot = Some(token.clone());
                            token
                        }
                        TokenSource::NestedCopy(slot) => {
                            let source = ArrayReference::new(Array::scalar(42i32)?);
                            let outputs = driver.bind(
                                context,
                                KernelOperation::AsyncCopy(AsyncCopyOperation::new()),
                                AttachedRegions::Empty,
                                &[TestValue::Reference(source), inputs[0].clone()],
                            )?;

                            let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
                            *slot.borrow_mut() = Some(token.clone());
                            completion_token()
                        }
                        TokenSource::ConsumeDestination(token) => {
                            let TestValue::Reference(destination) = &inputs[0] else { unreachable!() };
                            destination.freeze()?;
                            token.clone()
                        }
                    };
                    return Ok(vec![TestValue::Reference(token)]);
                }
                Self::Commit(action) | Self::Wait { action, .. } => {
                    let TestValue::Reference(token) = &inputs[0] else { unreachable!() };
                    if let Self::Wait { publish: Some((destination, value)), .. } = self {
                        driver.bind(
                            context,
                            ReferenceWriteOperation::new().into(),
                            AttachedRegions::Empty,
                            &[TestValue::Reference(destination.clone()), TestValue::Array(Array::scalar(*value)?)],
                        )?;
                    }

                    match action {
                        CompletionAction::KeepLive => {}
                        CompletionAction::Freeze => {
                            token.freeze()?;
                        }
                        CompletionAction::FreezeExtraInput => {
                            let TestValue::Reference(extra) = &inputs[1] else { unreachable!() };
                            extra.freeze()?;
                        }
                        CompletionAction::Fail => {
                            return Err(ProgramError::UnsupportedOperation {
                                message: "injected extension failure".to_owned(),
                            });
                        }
                        CompletionAction::Poison => {
                            token
                                .lock_storage()?
                                .wait_until_ready()
                                .unwrap()
                                .take()
                                .unwrap()
                                .1
                                .poison("injected token poison");
                        }
                        CompletionAction::Return { actual, .. } => return Ok(actual.clone()),
                    }
                }
                Self::Release { freeze_extra_input, .. } => {
                    if *freeze_extra_input {
                        let TestValue::Reference(extra) = &inputs[1] else { unreachable!() };
                        extra.freeze()?;
                    }
                }
            }
            Ok(vec![])
        }
    }

    /// Synchronous rules that bind another operation through the driver. Only the outer rule's declarations are visible
    /// to static parameter validation and schedule planning.
    #[derive(Copy, Clone, Debug)]
    enum BindingExtension {
        /// Declares a read so the parameter remains [`ParameterRootAccess::Unmutated`].
        Unmutated {
            /// Whether the nested operation accumulates atomically instead of overwriting the parameter.
            atomic: bool,
        },

        /// Declares an atomic accumulation so the parameter is [`ParameterRootAccess::AtomicOnly`].
        AtomicOnly {
            /// Whether the nested operation accumulates atomically instead of overwriting the parameter.
            atomic: bool,
        },

        /// Declares a positive replay cost and binds [`Self::Inner`] with the supplied cost.
        Outer(Option<usize>),

        /// Returns the supplied replay cost and performs no further bindings.
        Inner(Option<usize>),
    }

    impl BindingExtension {
        /// Costs the scheduler must reject for both direct and dynamically bound extension operations.
        const INVALID_REPLAY_COSTS: [(Option<usize>, &str); 2] = [
            (None, "extension operations of unknown replay cost"),
            (Some(0), "extension operations without a positive replay cost"),
        ];
    }

    impl Operation for BindingExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Unmutated { .. } => "test_dynamic_unmutated",
                Self::AtomicOnly { .. } => "test_dynamic_atomic_only",
                Self::Outer(_) => "test_replay_cost_outer",
                Self::Inner(_) => "test_replay_cost_inner",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = region_interfaces;
            if matches!(self, Self::Unmutated { .. } | Self::AtomicOnly { .. })
                && input_types != [ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)))]
            {
                return Err(TypeError::invalid("expected one scalar i32 reference input"));
            }
            Ok(vec![])
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let classes = EffectClasses::single(EffectClass::UnorderedIo);
            let mode = match self {
                Self::Unmutated { .. } => ReferenceAccessMode::Read,
                Self::AtomicOnly { .. } => ReferenceAccessMode::AtomicAccumulate,
                Self::Outer(_) | Self::Inner(_) => return Cow::Owned(Effects::explicit(classes)),
            };
            Cow::Owned(Effects::new(classes, vec![ReferenceEffect::Access { input_index: 0, mode }]).unwrap())
        }
    }

    impl ReferenceAccessOperation for BindingExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::Unmutated { .. } | Self::AtomicOnly { .. } => 1,
                Self::Outer(_) | Self::Inner(_) => 0,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            (input_index < self.base_input_count()).then(|| ReferenceAccessDescriptor::new(&[], 1..1))
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation {
                message: "test binding extension has no reference transforms".to_owned(),
            })
        }
    }

    impl KernelExtension for BindingExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }

        fn replay_cost(&self) -> Option<usize> {
            match self {
                Self::Unmutated { .. } | Self::AtomicOnly { .. } | Self::Outer(_) => Some(2),
                Self::Inner(cost) => *cost,
            }
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for BindingExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            match self {
                Self::Unmutated { atomic } | Self::AtomicOnly { atomic } => {
                    let operation: KernelOperation<Self> = if *atomic {
                        ReferenceAtomicAddUpdateOperation::new().into()
                    } else {
                        ReferenceWriteOperation::new().into()
                    };
                    let value = TestValue::Array(Array::scalar(5i32)?);
                    driver.bind(context, operation, AttachedRegions::Empty, &[inputs[0].clone(), value])
                }
                Self::Outer(cost) => {
                    driver.bind(context, KernelOperation::Extension(Self::Inner(*cost)), AttachedRegions::Empty, &[])
                }
                Self::Inner(_) => Ok(vec![]),
            }
        }
    }

    /// Extension declarations for runtime checks that precede interpretation, together with the valid declarations
    /// needed to test output identity and storage registration after interpretation.
    #[derive(Clone, Debug)]
    enum DeclarationExtension {
        /// Returns its input reference unchanged.
        Alias,

        /// Claims to return its input but allocates a new root of the same type.
        MismatchedRoot,

        /// Claims to return its input but adds a slice covering the full extent.
        MismatchedPath,

        /// Declares an invalid input and output pairing for a synchronous alias.
        InvalidAlias {
            /// Index of the input that the output claims to alias.
            input: usize,

            /// Inferred output type.
            output: ArrayIrType,
        },

        /// Declares a reference output without an allocation or alias.
        UnaccountedSynchronousOutput,

        /// Allocates an uninitialized vector with no aliases among its declared outputs.
        Allocate,

        /// Declares an allocation with the supplied invalid output type.
        InvalidAllocation(ArrayIrType),

        /// Declares an asynchronous completion with the supplied invalid output type.
        InvalidAsynchronous(ArrayIrType),

        /// Declares a commit that returns an extra reference without an allocation or alias.
        UnaccountedCommitOutput,

        /// Declares a commit with the supplied access mode on its completion input.
        InvalidCommit(ReferenceAccessMode),

        /// Declares a commit that also aliases its input.
        CommitWithAlias,

        /// Declares a wait on a non-token input.
        InvalidWait,
    }

    impl Operation for DeclarationExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Alias | Self::MismatchedRoot | Self::MismatchedPath => "test_sync_alias",
                Self::InvalidAlias { .. } => "test_invalid_alias",
                Self::UnaccountedSynchronousOutput => "test_unaccounted_sync_output",
                Self::Allocate => "test_valid_allocate",
                Self::InvalidAllocation(_) => "test_invalid_allocation",
                Self::InvalidAsynchronous(_) => "test_invalid_async",
                Self::UnaccountedCommitOutput => "test_unaccounted_commit_output",
                Self::InvalidCommit(_) | Self::CommitWithAlias => "test_invalid_commit",
                Self::InvalidWait => "test_invalid_wait",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = region_interfaces;
            Ok(match self {
                Self::Alias | Self::MismatchedRoot | Self::MismatchedPath | Self::CommitWithAlias => {
                    input_types.to_vec()
                }
                Self::InvalidAlias { output, .. }
                | Self::InvalidAllocation(output)
                | Self::InvalidAsynchronous(output) => {
                    vec![output.clone()]
                }
                Self::UnaccountedSynchronousOutput | Self::Allocate | Self::UnaccountedCommitOutput => {
                    vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])))]
                }
                Self::InvalidCommit(_) | Self::InvalidWait => vec![],
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let effect = match self {
                Self::Alias
                | Self::MismatchedRoot
                | Self::MismatchedPath
                | Self::InvalidAlias { .. }
                | Self::UnaccountedSynchronousOutput => return Cow::Borrowed(Effects::empty()),
                Self::Allocate | Self::InvalidAllocation(_) | Self::InvalidAsynchronous(_) => {
                    ReferenceEffect::Allocate { output_index: 0 }
                }
                Self::UnaccountedCommitOutput | Self::CommitWithAlias => {
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }
                }
                Self::InvalidCommit(mode) => ReferenceEffect::Access { input_index: 0, mode: *mode },
                Self::InvalidWait => ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume },
            };
            Cow::Owned(Effects::new(EffectClasses::NONE, vec![effect]).unwrap())
        }

        fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
            // A bogus alias beyond the declared outputs must have no effect on a valid alias or allocation.
            match self {
                Self::Alias | Self::MismatchedRoot | Self::MismatchedPath | Self::CommitWithAlias => {
                    Some(if output_index == 0 { 0 } else { 99 })
                }
                Self::InvalidAlias { input, .. } => (output_index == 0).then_some(*input),
                Self::Allocate => (output_index > 0).then_some(99),
                _ => None,
            }
        }
    }

    impl ReferenceAccessOperation for DeclarationExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::UnaccountedSynchronousOutput
                | Self::Allocate
                | Self::InvalidAllocation(_)
                | Self::InvalidAsynchronous(_) => 0,
                _ => 1,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            match self {
                Self::UnaccountedCommitOutput | Self::InvalidCommit(_) | Self::CommitWithAlias | Self::InvalidWait => {
                    (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1))
                }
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

    impl KernelExtension for DeclarationExtension {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            let protocol = KernelExtensionCompletionProtocol::new("test.alias");
            Ok(match self {
                Self::Alias
                | Self::MismatchedRoot
                | Self::MismatchedPath
                | Self::InvalidAlias { .. }
                | Self::UnaccountedSynchronousOutput => KernelExtensionMemorySemantics::Synchronous,
                Self::Allocate | Self::InvalidAllocation(_) => {
                    KernelExtensionMemorySemantics::Allocation { output_index: 0 }
                }
                Self::InvalidAsynchronous(_) => {
                    KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                }
                Self::UnaccountedCommitOutput | Self::InvalidCommit(_) | Self::CommitWithAlias => {
                    KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                }
                Self::InvalidWait => KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol },
            })
        }
    }

    impl InterpretableOperation<TestEagerContext<Self>> for DeclarationExtension {
        fn interpret<D: InterpretationDriver<TestEagerContext<Self>>>(
            &self,
            context: &TestEagerContext<Self>,
            driver: &D,
            inputs: &[TestValue],
        ) -> Result<Vec<TestValue>, ProgramError> {
            let _ = (context, driver);
            match self {
                Self::Alias => Ok(vec![inputs[0].clone()]),
                Self::MismatchedRoot => {
                    Ok(vec![TestValue::Reference(ArrayReference::new(Array::vector(vec![0i32, 0])?))])
                }
                Self::MismatchedPath => {
                    let [TestValue::Reference(reference)] = inputs else { unreachable!() };
                    let sliced = reference
                        .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] })?;
                    Ok(vec![TestValue::Reference(sliced)])
                }
                Self::Allocate => {
                    let array = Array::uninitialized(ArrayType::new_static(DataType::I32, [2]))?;
                    Ok(vec![TestValue::Reference(ArrayReference::new(array))])
                }
                _ => unreachable!("malformed declarations are rejected before execution"),
            }
        }
    }

    /// Builds a copy or addition definition with blocks of one element over a scalar or vector.
    fn definition(vector: bool, addition: bool) -> KernelDefinition {
        let mut mapping = ProgramBuilder::<TestValue, ArrayIrOperation<Array>>::new();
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

    /// Builds a tile by multiplying the grid coordinates selected by `axes` by the common block extent.
    fn tiled_mapping(grid_rank: usize, axes: &[usize], block: usize, policy: BoundaryPolicy) -> BlockMapping {
        let mut mapping = ProgramBuilder::<TestValue, ArrayIrOperation<Array>>::new();
        let coordinate_types = (0..grid_rank)
            .map(|axis| DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap()))
            .collect::<Vec<_>>();
        let coordinates =
            coordinate_types.iter().map(|r#type| mapping.add_input(r#type.clone().into())).collect::<Vec<_>>();
        let size = DimensionValue::constant(block).unwrap();
        let size_id = mapping.add_constant(TestValue::Dimension(size.clone()));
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
            mapping.build(starts, vec![Placeholder; grid_rank], vec![Placeholder; axes.len()]).unwrap(),
            vec![block; axes.len()],
            policy,
        )
        .unwrap()
    }

    /// Wraps canonical value operations with qualified kernel input and output references for conformance tests.
    fn value_definition(operation: ArrayOperation<Array>, input_types: &[ArrayType]) -> KernelDefinition {
        let output_types = operation.infer_output_types(input_types, &[]).unwrap();
        let mut parameters = input_types
            .iter()
            .map(|r#type| KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        parameters.extend(
            output_types
                .into_iter()
                .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap()),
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
                    tiled_mapping(3, &[0, 2], block, policy),
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [k, n]),
                    KernelParameterAccess::ReadOnly,
                    tiled_mapping(3, &[2, 1], block, policy),
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::F32, [m, n]),
                    KernelParameterAccess::WriteOnly,
                    tiled_mapping(3, &[0, 1], block, policy),
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let zeros = Array::matrix(block, block, vec![0f32; block * block]).unwrap();
        let branches = [true, false].map(|write| {
            let mut branch = TestBuilder::new();
            let reference = branch.add_input(operation.parameters()[2].body_type());
            if write {
                let zeros = branch.add_constant(TestValue::Array(zeros.clone()));
                branch
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None)
                    .unwrap();
            }
            branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap()
        });
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let zero = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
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

            // Masked tiles read their output tile through a masked load as well, because an ordinary accumulation would
            // read the padding of edge tiles.
            let masked = policy == BoundaryPolicy::Masked;
            let mask = context.lift(TestValue::Array(Array::matrix(block, block, vec![true; block * block])?))?;
            let other = context.lift(TestValue::Array(zeros.clone()))?;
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

    /// Creates a standalone context with no active instruction or swap lowerings.
    fn test_context<Extension: KernelExtension>() -> TestContext<Extension> {
        context_with_references(definition(false, false).references())
    }

    /// Uses the body's reference summary when a test replays instructions by their original identity.
    fn context_with_references<Extension: KernelExtension>(
        references: &KernelReferenceSummary,
    ) -> TestContext<Extension> {
        TestContext {
            eager: TestEagerContext::new(),
            state: Rc::new(KernelContextState {
                validity: BTreeMap::new(),
                parameter_roots: BTreeMap::new(),
                seen_roots: Rc::new(RefCell::new(BTreeSet::new())),
                initialization: Rc::new(RefCell::new(HashMap::new())),
                references: Rc::new(references.clone()),
                instruction: Cell::new(None),
                region_scope: Cell::new(0),
                next_region_scope: Cell::new(0),
                region_allocations: RefCell::new(Vec::new()),
                coordinate: vec![],
                scheduled: false,
                exchanges: false,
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

    /// A read of a slice while two copies are pending, with a source scope for checking trace formatting.
    fn scoped_read_entry() -> KernelTraceEntry {
        KernelTraceEntry {
            coordinate: vec![2, 3],
            operation: REFERENCE_READ_OPERATION_NAME,
            provenance: Provenance::scope(ProvenanceScope::new("layer"), Provenance::unknown()),
            accesses: vec![KernelTraceAccess {
                input: 0,
                mode: ReferenceAccessMode::Read,
                root: 1,
                path: "/slice(axes=[0:2])".to_owned(),
            }],
            pending_copies: vec![2, 5],
        }
    }

    /// A baseline trace entry with no resolved reference accesses, pending copies or provenance.
    fn scalar_binding(operation: &'static str) -> KernelTraceEntry {
        KernelTraceEntry {
            coordinate: vec![],
            operation,
            provenance: Provenance::unknown(),
            accesses: vec![],
            pending_copies: vec![],
        }
    }

    /// A binding through the whole rank-zero window of a scalar parameter.
    fn scalar_access(operation: &'static str, mode: ReferenceAccessMode, root: usize) -> KernelTraceEntry {
        KernelTraceEntry {
            accesses: vec![KernelTraceAccess { input: 0, mode, root, path: "/slice(axes=[])".to_owned() }],
            ..scalar_binding(operation)
        }
    }

    /// A scalar input and output for kernels that check the handling of exceptional floating-point values.
    fn float_copy_call() -> KernelCallOperation {
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Scalar addition in the requested numerical format, with both inputs read from parameters.
    fn scalar_addition(data_type: DataType) -> KernelDefinition {
        let scalar = ArrayType::scalar(data_type);
        value_definition(ArrayOperation::Add(AddOperation::new()), &[scalar.clone(), scalar])
    }

    /// Adds a lifted constant so a numerical check first encounters it as the second input of `add`.
    fn addition_with_constant(constant: f32) -> KernelDefinition {
        KernelDefinition::trace(float_copy_call(), |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = context.lift(TestValue::Array(Array::scalar(constant)?))?;
            let sum = context.bind(AddOperation::new(), vec![], &[left, right])?.remove(0);
            references[1].write(&sum)
        })
        .unwrap()
    }

    /// Two-element vectors with a mutable destination followed by a read-only update.
    fn update_call() -> KernelCallOperation {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::ReadOnly).unwrap(),
            ],
        )
        .unwrap()
    }

    /// Checks for NaN and infinity at the second element of an in-place update. The first element starts non-finite
    /// only when the operation masks it out.
    fn check_update_diagnostics(definition: &KernelDefinition, operation: &'static str, first: f32) {
        let nan = definition
            .interpret_with_options(
                vec![
                    Array::vector(vec![first, f32::INFINITY]).unwrap(),
                    Array::vector(vec![2.0f32, f32::NEG_INFINITY]).unwrap(),
                ],
                &KernelDebugOptions::new().with_nan_checks(true),
            )
            .unwrap_err();

        assert_eq!(
            nan.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::NaN {
                operation,
                position: "output",
                value: 0,
                element: 1,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );

        let infinity = definition
            .interpret_with_options(
                vec![Array::vector(vec![first, f32::MAX]).unwrap(), Array::vector(vec![2.0f32, f32::MAX]).unwrap()],
                &KernelDebugOptions::new().with_infinity_checks(true),
            )
            .unwrap_err();

        assert_eq!(
            infinity.downcast_custom::<KernelInterpretationError>(),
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

    /// The vector copy reads and writes the same one-element slice of two distinct roots at each point.
    fn vector_copy_trace(point: usize) -> [KernelTraceEntry; 2] {
        [
            (REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
            (REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessMode::Write, 1),
        ]
        .map(|(operation, mode, root)| KernelTraceEntry {
            coordinate: vec![point],
            accesses: vec![KernelTraceAccess {
                input: 0,
                mode,
                root,
                path: format!("/slice(axes=[{point}:{}])", point + 1),
            }],
            ..scalar_binding(operation)
        })
    }

    /// Advances each vector window by `block` elements per parallel grid point. The boundary policy belongs to each
    /// parameter so that a masked input and its padded output can use the same grid.
    fn parallel_vector_call(
        programs: usize,
        block: usize,
        parameters: Vec<(ArrayType, KernelParameterAccess, BoundaryPolicy)>,
    ) -> KernelCallOperation {
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(programs), GridExecution::Parallel)]).unwrap();
        let parameters = parameters
            .into_iter()
            .map(|(r#type, access, boundary)| {
                let window = ParameterWindow::BlockIndices {
                    block_shape: vec![block],
                    boundary,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                };
                (r#type, access, window)
            })
            .collect();
        KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap()
    }

    /// Replaces one element per grid point and optionally publishes the old value to keep the swap output live.
    fn swap_definition(masked: bool, live: bool) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let mut parameters = vec![(r#type.clone(), KernelParameterAccess::ReadWrite, BoundaryPolicy::InBounds)];
        if live {
            parameters.push((r#type, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds));
        }

        let operation = parallel_vector_call(2, 1, parameters);
        KernelDefinition::<NoKernelExtension>::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![3.0f32])?))?;
            let old = if masked {
                let mask = context.lift(TestValue::Array(Array::vector(vec![true])?))?;
                let other = context.lift(TestValue::Array(Array::vector(vec![0.0f32])?))?;
                let inputs = [references[0].clone(), value, mask, other];
                context.bind(MaskedSwapOperation::new(), vec![], &inputs)?.remove(0)
            } else {
                context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?.remove(0)
            };
            if live { references[1].write(&old) } else { Ok(()) }
        })
        .unwrap()
    }

    /// Copies one whole array through scratch storage local to the region containing the copy.
    fn scratch_copy_definition(r#type: ArrayType, alignment: usize) -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let scratch = references[0]
                .context()
                .bind(ScratchOperation::new(r#type, alignment).unwrap(), vec![], &[])?
                .remove(0);
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap()
    }

    /// Increments pairs of elements using masked tile loads and stores. The last tile has one padding element.
    fn masked_tile_definition() -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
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
        KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let coordinate_type = <&DimensionType>::try_from(coordinates[0].r#type().as_ref()).unwrap().clone();
            let two = DimensionValue::constant(2)?;
            let two_value = context.lift(TestValue::Dimension(two.clone()))?;
            let start = context
                .bind(
                    DimensionMulOperation::new(&coordinate_type, two.r#type().as_ref())?,
                    vec![],
                    &[coordinates[0].clone(), two_value],
                )?
                .remove(0);

            let padding = context.lift(TestValue::Array(Array::scalar(-1i32)?))?;
            let load_inputs = [references[0].clone(), start.clone(), padding];
            let load_types = load_inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked)?.with_input_types(&load_types)?;
            let tile = context.bind(load, vec![], &load_inputs)?.remove(0);

            let increment = context.lift(TestValue::Array(Array::vector(vec![10i32, 10])?))?;
            let updated = context.bind(AddOperation::new(), vec![], &[tile, increment])?.remove(0);
            let store_inputs = [references[1].clone(), start, updated];
            let store_types = store_inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)?.with_input_types(&store_types)?;
            context.bind(store, vec![], &store_inputs)?;
            Ok(())
        })
        .unwrap()
    }

    /// Copies a contiguous input to a host output with a gap between its two elements.
    fn strided_copy_definition() -> (KernelDefinition, ArrayType) {
        let input_type = ArrayType::new_static(DataType::I32, [2]);
        let output_type = input_type
            .clone()
            .with_memory(Memory::Host { pinned: false })
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])));

        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(input_type, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), references[1].clone()])?
                .remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        (definition, output_type)
    }

    /// Writes a separate scalar in the selected branch while an asynchronous vector copy is pending.
    fn copy_across_condition_definition(predicate: bool) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let branches = [5i32, 7].map(|value| {
            let mut branch: TestBuilder = TestBuilder::new();
            let reference = branch.add_input(operation.parameters()[2].body_type());
            let value = branch.add_constant(TestValue::Array(Array::scalar(value).unwrap()));
            branch
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
            branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap()
        });
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), references[1].clone()])?
                .remove(0);
            let predicate = context.lift(TestValue::Array(Array::scalar(predicate)?))?;
            context.bind(ConditionOperation::new(), Vec::from(branches), &[predicate, references[2].clone()])?;
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap()
    }

    /// Copies the selected elements of each tile, preserving inactive destination elements and both caller inputs.
    fn check_masked_copy(source: &[i32], initial: &[i32], mask: &[bool], expected: &[i32]) {
        let block = mask.len();
        let programs = source.len().div_ceil(block);
        let r#type = ArrayType::new_static(DataType::I32, [source.len()]);
        let operation = parallel_vector_call(
            programs,
            block,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                (r#type, KernelParameterAccess::ReadWrite, BoundaryPolicy::Masked),
            ],
        );

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(mask.to_vec())?))?;
            let other = context.lift(TestValue::Array(Array::vector(vec![0i32; block])?))?;
            let value = context
                .bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask.clone(), other])?
                .remove(0);
            context.bind(MaskedStoreOperation::new(), vec![], &[references[1].clone(), value, mask])?;
            Ok(())
        })
        .unwrap();

        let input = Array::vector(source.to_vec()).unwrap();
        let destination = Array::vector(initial.to_vec()).unwrap();
        assert_eq!(
            definition.interpret(vec![input.clone(), destination.clone()], programs),
            Ok(vec![Array::vector(expected.to_vec()).unwrap()]),
            "source {source:?}, mask {mask:?}",
        );
        assert_eq!(input.elements::<i32>().unwrap(), source);
        assert_eq!(destination.elements::<i32>().unwrap(), initial);
    }

    /// Copies a prefetched scalar into the output after checking its value against the mapping input bounds.
    fn scalar_prefetch_definition(data_type: DataType, bounds: DimensionBounds) -> KernelDefinition {
        let mut mapping = ProgramBuilder::<TestValue, ArrayIrOperation<Array>>::new();
        mapping.add_input(DimensionType::new("offset", bounds).into());
        let mapping = BlockMapping::new(
            mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let scalar = ArrayType::scalar(data_type);
        let call = KernelCallOperation::new_with_prefetch(
            Grid::empty(),
            vec![KernelParameter::new(scalar.clone(), KernelParameterAccess::WriteOnly, mapping).unwrap()],
            vec![scalar],
        )
        .unwrap();
        KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0])).unwrap()
    }

    /// Checks that portable scratch bookkeeping has been reclaimed across all scopes of `context`.
    fn assert_scratch_reclaimed(context: &TestContext) {
        assert!(context.state.initialization.borrow().is_empty());
        assert!(context.state.seen_roots.borrow().is_empty());
        assert!(context.state.region_allocations.borrow().is_empty());
    }

    /// Stages two parallel grid points, each with an outer allocation and an allocation in a nested condition.
    fn scheduled_scratch_definition(fail_second: bool) -> (KernelDefinition<ReplayExtension>, Rc<ScheduledScratch>) {
        let state = Rc::new(ScheduledScratch { fail_second, ..Default::default() });
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();

        let definition = KernelDefinition::<ReplayExtension>::trace(call, |(references, _)| {
            let value = references[0]
                .context()
                .bind(KernelOperation::Extension(ReplayExtension::OuterScratch(state.clone())), vec![], &[])?
                .remove(0);
            references[0].write(&value)
        })
        .unwrap();
        (definition, state)
    }

    /// Returns the context and instruction of a swap whose old value is unused and which therefore lowers to a store.
    fn dead_swap_context(masked: bool) -> (TestContext, InstructionId) {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [1]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![5i32])?))?;
            if masked {
                let mask = context.lift(TestValue::Array(Array::vector(vec![true])?))?;
                let other = context.lift(TestValue::Array(Array::vector(vec![0i32])?))?;
                context.bind(MaskedSwapOperation::new(), vec![], &[references[0].clone(), value, mask, other])?;
            } else {
                context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            }
            Ok(())
        })
        .unwrap();

        let instruction = InstructionId::new(definition.body().entry_region_ref().id(), 0);
        assert_eq!(definition.references().swap_lowering(instruction), Some(KernelSwapLowering::Store));
        (context_with_references(definition.references()), instruction)
    }

    /// Registers a mutable parameter root with optional validity for a padded window.
    fn storage_parameter_context<Extension: KernelExtension>(
        parameter: &ArrayReference<Array>,
        validity: Option<Array>,
    ) -> TestContext<Extension> {
        let mut context = test_context();
        let state = Rc::get_mut(&mut context.state).unwrap();
        state.parameter_roots.insert(parameter.id(), ParameterRootAccess::Mutable);
        state.seen_roots.borrow_mut().insert(parameter.id());
        if let Some(validity) = validity {
            state.validity.insert(parameter.id(), ArrayReference::new(validity));
        }
        context
    }

    /// Creates a view of the first `size` elements that shares the lifetime of the underlying vector.
    fn storage_prefix(reference: &ArrayReference<Array>, size: usize) -> ArrayReference<Array> {
        reference
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, size, 1)] })
            .unwrap()
    }

    /// Allocates a two-element scratch vector tracked by the interpreter.
    fn scratch_vector<Extension: KernelExtension>(context: &TestContext<Extension>) -> TestValue
    where
        TestContext<Extension>:
            Context<Value = TestValue, Constant = TestValue, Operation = KernelOperation<Extension>>,
    {
        let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
        context.bind(scratch, vec![], &[]).unwrap().remove(0)
    }

    /// Initializes only the first element of the scratch vector with a one-element tile.
    fn partially_written_scratch(context: &TestContext) -> TestValue {
        let scratch = scratch_vector(context);
        let start = TestValue::Dimension(DimensionValue::constant(0).unwrap());
        let value = TestValue::Array(Array::vector(vec![42i32]).unwrap());
        let store = TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(context.bind(store, vec![], &[scratch.clone(), start, value]), Ok(vec![]));

        scratch
    }

    /// Starts one portable copy and returns its registered completion token.
    fn start_copy(context: &TestContext, operation: AsyncCopyOperation, inputs: &[TestValue]) -> ArrayReference<Array> {
        let outputs = context.bind(operation, vec![], inputs).unwrap();
        let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
        assert!(context.state.pending_copies.borrow().contains_key(&token.id()));
        assert!(context.state.seen_roots.borrow().contains(&token.id()));
        token.clone()
    }

    /// Starts a copy of `[11, 13]` into a two-element vector without waiting for publication.
    fn pending_vector_copy(context: &TestContext, destination: &ArrayReference<Array>) -> ArrayReference<Array> {
        let source = ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap());
        let inputs = [TestValue::Reference(source), TestValue::Reference(destination.clone())];
        start_copy(context, AsyncCopyOperation::new(), &inputs)
    }

    /// Selects a contiguous range of a vector for a copy or an access to its reserved storage.
    fn vector_slice(start: usize, size: usize) -> Vec<ArrayReferenceTransform> {
        vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(start, size, 1)] }]
    }

    /// Reserves `[0:2]` for reading and `[2:4]` for writing in the same vector, leaving `[4:6]` unreserved.
    fn reserved_vector(context: &TestContext) -> (TestValue, ArrayReference<Array>) {
        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![10i32, 20, 30, 40, 50, 60]).unwrap()));
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vector_slice(0, 2))
            .with_destination_transforms(vector_slice(2, 2));
        let token = start_copy(context, copy, &[root.clone(), root.clone()]);
        (root, token)
    }

    /// Replays a child region that starts a portable copy and optionally waits for it before returning.
    fn replay_copy_region(
        context: &TestContext,
        source: ArrayReference<Array>,
        destination: ArrayReference<Array>,
        wait: bool,
    ) -> Result<Vec<TestValue>, ProgramError> {
        let mut builder = TestBuilder::new();
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let input = builder.add_input(reference.clone());
        let output = builder.add_input(reference);
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![input, output], None).unwrap()[0];
        if wait {
            builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        }

        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        context.replay_region(
            program.entry_region_ref(),
            vec![TestValue::Reference(source), TestValue::Reference(destination)],
            false,
        )
    }

    /// Replays a single commit or wait in a new region that receives a token from another scope.
    fn replay_completion_region<Extension: KernelExtension>(
        context: &TestContext<Extension>,
        operation: KernelOperation<Extension>,
        token: TestValue,
    ) -> Result<Vec<TestValue>, ProgramError>
    where
        KernelContext<Extension>: Context<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
    {
        let mut builder = TestBuilder::<Extension>::new();
        let input = builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        builder.add_instruction(operation, vec![], vec![input], None).unwrap();
        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();
        context.replay_region(program.entry_region_ref(), vec![token], false)
    }

    /// Starts an extension update and returns its pending token and reserved destination.
    fn pending_update(context: &TestContext<TestExtension>, strict: bool) -> (TestValue, TestValue) {
        let source = TestValue::Reference(ArrayReference::new(Array::vector(vec![3i32, 5]).unwrap()));
        let destination = TestValue::Reference(ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap()));
        let operation = KernelOperation::Extension(TestExtension::Update { strict });
        let token = context.bind(operation, vec![], &[source.clone(), source, destination.clone()]).unwrap().remove(0);
        (token, destination)
    }

    /// Checks that an incompatible commit or wait leaves the token live and its commit state unchanged.
    fn assert_incompatible_completion(
        context: &TestContext<TestExtension>,
        operation: KernelOperation<TestExtension>,
        token: &TestValue,
    ) {
        let TestValue::Reference(reference) = token else { unreachable!() };
        let name = operation.name();
        let committed = context.state.pending_copies.borrow()[&reference.id()].committed;

        assert_eq!(
            context.bind(operation, vec![], std::slice::from_ref(token)),
            Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation: name,
                token: reference.id(),
            })),
        );
        assert_eq!(context.state.pending_copies.borrow()[&reference.id()].committed, committed);
        assert!(reference.lock_storage().is_ok());
    }

    /// Creates a live scalar token outside the interpretation context.
    fn completion_token() -> ArrayReference<Array> {
        ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap())
    }

    /// Binds an extension directly to reference inputs so replay checks run independently of static qualification.
    fn bind_invariant(
        context: &TestContext<InvariantExtension>,
        operation: InvariantExtension,
        inputs: &[&ArrayReference<Array>],
    ) -> Result<Vec<TestValue>, ProgramError> {
        let values = inputs.iter().map(|&reference| TestValue::Reference(reference.clone())).collect::<Vec<_>>();
        context.bind(KernelOperation::Extension(operation), vec![], &values)
    }

    /// Starts an asynchronous operation with no accesses and a fresh completion token.
    fn pending_extension_token(context: &TestContext<InvariantExtension>) -> ArrayReference<Array> {
        let operation = InvariantExtension::Asynchronous(TokenSource::Fresh);
        let outputs = bind_invariant(context, operation, &[]).unwrap();
        let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
        token.clone()
    }

    /// Reserves a write to an uninitialized scalar and returns the pending token and destination.
    fn pending_extension_write(
        context: &TestContext<InvariantExtension>,
    ) -> (ArrayReference<Array>, ArrayReference<Array>) {
        let scalar = ArrayType::scalar(DataType::I32);
        let destination = ArrayReference::new(Array::uninitialized(scalar.clone()).unwrap());
        context.register_uninitialized(destination.id(), &scalar).unwrap();
        let operation = InvariantExtension::Asynchronous(TokenSource::ReserveDestination);
        let outputs = bind_invariant(context, operation, &[&destination]).unwrap();
        let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
        (token.clone(), destination)
    }

    /// Checks that a failed completion preserved the token, its reservation and the uninitialized destination.
    fn assert_pending_extension_write(
        context: &TestContext<InvariantExtension>,
        token: &ArrayReference<Array>,
        destination: &ArrayReference<Array>,
        committed: bool,
    ) {
        let pending = context.state.pending_copies.borrow();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[&token.id()].committed, committed);
        assert_eq!(pending[&token.id()].reservations, vec![(destination.id(), vec![], ReferenceAccessMode::Write)]);
        assert_eq!(context.state.initialization.borrow()[&destination.id()].initialized, vec![false]);
    }

    /// Registers a two-element vector as a kernel parameter with the requested runtime access.
    fn parameter_context(access: ParameterRootAccess) -> (TestContext<TestExtension>, ArrayReference<Array>) {
        let parameter = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let mut context = test_context::<TestExtension>();
        let state = Rc::get_mut(&mut context.state).unwrap();
        state.parameter_roots.insert(parameter.id(), access);
        state.seen_roots.borrow_mut().insert(parameter.id());
        (context, parameter)
    }

    /// Checks a dynamic mutation on a shared scalar during ordinary replay and both possible interleavings.
    fn assert_dynamic_mutation(extension: BindingExtension, expected: Result<Vec<Array>, ProgramError>) {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();

        let mut builder = TestBuilder::<BindingExtension>::new();
        let parameter = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        builder
            .add_instruction(KernelOperation::Extension(extension), vec![], vec![parameter], None)
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();

        let initial = Array::scalar(3i32).unwrap();
        assert_eq!(definition.interpret(vec![initial.clone()], 2), expected);

        let executions = definition.interpret_interleavings(vec![initial], &KernelDebugOptions::new(), 2).unwrap();
        assert_eq!(executions.len(), 2);
        assert_eq!(executions[0].order(), &[0, 1]);
        assert_eq!(executions[1].order(), &[1, 0]);

        for execution in executions {
            assert_eq!(execution.result(), &expected);
        }
    }

    /// Runs a single scheduled operation that binds another extension with the supplied replay cost. Ordinary
    /// interpretation accepts all costs. Scheduled replay must report any failure on the attempted inner binding.
    fn assert_nested_replay_cost(cost: Option<usize>, expected: Result<Vec<Array>, ProgramError>) {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = TestBuilder::<BindingExtension>::new();
        let outer = KernelOperation::Extension(BindingExtension::Outer(cost));
        builder.add_instruction(outer, vec![], vec![], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();

        assert_eq!(definition.interpret(vec![], 1), Ok(vec![]));

        let executions = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 1).unwrap();
        assert_eq!(executions.len(), 1);
        assert_eq!(executions[0].order(), &[0]);
        assert_eq!(
            executions[0].trace().iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec!["test_replay_cost_outer", "test_replay_cost_inner"],
        );
        assert_eq!(executions[0].result(), &expected);
    }

    /// Verifies that binding rejects a malformed declaration before the extension rule can execute.
    fn assert_invalid_declaration(extension: DeclarationExtension, inputs: &[TestValue], message: &str) {
        let context = test_context::<DeclarationExtension>();
        assert_eq!(
            context.bind(KernelOperation::Extension(extension), vec![], inputs),
            Err(ProgramError::MalformedProgram(message.to_owned())),
        );
    }

    #[test]
    fn test_kernel_interpretation_error_display() {
        assert_eq!(
            KernelInterpretationError::NaN {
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
        let nan = KernelInterpretationError::NaN {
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
            "NaN { operation: \"add\", position: \"input\", value: 0, element: 1, data_type: F32, \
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

        let other_token = KernelInterpretationError::UnknownCopyToken {
            token: ArrayReference::new(Array::scalar(0i32).unwrap()).id(),
        };
        assert_ne!(unknown_token, other_token);
        assert_ne!(unknown_token, incompatible_completion);
        assert_ne!(nan, infinity);

        // Cloning each error must preserve its key, and all the variants must remain distinguishable.
        let errors = [
            nan,
            infinity,
            unknown_token,
            incompatible_completion,
            overlapping_copy,
            pending_copy_access,
            pending_copies,
            uninitialized,
            program_limit,
            step_limit,
        ];
        let mut indices = HashMap::new();
        for (index, error) in errors.iter().enumerate() {
            assert_eq!(error.clone(), *error);
            assert_eq!(indices.insert(error.clone(), index), None);
        }
        for (index, error) in errors.iter().enumerate() {
            assert_eq!(indices.get(error), Some(&index));
        }

        assert_eq!(indices.get(&other_token), None);
    }

    #[test]
    fn test_kernel_debug_options_new() {
        let options = KernelDebugOptions::new();
        assert_eq!(
            options,
            KernelDebugOptions {
                maximum_programs: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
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
        let options = KernelDebugOptions::new().with_maximum_steps(7);
        assert_eq!(options.clone().with_maximum_programs(3), KernelDebugOptions { maximum_programs: 3, ..options });
    }

    #[test]
    fn test_kernel_debug_options_with_maximum_steps() {
        let options = KernelDebugOptions::new().with_maximum_programs(3).without_maximum_steps();
        assert_eq!(options.clone().with_maximum_steps(2), KernelDebugOptions { maximum_steps: Some(2), ..options });
    }

    #[test]
    fn test_kernel_debug_options_without_maximum_steps() {
        let options = KernelDebugOptions::new().with_maximum_programs(3).with_maximum_steps(1);
        assert_eq!(options.clone().without_maximum_steps(), KernelDebugOptions { maximum_steps: None, ..options });
    }

    #[test]
    fn test_kernel_debug_options_with_nan_checks() {
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        let enabled = options.clone().with_nan_checks(true);
        assert_eq!(enabled, KernelDebugOptions { nan_checks: true, ..options.clone() });
        assert_eq!(enabled.with_nan_checks(false), options);
    }

    #[test]
    fn test_kernel_debug_options_with_infinity_checks() {
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let enabled = options.clone().with_infinity_checks(true);
        assert_eq!(enabled, KernelDebugOptions { infinity_checks: true, ..options.clone() });
        assert_eq!(enabled.with_infinity_checks(false), options);
    }

    #[test]
    fn test_kernel_debug_options_with_coordinate_filter() {
        let options = KernelDebugOptions::new().with_maximum_steps(2).with_coordinate_filter(vec![0]);
        assert_eq!(
            options.clone().with_coordinate_filter(vec![1, 3]),
            KernelDebugOptions { coordinate_filter: Some(vec![1, 3]), ..options },
        );
    }

    #[test]
    fn test_kernel_debug_options_without_coordinate_filter() {
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let filtered = options.clone().with_coordinate_filter(vec![2]);
        assert_eq!(filtered.without_coordinate_filter(), options);
    }

    #[test]
    fn test_kernel_debug_options_maximum_programs() {
        assert_eq!(KernelDebugOptions::new().maximum_programs(), DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS);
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

        let scalar = KernelDebugOptions::new().with_coordinate_filter(vec![]);
        assert_eq!(scalar.coordinate_filter(), Some(&[] as &[usize]));

        let filtered = scalar.with_coordinate_filter(vec![1, 3]);
        assert_eq!(filtered.coordinate_filter(), Some([1, 3].as_slice()));
        assert_eq!(filtered.without_coordinate_filter().coordinate_filter(), None);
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
        assert_eq!(scoped_read_entry().coordinate(), &[2, 3]);
    }

    #[test]
    fn test_kernel_trace_entry_operation() {
        assert_eq!(scoped_read_entry().operation(), REFERENCE_READ_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_trace_entry_provenance() {
        let expected = Provenance::scope(ProvenanceScope::new("layer"), Provenance::unknown());
        assert_eq!(scoped_read_entry().provenance(), &expected);
    }

    #[test]
    fn test_kernel_trace_entry_accesses() {
        let access = KernelTraceAccess {
            input: 0,
            mode: ReferenceAccessMode::Read,
            root: 1,
            path: "/slice(axes=[0:2])".to_owned(),
        };
        assert_eq!(scoped_read_entry().accesses(), &[access]);
    }

    #[test]
    fn test_kernel_trace_entry_pending_copies() {
        assert_eq!(scoped_read_entry().pending_copies(), &[2, 5]);
    }

    #[test]
    fn test_kernel_trace_entry_display() {
        let scoped = scoped_read_entry();
        assert_eq!(
            scoped.to_string(),
            format!(
                "[2, 3] {REFERENCE_READ_OPERATION_NAME} input[0]=read(root[1]/slice(axes=[0:2])) pending=[2, 5] \
                 at layer",
            ),
        );

        let unknown = KernelTraceEntry { provenance: Provenance::unknown(), ..scoped };
        assert_eq!(
            unknown.to_string(),
            format!("[2, 3] {REFERENCE_READ_OPERATION_NAME} input[0]=read(root[1]/slice(axes=[0:2])) pending=[2, 5]"),
        );
    }

    #[test]
    fn test_kernel_trace_entry_debug_equality_and_hash() {
        let read_entry = scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 2);
        let write_entry = KernelTraceEntry { operation: REFERENCE_WRITE_OPERATION_NAME, ..read_entry.clone() };

        assert_eq!(
            format!("{read_entry:?}"),
            "KernelTraceEntry { coordinate: [], operation: \"reference_read\", provenance: Provenance(None), \
             accesses: [KernelTraceAccess { input: 0, mode: Read, root: 2, path: \"/slice(axes=[])\" }], \
             pending_copies: [] }",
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
    fn test_kernel_definition_interpret_rejects_mismatched_inputs() {
        let definition = definition(false, false);
        let mismatch = Err(ProgramError::Type(TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        ))));
        assert_eq!(definition.interpret(vec![], 1), mismatch);

        let vector = Array::vector(vec![17i32]).unwrap();
        assert_eq!(definition.interpret(vec![vector], 1), mismatch);
    }

    #[test]
    fn test_kernel_definition_interpret_rejects_oversized_output_storage() {
        // Two one-byte elements separated by the largest positive byte stride need one more byte than a host buffer can
        // hold. The masked window keeps the body tile dense, so only the output root needs that span.
        let output =
            ArrayType::new_static(DataType::U8, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        let parameter = KernelParameter::new(
            output.clone(),
            KernelParameterAccess::WriteOnly,
            tiled_mapping(1, &[0], 2, BoundaryPolicy::Masked),
        )
        .unwrap();

        let operation =
            KernelCallOperation::new(Grid::new(vec![GridAxis::parallel(1)]).unwrap(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let value = references[0].context().lift(TestValue::Array(Array::vector(vec![1u8, 2])?))?;
            references[0].write(&value)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![], 1),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `{output}` requires more storage bytes than the host can allocate",
            )))),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_rejects_dynamic_grid() {
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(4)).unwrap());
        let call = KernelCallOperation::from_windows(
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

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let zero = references[0].context().zeros::<i32>([1])?;
            references[0].write(&zero)
        })
        .unwrap();
        let expected =
            Err(ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" }));
        let options = KernelDebugOptions::new();

        let mut trace = vec![];
        assert_eq!(definition.interpret(vec![], 4), expected);
        assert_eq!(definition.interpret_with_options(vec![], &options), expected);
        assert_eq!(definition.interpret_with_trace(vec![], &options, &mut trace), expected);
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_enumeration_budget() {
        // Adding zero to the coordinate hides the separable tiling proof, so qualification enumerates the grid.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(0)],
        };
        let r#type = ArrayType::new_static(DataType::I32, [2]);
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (r#type, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();

        assert_eq!(operation.parameters()[0].mapping().tiling_axes(), None);
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::vector(vec![3i32, 5]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![input.clone()]));
        assert_eq!(
            definition.interpret(vec![input], 1),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_tiled_grid_without_enumeration() {
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(definition(true, false).interpret(vec![input.clone()], 0), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_interpret_repeated_grid_axis() {
        // A single coordinate selects both matrix axes. Reading the diagonal admits a direct proof.
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(3), GridExecution::Parallel)]).unwrap();
        let matrix = ArrayType::new_static(DataType::I32, [3, 3]);
        let diagonal = ParameterWindow::ElementStarts {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(0)],
        };
        let column = ParameterWindow::BlockIndices {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
        };

        let read = KernelCallOperation::from_windows(
            grid.clone(),
            vec![
                (matrix.clone(), KernelParameterAccess::ReadOnly, diagonal.clone()),
                (ArrayType::new_static(DataType::I32, [3, 1]), KernelParameterAccess::WriteOnly, column),
            ],
            vec![],
        )
        .unwrap();

        assert_eq!(read.parameters()[0].mapping().tiling_axes(), Some(vec![Some(0), Some(0)]));
        assert_eq!(read.parameters()[1].mapping().tiling_axes(), Some(vec![Some(0), None]));

        let read: KernelDefinition =
            KernelDefinition::trace(read, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let input = Array::matrix(3, 3, vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(read.interpret(vec![input], 0), Ok(vec![Array::matrix(3, 1, vec![1i32, 5, 9]).unwrap()]));

        // A write-only matrix requires enumeration, which reveals the missing off-diagonal elements.
        let write =
            KernelCallOperation::from_windows(grid, vec![(matrix, KernelParameterAccess::WriteOnly, diagonal)], vec![])
                .unwrap();
        let write: KernelDefinition = KernelDefinition::trace(write, |(references, _)| {
            let zero = references[0].context().zeros::<i32>([1, 1])?;
            references[0].write(&zero)
        })
        .unwrap();

        assert_eq!(
            write.interpret(vec![], 2),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit { programs: 3, maximum: 2 })),
        );
        assert_eq!(
            write.interpret(vec![], 3),
            Err(ProgramError::custom(KernelInitializationError::IncompleteOutput { parameter: 0 })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_without_step_limit() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(2);

        assert_eq!(
            definition.interpret_with_options(vec![input.clone()], &options),
            Err(ProgramError::custom(KernelInterpretationError::StepLimit {
                maximum_steps: 2,
                coordinate: vec![],
                operation: REFERENCE_WRITE_OPERATION_NAME,
                provenance: Provenance::unknown(),
            })),
        );
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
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
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let operation =
            parallel_vector_call(4, 1, vec![(vector, KernelParameterAccess::ReadWrite, BoundaryPolicy::InBounds)]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(TestValue::Array(Array::vector(vec![10i32])?))?;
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
        let vector = ArrayType::new_static(DataType::I64, [4]);
        let operation =
            parallel_vector_call(4, 1, vec![(vector, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds)]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = coordinates[0].context();
            let value = context.bind(DimensionToScalarOperation, vec![], &coordinates)?.remove(0);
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
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
        // The loop carries the iteration number and the running sum of the integers from one through four.
        let scalar: ArrayIrType = ArrayType::scalar(DataType::I32).into();
        let mut condition: TestBuilder = TestBuilder::new();
        let iteration = condition.add_input(scalar.clone());
        condition.add_input(scalar.clone());
        let limit = condition.add_constant(TestValue::Array(Array::scalar(4i32).unwrap()));
        let less = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        let predicate = condition.add_instruction(less, vec![], vec![iteration, limit], None).unwrap()[0];
        let condition = condition
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut loop_body: TestBuilder = TestBuilder::new();
        let iteration = loop_body.add_input(scalar.clone());
        let sum = loop_body.add_input(scalar);
        let one = loop_body.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
        let next = loop_body.add_instruction(AddOperation::new(), vec![], vec![iteration, one], None).unwrap()[0];
        let sum = loop_body.add_instruction(AddOperation::new(), vec![], vec![sum, next], None).unwrap()[0];
        let loop_body = loop_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![next, sum], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();

        let output =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
        let mut body: TestBuilder = TestBuilder::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let condition = body.import_program(condition);
        let loop_body = body.import_program(loop_body);
        let zero = body.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));

        let operation = WhileOperation::new().with_iteration_bound(4).unwrap();
        let sum = body.add_instruction(operation, vec![condition, loop_body], vec![zero, zero], None).unwrap()[1];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, sum], None).unwrap();
        let definition = KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(10i32).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_rejects_scan() {
        let mut scan_body: TestBuilder = TestBuilder::new();
        scan_body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_body.add_input(ArrayType::scalar(DataType::I32).into());
        let scan_body = scan_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![carry], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let output =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
        let mut body: TestBuilder = TestBuilder::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let scan_region = body.import_program(scan_body);
        let initial = body.add_constant(TestValue::Array(Array::scalar(7i32).unwrap()));
        let scanned =
            body.add_instruction(ScanOperation::new(1, 3usize), vec![scan_region], vec![initial], None).unwrap()[0];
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
    fn test_kernel_definition_interpret_write_only_read_back() {
        // Copy the first output into the second, then update only the first. Distinct values expose swapped outputs and
        // any aliasing between the write and the subsequent accumulation.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let zero = context.lift(TestValue::Array(Array::scalar(0i32)?))?;
            references[1].write(&zero)?;
            let input = references[0].read()?;
            context.bind(ReferenceAddUpdateOperation::new(), vec![], &[references[1].clone(), input.clone()])?;
            references[2].write(&references[1].read()?)?;
            context.bind(ReferenceAddUpdateOperation::new(), vec![], &[references[1].clone(), input])?;
            Ok(())
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::scalar(7i32).unwrap()], 1),
            Ok(vec![Array::scalar(14i32).unwrap(), Array::scalar(7i32).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_scratch() {
        let definition = scratch_copy_definition(ArrayType::scalar(DataType::I32), 4);
        let input = Array::scalar(23i32).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_definition_interpret_nested_scratch() {
        let branch = scratch_copy_definition(ArrayType::scalar(DataType::I32), 4);
        let operation = branch.operation().clone();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let predicate = context.lift(TestValue::Array(Array::scalar(true)?))?;
            context.bind(
                ConditionOperation::new(),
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
        // `f8e8m0fnu` cannot represent zero. A complete write must suffice for scratch and write-only storage.
        let r#type = ArrayType::new_static(DataType::F8E8M0FNU, [2]);
        let definition = scratch_copy_definition(r#type.clone(), 1);
        let input = Array::new(r#type.clone(), vec![0x7f, 0x83]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));

        // Initializing only the first element leaves the read of the full scratch array invalid.
        let operation = definition.operation().clone();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let scratch = context.bind(ScratchOperation::new(r#type, 1).unwrap(), vec![], &[])?.remove(0);
            let value = Array::new(ArrayType::scalar(DataType::F8E8M0FNU), vec![0x7f])?;
            let value = context.lift(TestValue::Array(value))?;
            let write = ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Static(0),
            }]);
            context.bind(write, vec![], &[scratch.clone(), value])?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();

        let region = definition.body().entry_region_ref().id();
        assert_eq!(
            definition.interpret(vec![input], 1),
            Err(ProgramError::custom(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            })),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_tile_load_and_tile_store() {
        let source = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let initial = Array::vector(vec![0i32; 5]).unwrap();
        let expected = Array::vector(vec![11i32, 12, 13, 14, 15]).unwrap();
        assert_eq!(masked_tile_definition().interpret(vec![source, initial], 3), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_interpret_async_copy() {
        let (definition, output_type) = strided_copy_definition();
        let input = Array::vector(vec![17i32, 29]).unwrap();
        let expected = Array::from_elements(output_type, &[17i32, 29]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![expected]));
        assert_eq!(input, Array::vector(vec![17i32, 29]).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_async_copy_across_condition() {
        let definition = copy_across_condition_definition(false);
        let input = Array::vector(vec![17i32, 29]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input, Array::scalar(7i32).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_masked_edges() {
        let mapping = tiled_mapping(2, &[0, 1], 2, BoundaryPolicy::Masked);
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

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::matrix(2, 2, vec![true; 4])?))?;
            let other = context.lift(TestValue::Array(Array::matrix(2, 2, vec![-7i32; 4])?))?;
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
    fn test_kernel_definition_interpret_masked_copies() {
        // Empty, singleton, and aligned windows.
        check_masked_copy(&[], &[], &[true], &[]);
        check_masked_copy(&[11], &[7], &[true], &[11]);
        check_masked_copy(&[11], &[7], &[false], &[7]);
        check_masked_copy(&[1, 2, 3, 4], &[10, 20, 30, 40], &[true, false], &[1, 20, 3, 40]);

        // A partial final tile can be fully active, partly active, or entirely inactive.
        let input = [1, 2, 3, 4, 5];
        let initial = [10, 20, 30, 40, 50];
        check_masked_copy(&input, &initial, &[true, true], &input);
        check_masked_copy(&input, &initial, &[true, false, true], &[1, 20, 3, 4, 50]);
        check_masked_copy(&input[..4], &initial[..4], &[false, true, true], &[10, 2, 3, 40]);
        check_masked_copy(&input, &initial, &[false, false, false], &initial);
    }

    #[test]
    fn test_kernel_definition_interpret_masked_edges_without_zero() {
        // Both edge tiles use a data type without zero. Only the padded output exposes the explicit fill value.
        let r#type = ArrayType::new_static(DataType::F8E8M0FNU, [3]);
        let padded_type = ArrayType::new_static(DataType::F8E8M0FNU, [4]);
        let operation = parallel_vector_call(
            2,
            2,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                (r#type.clone(), KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
                (padded_type.clone(), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
            ],
        );

        let tile_type = ArrayType::new_static(DataType::F8E8M0FNU, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, true])?))?;
            let other = context.lift(TestValue::Array(Array::new(tile_type, vec![0x81, 0x81])?))?;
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
        // The input has one valid element in the final window. Both output windows are always in bounds.
        let output_type = ArrayType::new_static(DataType::Boolean, [4]);
        let operation = parallel_vector_call(
            2,
            2,
            vec![
                (ArrayType::new_static(DataType::I32, [3]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                (output_type.clone(), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
                (output_type, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
            ],
        );

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
    }

    #[test]
    fn test_kernel_definition_interpret_transformed_window_mask_placement() {
        // Selecting a row projects tile validity and clears physical layout. The output retains the host memory and the
        // manual variation introduced by the actual input.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap();
        let placed_type = ArrayType::new_static(DataType::I32, [2, 3])
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])))
            .with_sharding(Some(sharding))
            .unwrap();

        let mask_row_sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap();
        let mask_output_type = ArrayType::new_static(DataType::Boolean, [4])
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(Some(mask_row_sharding))
            .unwrap();

        let unsharded_placed_type = placed_type.clone().with_sharding(None).unwrap();
        let unsharded_mask_output_type = mask_output_type.clone().with_sharding(None).unwrap();
        let placed_call = KernelCallOperation::from_windows(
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

        let definition: KernelDefinition = KernelDefinition::trace(placed_call, |(references, _)| {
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
            definition.interpret(vec![placed_input], 2),
            Ok(vec![Array::from_elements(mask_output_type, &[true, true, true, false]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_window_mask_store() {
        // Storing under the window's own mask covers the output and excludes the edge padding.
        let output = ArrayType::new_static(DataType::I32, [3]);
        let operation =
            parallel_vector_call(2, 2, vec![(output, KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked)]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = context.bind(WindowMaskOperation::new(), vec![], &[references[0].clone()])?.remove(0);
            context.bind(MaskedStoreOperation::new(), vec![], &[references[0].clone(), value, mask])?;
            Ok(())
        })
        .unwrap();

        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
    }

    #[test]
    fn test_kernel_definition_interpret_complementary_masked_stores() {
        let output = ArrayType::new_static(DataType::I32, [4]);
        let operation =
            parallel_vector_call(2, 2, vec![(output, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds)]);

        // Keep the negations in the body so that qualification must recognize the complementary masks.
        for complement_first in [false, true] {
            let mut builder: TestBuilder = TestBuilder::new();
            let output = builder.add_input(operation.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(operation.coordinate_types()[0].clone()));
            let first = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            let second = builder.add_constant(TestValue::Array(Array::vector(vec![3i32, 4]).unwrap()));
            let constant = builder.add_constant(TestValue::Array(Array::vector(vec![false, true]).unwrap()));
            let not = ArrayOperation::Not(NotOperation::new());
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
            let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::new(operation.clone(), body).unwrap();
            assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![1i32, 4, 1, 4]).unwrap()]));
        }
    }

    #[test]
    fn test_kernel_definition_interpret_masked_load_uses_fill_for_inactive_and_padded_elements() {
        let operation = parallel_vector_call(
            1,
            4,
            vec![
                (ArrayType::new_static(DataType::I32, [2]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                (ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            ],
        );

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let other = context.lift(TestValue::Array(Array::vector(vec![6i32, 7, 8, 9])?))?;
            let value =
                context.bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask, other])?.remove(0);
            references[1].write(&value)
        })
        .unwrap();

        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2]).unwrap()], 1),
            Ok(vec![Array::vector(vec![1i32, 7, 8, 9]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_masked_swap_preserves_inactive_storage() {
        let r#type = ArrayType::new_static(DataType::I32, [5]);
        let operation = parallel_vector_call(
            2,
            4,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadWrite, BoundaryPolicy::Masked),
                (r#type, KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            ],
        );

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false, true, true])?))?;
            let replacement = context.lift(TestValue::Array(Array::vector(vec![9i32, 10, 11, 12])?))?;
            let other = context.lift(TestValue::Array(Array::vector(vec![-1i32; 4])?))?;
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
        let operation = KernelCallOperation::from_windows(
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

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(TestValue::Array(Array::vector(vec![10i32, 20, 30])?))?;
            let mask = context.lift(TestValue::Array(Array::vector(vec![true, false, true])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();
        let input = Array::vector(vec![1i32, 2, 3]).unwrap();

        // The first point adds 10 and 30 at indices 0 and 2. The second adds only 10 at index 1 because the final
        // active lane falls in padding.
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![Array::vector(vec![11i32, 12, 33]).unwrap()]));
        assert_eq!(input, Array::vector(vec![1i32, 2, 3]).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_swap_on_masked_window_requires_unused_output() {
        // A swap with an unused output lowers to a store, so it can initialize a masked tile without reading padding.
        let r#type = ArrayType::new_static(DataType::I32, [3]);
        let operation = parallel_vector_call(
            2,
            2,
            vec![(r#type.clone(), KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked)],
        );
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![5i32, 7])?))?;
            context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
            Ok(())
        })
        .unwrap();

        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));

        // Using the old value requires an unmasked read even on the partial edge tile.
        let operation = parallel_vector_call(
            2,
            2,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadWrite, BoundaryPolicy::Masked),
                (r#type, KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            ],
        );

        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(TestValue::Array(Array::vector(vec![5i32, 7])?))?;
            let old = context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?.remove(0);
            references[1].write(&old)
        })
        .unwrap();

        let input = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert_eq!(
            definition.interpret(vec![input], 2),
            Err(ProgramError::custom(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_SWAP_OPERATION_NAME,
            }))),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_options() {
        let definition = scalar_addition(DataType::F32);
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
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_caps_tiled_grids() {
        // A proof that avoids enumerating the grid during qualification cannot bypass the debug launch limit.
        let copy = definition(true, false);
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let options = KernelDebugOptions::new().with_maximum_steps(1).without_maximum_steps();
        assert_eq!(copy.interpret_with_options(vec![input.clone()], &options), Ok(vec![input.clone()]));

        let limited = options.with_maximum_programs(3);
        let error = copy.interpret_with_options(vec![input], &limited).unwrap_err();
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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
        // Even an instruction-free condition and loop body consume a step on each region entry.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::I32).into();
        let mut condition = TestBuilder::new();
        condition.add_input(scalar_type.clone());
        let predicate = condition.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let condition = condition
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![predicate], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut loop_body = TestBuilder::new();
        let carry = loop_body.add_input(scalar_type);
        let loop_body = loop_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![carry], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut body = TestBuilder::new();
        let output = body.add_input(call.parameters()[0].body_type());
        let condition = body.import_program(condition);
        let loop_body = body.import_program(loop_body);
        let initial = body.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        let loop_output = body
            .add_instruction(
                WhileOperation::new().with_iteration_bound(100).unwrap(),
                vec![condition, loop_body],
                vec![initial],
                None,
            )
            .unwrap()[0];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loop_output], None)
            .unwrap();
        let body = body.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::new(call, body).unwrap();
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
    fn test_kernel_definition_interpret_with_options_numerical_checks() {
        // Opposite infinities reach the addition when only NaN checks are enabled.
        let definition = scalar_addition(DataType::F32);
        let nan_inputs = vec![Array::scalar(f32::INFINITY).unwrap(), Array::scalar(f32::NEG_INFINITY).unwrap()];
        let nan_error = definition
            .interpret_with_options(nan_inputs, &KernelDebugOptions::new().with_nan_checks(true))
            .unwrap_err();

        assert_eq!(
            nan_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::NaN {
                operation: ADD_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );

        let infinite_inputs = vec![Array::scalar(f32::MAX).unwrap(); 2];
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
    fn test_kernel_definition_interpret_with_options_in_place_updates() {
        let call = update_call();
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

        check_update_diagnostics(&add_update, REFERENCE_ADD_UPDATE_OPERATION_NAME, 1.0);

        let atomic_add_update: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let update = references[1].read()?;
            references[0].context().bind(
                ReferenceAtomicAddUpdateOperation::new(),
                vec![],
                &[references[0].clone(), update],
            )?;
            Ok(())
        })
        .unwrap();

        check_update_diagnostics(&atomic_add_update, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME, 1.0);
    }

    #[test]
    fn test_kernel_definition_interpret_with_options_masked_atomic_update() {
        let masked_atomic: KernelDefinition = KernelDefinition::trace(update_call(), |(references, _)| {
            let context = references[0].context();
            let update = references[1].read()?;
            let mask = context.lift(TestValue::Array(Array::vector(vec![false, true])?))?;
            context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &[references[0].clone(), update, mask])?;
            Ok(())
        })
        .unwrap();

        // The inactive element retains even the NaN payload. Only the active element undergoes a numerical check.
        let inactive = f32::from_bits(0x7fc0_1234);
        let inputs = vec![Array::vector(vec![inactive, 1.0]).unwrap(), Array::vector(vec![2.0f32, 2.0]).unwrap()];
        let options = KernelDebugOptions::new().with_nan_checks(true).with_infinity_checks(true);
        let outputs = masked_atomic.interpret_with_options(inputs, &options).unwrap();
        let bits = outputs[0].elements::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits, vec![inactive.to_bits(), 3.0f32.to_bits()]);
        check_update_diagnostics(&masked_atomic, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME, inactive);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace() {
        let copy = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(1).with_maximum_steps(3);
        let mut trace = Vec::new();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(vec![input.clone()]));

        let expected = vec![
            scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
            scalar_access(REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessMode::Write, 1),
        ];
        assert_eq!(trace, expected);

        // Reusing the collector replaces the old entries and assigns the same local root numbers.
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(vec![input]));
        assert_eq!(trace, expected);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_step_limit() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        let mut trace = Vec::new();

        // The failed write is traced before its step is charged.
        let error = definition
            .interpret_with_trace(
                vec![input],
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
            trace,
            vec![
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
                scalar_access(REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessMode::Write, 1),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_invalid_inputs() {
        let mut trace = vec![scoped_read_entry()];
        assert_eq!(
            definition(false, false).interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            )))),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_program_limit() {
        let copy = definition(true, false);
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let options = KernelDebugOptions::new().with_maximum_programs(4);
        let mut trace = Vec::new();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(vec![input.clone()]));

        let error = copy.interpret_with_trace(vec![input], &options.with_maximum_programs(3), &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 4, maximum: 3 }),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_qualification_failure() {
        // A grid limit takes precedence over the unwritten output. Either failure clears an earlier trace.
        let definition: KernelDefinition = KernelDefinition::trace(float_copy_call(), |_| Ok(())).unwrap();
        let input = Array::scalar(17f32).unwrap();
        let mut trace = vec![scoped_read_entry()];
        let options = KernelDebugOptions::new().with_maximum_programs(0);
        let error = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace).unwrap_err();

        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::ProgramLimit { programs: 1, maximum: 0 }),
        );
        assert_eq!(error.to_string(), "kernel execution requires 1 grid points, exceeding the limit 0");
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());

        trace.push(scoped_read_entry());
        assert_eq!(
            definition.interpret_with_trace(vec![input], &options.with_maximum_programs(1), &mut trace),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 1 })),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_zero_steps() {
        let mut trace = vec![scoped_read_entry()];
        let zero_steps = KernelDebugOptions::new().with_maximum_steps(0);
        let empty_call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0)]).unwrap(),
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

        let empty_definition: KernelDefinition = KernelDefinition::trace(empty_call, |(references, _)| {
            let zero = references[0].context().zeros::<i32>([1])?;
            references[0].write(&zero)
        })
        .unwrap();

        assert_eq!(
            empty_definition.interpret_with_trace(vec![], &zero_steps, &mut trace),
            Ok(vec![Array::vector(Vec::<i32>::new()).unwrap()]),
        );
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());

        // A non-empty launch charges the first region entry before recording any binding.
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        trace.push(scoped_read_entry());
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
    fn test_kernel_definition_interpret_with_trace_coordinate_filter() {
        let options = KernelDebugOptions::new().with_coordinate_filter(vec![2]);
        let copy = definition(true, false);
        let input = Array::vector(vec![10i32, 20, 30, 40]).unwrap();
        let mut trace = Vec::new();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &options, &mut trace), Ok(vec![input.clone()]));
        assert_eq!(trace, vector_copy_trace(2));

        // A point outside the filter can still exhaust the shared step budget.
        let limited = options.clone().with_maximum_steps(5);
        let error = copy.interpret_with_trace(vec![input.clone()], &limited, &mut trace).unwrap_err();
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

        // A filter outside the grid suppresses all entries while preserving the output.
        let absent = options.clone().with_coordinate_filter(vec![4]);
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &absent, &mut trace), Ok(vec![input.clone()]));
        assert_eq!(trace, Vec::<KernelTraceEntry>::new());

        let unfiltered = options.without_coordinate_filter();
        assert_eq!(copy.interpret_with_trace(vec![input.clone()], &unfiltered, &mut trace), Ok(vec![input]));
        assert_eq!(trace, [0, 1, 2, 3].map(vector_copy_trace).concat());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_checks_points_outside_filter() {
        // The NaN at point 1 fails before the collector reaches the requested point.
        let float_type = ArrayType::new_static(DataType::F32, [4]);
        let float_call = parallel_vector_call(
            4,
            1,
            vec![
                (float_type.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
                (float_type, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
            ],
        );
        let float_copy: KernelDefinition =
            KernelDefinition::trace(float_call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let options = KernelDebugOptions::new().with_coordinate_filter(vec![2]);
        let mut trace = Vec::new();
        let error = float_copy
            .interpret_with_trace(
                vec![Array::vector(vec![1f32, f32::NAN, 3.0, 4.0]).unwrap()],
                &options.with_nan_checks(true),
                &mut trace,
            )
            .unwrap_err();

        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::NaN {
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
    fn test_kernel_definition_interpret_with_trace_nan() {
        let definition = scalar_addition(DataType::F32);
        let inputs = vec![Array::scalar(f32::INFINITY).unwrap(), Array::scalar(f32::NEG_INFINITY).unwrap()];
        let mut trace = Vec::new();
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let error = definition.interpret_with_trace(inputs.clone(), &options, &mut trace).unwrap_err();

        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::NaN {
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

        let mut expected = vec![
            scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
            scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 1),
            scalar_binding(ADD_OPERATION_NAME),
        ];
        assert_eq!(trace, expected);

        // With checks disabled, the write executes and publishes the NaN.
        let output = definition.interpret_with_trace(inputs, &KernelDebugOptions::new(), &mut trace).unwrap();
        assert!(output[0].elements::<f32>().unwrap()[0].is_nan());
        expected.push(scalar_access(REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessMode::Write, 2));
        assert_eq!(trace, expected);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_infinity() {
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        let definition = scalar_addition(DataType::F32);
        let inputs = vec![Array::scalar(f32::MAX).unwrap(); 2];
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
            trace,
            vec![
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 1),
                scalar_binding(ADD_OPERATION_NAME),
            ],
        );
        assert_eq!(
            error.to_string(),
            format!("infinity in `{ADD_OPERATION_NAME}` output 0 element 0 of type `f32` at grid point []"),
        );
        assert_eq!(
            definition.interpret_with_trace(inputs, &options.with_infinity_checks(false), &mut trace),
            Ok(vec![Array::scalar(f32::INFINITY).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_inputs() {
        // The first read exposes the offending value before the arithmetic runs.
        let options = KernelDebugOptions::new().with_nan_checks(true);
        let mut trace = Vec::new();
        for (data_type, input) in [
            (DataType::F32, Array::scalar(f32::NAN).unwrap()),
            (DataType::F8E4M3FN, Array::new(ArrayType::scalar(DataType::F8E4M3FN), vec![0x7f]).unwrap()),
            (DataType::C128, Array::scalar(Complex::new(0.0f64, f64::NAN)).unwrap()),
        ] {
            let definition = scalar_addition(data_type);
            let error = definition.interpret_with_trace(vec![input; 2], &options, &mut trace).unwrap_err();
            assert_eq!(
                error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::NaN {
                    operation: REFERENCE_READ_OPERATION_NAME,
                    position: "output",
                    value: 0,
                    element: 0,
                    data_type,
                    coordinate: vec![],
                    provenance: Provenance::unknown(),
                }),
            );
            assert_eq!(trace, vec![scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0)]);
        }

        let definition = scalar_addition(DataType::F32);
        let inputs = vec![Array::scalar(f32::NAN).unwrap(), Array::scalar(1f32).unwrap()];
        let output = definition.interpret_with_trace(inputs, &options.with_nan_checks(false), &mut trace).unwrap();
        assert!(output[0].elements::<f32>().unwrap()[0].is_nan());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_complex_infinity() {
        let definition = scalar_addition(DataType::C128);
        let input = Array::scalar(Complex::new(0f64, f64::NEG_INFINITY)).unwrap();
        let mut trace = Vec::new();
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        let error = definition.interpret_with_trace(vec![input; 2], &options, &mut trace).unwrap_err();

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
        assert_eq!(trace, vec![scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0)]);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_lifted_constants() {
        let options = KernelDebugOptions::new().with_nan_checks(true).with_infinity_checks(true);
        let mut trace = Vec::new();
        let expected = vec![
            scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
            scalar_binding(ADD_OPERATION_NAME),
        ];

        let input = Array::scalar(1f32).unwrap();
        let nan = addition_with_constant(f32::NAN)
            .interpret_with_trace(vec![input.clone()], &options, &mut trace)
            .unwrap_err();

        assert_eq!(
            nan.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::NaN {
                operation: ADD_OPERATION_NAME,
                position: "input",
                value: 1,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(trace, expected);

        let infinity = addition_with_constant(f32::NEG_INFINITY)
            .interpret_with_trace(vec![input], &options, &mut trace)
            .unwrap_err();

        assert_eq!(
            infinity.downcast_custom::<KernelInterpretationError>(),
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
        assert_eq!(trace, expected);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_skips_async_copy_storage() {
        let operation = float_copy_call();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
            trace,
            vec![
                KernelTraceEntry {
                    accesses: vec![
                        KernelTraceAccess {
                            input: 0,
                            mode: ReferenceAccessMode::Read,
                            root: 0,
                            path: "/slice(axes=[])".to_owned(),
                        },
                        KernelTraceAccess {
                            input: 1,
                            mode: ReferenceAccessMode::Write,
                            root: 1,
                            path: "/slice(axes=[])".to_owned(),
                        },
                    ],
                    ..scalar_binding(ASYNC_COPY_OPERATION_NAME)
                },
                KernelTraceEntry {
                    accesses: vec![KernelTraceAccess {
                        input: 0,
                        mode: ReferenceAccessMode::Consume,
                        root: 2,
                        path: String::new(),
                    }],
                    pending_copies: vec![2],
                    ..scalar_binding(WAIT_OPERATION_NAME)
                },
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_nan_skips_dead_swaps() {
        let input = Array::vector(vec![f32::NAN, 1.0f32]).unwrap();
        let updated = Array::vector(vec![3.0f32, 3.0f32]).unwrap();
        let options = KernelDebugOptions::new().with_nan_checks(true);
        for (masked, operation) in [(false, REFERENCE_SWAP_OPERATION_NAME), (true, MASKED_SWAP_OPERATION_NAME)] {
            // A dead swap only writes, so the NaN in the old storage stays unobserved.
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

            // With the old value live, the first swap returns the NaN and fails the check.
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
                Some(&KernelInterpretationError::NaN {
                    operation,
                    position: "output",
                    value: 0,
                    element: 0,
                    data_type: DataType::F32,
                    coordinate: vec![0],
                    provenance: Provenance::unknown(),
                }),
            );
            assert_eq!(
                trace,
                vec![KernelTraceEntry {
                    coordinate: vec![0],
                    accesses: vec![KernelTraceAccess {
                        input: 0,
                        mode: ReferenceAccessMode::ReadWrite,
                        root: 0,
                        path: "/slice(axes=[0:1])".to_owned(),
                    }],
                    ..scalar_binding(operation)
                }],
            );
        }
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_failed_selection() {
        // Resolving the second read fails after the attempted binding is recorded and charged.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [0]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let scope = ProvenanceScope::new("select element");
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
            trace,
            vec![
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
                KernelTraceEntry {
                    provenance: Provenance::scope(scope.clone(), Provenance::unknown()),
                    ..scalar_binding(REFERENCE_READ_OPERATION_NAME)
                },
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
    fn test_kernel_definition_interpret_rejects_exchange_points() {
        let definition = KernelDefinition::<TestExtension>::trace(float_copy_call(), |(references, _)| {
            let operation = KernelOperation::Extension(TestExtension::Exchange { publish: 0, receive: 1 });
            references[1].context().bind(operation, vec![], &[references[1].clone()]).map(drop)
        })
        .unwrap();
        let expected = Err(ProgramError::UnsupportedOperation {
            message: "a kernel with exchange points requires `PeerProtocol::interpret`".to_owned(),
        });
        let inputs = vec![Array::scalar(3.0f32).unwrap()];
        assert_eq!(definition.interpret(inputs.clone(), 1), expected);

        let mut trace = Vec::new();
        assert_eq!(definition.interpret_with_trace(inputs, &KernelDebugOptions::new(), &mut trace), expected);
        assert!(trace.is_empty());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_qualifies_operations_bound_by_rules() {
        // The extension binds a subtraction through its driver. Nested bindings use the same replay checks.
        let call = float_copy_call();
        let definition = KernelDefinition::<TestExtension>::trace(call, |(references, _)| {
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
            trace,
            vec![
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
                scalar_binding("test_rebinding"),
                scalar_binding(SUB_OPERATION_NAME),
                scalar_access(REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessMode::Write, 1),
            ],
        );

        // The region entry, read and extension consume the three available steps.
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
            Some(&KernelInterpretationError::NaN {
                operation: SUB_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
        assert_eq!(
            trace,
            vec![
                scalar_access(REFERENCE_READ_OPERATION_NAME, ReferenceAccessMode::Read, 0),
                scalar_binding("test_rebinding"),
                scalar_binding(SUB_OPERATION_NAME),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_malformed_rule_binding() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = TestBuilder::<TraceExtension>::new();
        let malformed = KernelOperation::Extension(TraceExtension::MalformedRead);
        builder.add_instruction(malformed, vec![], vec![], None).unwrap();
        let body = builder.build(vec![], vec![], vec![]).unwrap();

        let definition = KernelDefinition::new(call, body).unwrap();
        let mut trace = Vec::new();
        assert_eq!(
            definition.interpret_with_trace(vec![], &KernelDebugOptions::new(), &mut trace),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{REFERENCE_READ_OPERATION_NAME}` declares reference access at input 0 but has only 0 \
                 inputs",
            ))),
        );
        assert_eq!(trace, vec![scalar_binding("test_malformed"), scalar_binding(REFERENCE_READ_OPERATION_NAME)]);
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_rule_region_swaps() {
        // The private swap and the first body instruction share an index but belong to different arenas. Lowering a
        // dead body swap must leave the private swap live.
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        for dead_swap in [false, true] {
            let definition = KernelDefinition::<TraceExtension>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let value = context.lift(TestValue::Array(Array::scalar(5i32)?))?;
                if dead_swap {
                    context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?;
                } else {
                    references[0].write(&value)?;
                }

                let swap = KernelOperation::Extension(TraceExtension::PrivateSwap);
                let old = context.bind(swap, vec![], &[])?.remove(0);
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
        // Dimension arithmetic forces type identity renaming to clone the branches into another arena. These branches
        // still belong to the verified body, so their dead swaps must still lower to stores.
        let mapping = tiled_mapping(1, &[0], 2, BoundaryPolicy::Masked);
        let r#type = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping).unwrap()],
        )
        .unwrap();

        let branches = [[5i32, 7], [11, 13]].map(|values| {
            let mut branch: TestBuilder = TestBuilder::new();
            let reference = branch.add_input(call.parameters()[0].body_type());
            let replacement = branch.add_constant(TestValue::Array(Array::vector(values.to_vec()).unwrap()));
            branch
                .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, replacement], None)
                .unwrap();
            branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap()
        });

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let coordinate_type = <&DimensionType>::try_from(coordinates[0].r#type().as_ref()).unwrap().clone();
            let two = DimensionValue::constant(2)?;
            let two_value = context.lift(TestValue::Dimension(two.clone()))?;
            let start = context
                .bind(
                    DimensionMulOperation::new(&coordinate_type, two.r#type().as_ref())?,
                    vec![],
                    &[coordinates[0].clone(), two_value],
                )?
                .remove(0);
            let zero = context.lift(TestValue::Dimension(DimensionValue::constant(0)?))?;
            let first =
                context.bind(CompareOperation::new(ComparisonDirection::Equal), vec![], &[start, zero])?.remove(0);
            context.bind(ConditionOperation::new(), branches.to_vec(), &[first, references[0].clone()])?;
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
    fn test_kernel_definition_interpret_with_trace_storage_without_zero() {
        let r#type = ArrayType::new_static(DataType::F8E8M0FNU, [2]);
        let definition = scratch_copy_definition(r#type.clone(), 1);
        let input = Array::new(r#type, vec![0x7f, 0x83]).unwrap();
        let mut trace = vec![];

        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(vec![input]),
        );
        assert_eq!(
            trace.iter().map(KernelTraceEntry::operation).collect::<Vec<_>>(),
            vec![
                SCRATCH_OPERATION_NAME,
                REFERENCE_READ_OPERATION_NAME,
                REFERENCE_WRITE_OPERATION_NAME,
                REFERENCE_READ_OPERATION_NAME,
                REFERENCE_WRITE_OPERATION_NAME,
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_masked_tile() {
        // The final grid point uses a partial tile. Filtering the trace still executes the full grid.
        let definition = masked_tile_definition();
        let source = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let initial = Array::vector(vec![0i32; 5]).unwrap();
        let expected = Array::vector(vec![11i32, 12, 13, 14, 15]).unwrap();
        let options = KernelDebugOptions::new().with_coordinate_filter(vec![2]);

        let mut trace = vec![];
        assert_eq!(definition.interpret_with_trace(vec![source, initial], &options, &mut trace), Ok(vec![expected]));
        assert_eq!(
            trace.iter().map(|entry| (entry.coordinate().to_vec(), entry.operation())).collect::<Vec<_>>(),
            vec![
                (vec![2], DIMENSION_MUL_OPERATION_NAME),
                (vec![2], TILE_LOAD_OPERATION_NAME),
                (vec![2], ADD_OPERATION_NAME),
                (vec![2], TILE_STORE_OPERATION_NAME),
            ],
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_async_copy() {
        let (definition, output_type) = strided_copy_definition();
        let input = Array::vector(vec![17i32, 29]).unwrap();
        let expected = Array::from_elements(output_type, &[17i32, 29]).unwrap();
        let mut trace = vec![];

        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(vec![expected]),
        );
        assert_eq!(
            trace.iter().map(|entry| (entry.operation(), entry.pending_copies().to_vec())).collect::<Vec<_>>(),
            vec![(ASYNC_COPY_OPERATION_NAME, vec![]), (WAIT_OPERATION_NAME, vec![2])],
        );
        assert_eq!(
            trace[1].accesses(),
            &[KernelTraceAccess { input: 0, mode: ReferenceAccessMode::Consume, root: 2, path: String::new() }],
        );
        assert_eq!(input, Array::vector(vec![17i32, 29]).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_with_trace_async_copy_across_condition() {
        let definition = copy_across_condition_definition(true);
        let input = Array::vector(vec![17i32, 29]).unwrap();
        let mut trace = vec![];
        assert_eq!(
            definition.interpret_with_trace(vec![input.clone()], &KernelDebugOptions::new(), &mut trace),
            Ok(vec![input, Array::scalar(5i32).unwrap()]),
        );

        // The token remains pending inside the selected branch and until the wait consumes it.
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
    fn test_kernel_definition_interpret_with_trace_sequential_pending_copies() {
        let call = KernelCallOperation::new(Grid::new(vec![GridAxis::sequential(2)]).unwrap(), vec![]).unwrap();
        let definition = KernelDefinition::<ReplayExtension>::trace(call, |(_, coordinates)| {
            coordinates[0].context().bind(
                KernelOperation::Extension(ReplayExtension::LeakingCopy),
                vec![],
                &coordinates,
            )?;
            Ok(())
        })
        .unwrap();

        // Both paths must report the pending copy before entering the second grid point.
        let options = KernelDebugOptions::new();
        let mut trace = Vec::new();
        let expected =
            Err(ProgramError::custom(KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![0] }));

        assert_eq!(definition.interpret_with_trace(vec![], &options, &mut trace), expected);
        assert_eq!(
            trace.iter().map(|entry| (entry.coordinate(), entry.operation())).collect::<Vec<_>>(),
            vec![(&[0usize][..], ReplayExtension::LeakingCopy.name()), (&[0usize][..], ASYNC_COPY_OPERATION_NAME)],
        );

        let interleavings = definition.interpret_interleavings(vec![], &options, 1).unwrap();
        assert_eq!(interleavings.len(), 1);
        assert_eq!(interleavings[0].result(), &expected);
        assert_eq!(interleavings[0].trace(), trace.as_slice());
    }

    #[test]
    fn test_kernel_parameter_window_transform() {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(3usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();

        let parameter = &call.parameters()[0];
        assert_eq!(
            parameter.window_transform(&[1]),
            Ok(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 1, 1)] }),
        );

        // A valid coordinate can select an invalid window. An invalid coordinate fails before the mapping runs.
        let window = parameter.window_transform(&[2]).unwrap_err();
        assert_eq!(
            window.downcast_custom::<BlockMappingError>(),
            Some(&BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 3, extent: 2 }),
        );

        let coordinate = parameter.window_transform(&[3]).unwrap_err();
        assert_eq!(
            coordinate.downcast_custom::<DimensionError>(),
            Some(&DimensionError::BindingOutOfBounds {
                variable: "grid_axis_0".to_owned(),
                value: 3,
                bounds: DimensionBounds::non_negative(Some(3)).unwrap(),
            }),
        );
    }

    #[test]
    fn test_kernel_call_operation_interpret() {
        let definition = definition(true, true);
        let (_, program) = TracingContext::<TestValue, KernelOperation>::trace(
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
            TestValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
            TestValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap()),
        ];
        let expected = vec![TestValue::Array(Array::vector(vec![6i32, 8, 10, 12]).unwrap())];
        assert_eq!(program.interpret(inputs.clone()), Ok(expected.clone()));

        let (_, replayed) = TracingContext::<TestValue, KernelOperation>::trace(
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
        // Only the prefetch varies along the manual axis. Its placement must survive specialization into a constant.
        let definition = scalar_prefetch_definition(DataType::I32, DimensionBounds::non_negative(Some(4)).unwrap());
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(["x"]).unwrap();
        let input_type = ArrayType::scalar(DataType::I32).with_sharding(Some(sharding)).unwrap();
        let input = TestValue::Array(Array::from_elements(input_type.clone(), &[3i32]).unwrap());

        let expected = vec![input.clone()];
        let input_type = ArrayIrType::Array(input_type);
        assert_eq!(
            definition.operation().output_types_for(std::slice::from_ref(&input_type)),
            Ok(vec![input_type.clone()]),
        );

        let context = TestEagerContext::<NoKernelExtension>::new();
        assert_eq!(
            context.bind(definition.operation().clone(), vec![definition.body().clone()], std::slice::from_ref(&input)),
            Ok(expected.clone()),
        );

        // The enclosing program also checks the output against its declared type.
        let mut builder = TestBuilder::new();
        let input_id = builder.add_input(input_type);
        let region = builder.import_region(definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![input_id], None)
            .unwrap()
            .to_vec();

        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(program.interpret(vec![input]), Ok(expected));
    }

    #[test]
    fn test_kernel_call_operation_interpret_prefetch_bounds() {
        // Signed negative and unsigned out-of-range values fail before qualification or allocation.
        let bounded = DimensionBounds::non_negative(Some(4)).unwrap();
        let mut cases = vec![
            (
                bounded,
                Array::scalar(-1i32).unwrap(),
                DimensionError::RequirementViolation {
                    message: format!(
                        "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `offset` = -1 is outside its \
                         declared bounds [0, 4)",
                    ),
                },
            ),
            (
                bounded,
                Array::scalar(u64::MAX).unwrap(),
                DimensionError::RequirementViolation {
                    message: format!(
                        "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `offset` = {} is outside its \
                         declared bounds [0, 4)",
                        u64::MAX,
                    ),
                },
            ),
        ];

        // Unbounded dimensions still have to fit the backend width when the host admits larger values.
        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            cases.push((
                DimensionBounds::unbounded(),
                Array::scalar(u64::try_from(value).unwrap()).unwrap(),
                DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
            ));
        }

        // Direct interpretation and replay of an enclosing program must report the same dimension error.
        for (bounds, input, error) in cases {
            let definition = scalar_prefetch_definition(input.r#type().data_type(), bounds);
            let (_, program) = TracingContext::<TestValue, KernelOperation>::trace(
                |inputs: Vec<_>| {
                    inputs[0].context().bind(definition.operation().clone(), vec![definition.body().clone()], &inputs)
                },
                definition.operation().input_types(),
            )
            .unwrap();

            let expected = ProgramError::custom(KernelError::Program(ProgramError::from(error)));
            assert_eq!(definition.interpret(vec![input.clone()], 1), Err(expected.clone()));
            assert_eq!(program.interpret(vec![TestValue::Array(input)]), Err(expected));
        }
    }

    #[test]
    fn test_kernel_context_validate_numerics() {
        let mut context = test_context::<NoKernelExtension>();
        let state = Rc::get_mut(&mut context.state).unwrap();
        state.nan_checks = true;
        state.infinity_checks = true;

        // The imaginary NaN precedes the real infinity in logical order, but follows it in physical storage.
        let r#type =
            ArrayType::new_static(DataType::C64, [2, 2]).with_layout(Layout::Strided(StridedLayout::new(vec![8, 16])));
        let elements = [
            Complex::new(1.0f32, 0.0),
            Complex::new(2.0, f32::NAN),
            Complex::new(f32::INFINITY, 0.0),
            Complex::new(4.0, 0.0),
        ];

        let values = [TestValue::Array(Array::from_elements(r#type, &elements).unwrap())];
        assert_eq!(
            context.validate_numerics(REFERENCE_READ_OPERATION_NAME, "output", &values, None),
            Err(ProgramError::custom(KernelInterpretationError::NaN {
                operation: REFERENCE_READ_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 1,
                data_type: DataType::C64,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            })),
        );

        let mask = [true, false, true, false];
        assert_eq!(
            context.validate_numerics(MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME, "output", &values, Some(&mask)),
            Err(ProgramError::custom(KernelInterpretationError::Infinity {
                operation: MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 2,
                data_type: DataType::C64,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            })),
        );
    }

    #[test]
    fn test_kernel_context_replay_region() {
        let outer = definition(false, false);
        let context = context_with_references::<NoKernelExtension>(outer.references());
        let instruction = InstructionId::new(outer.body().entry_region_ref().id(), 0);
        context.state.instruction.set(Some(instruction));
        let source = ArrayReference::new(Array::scalar(11i32).unwrap());
        let destination = ArrayReference::new(Array::scalar(0i32).unwrap());

        // Completing a copy in its own region publishes the data and restores the enclosing instruction.
        assert_eq!(replay_copy_region(&context, source, destination.clone(), true), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::scalar(11i32).unwrap()));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(context.state.instruction.get(), Some(instruction));
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);
    }

    #[test]
    fn test_kernel_context_replay_region_invalid_inputs() {
        let outer = definition(false, false);
        let context = context_with_references::<NoKernelExtension>(outer.references());
        let region = outer.body().entry_region_ref();
        let instruction = InstructionId::new(region.id(), 0);
        context.state.instruction.set(Some(instruction));

        // Even a failure before the first instruction must restore the enclosing scope.
        assert_eq!(
            context.replay_region(region, vec![], true),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        );
        assert_eq!(context.state.instruction.get(), Some(instruction));
        assert_eq!(context.state.region_scope.get(), 0);
    }

    #[test]
    fn test_kernel_context_replay_region_outer_wait() {
        let context = test_context::<NoKernelExtension>();
        let source = TestValue::Reference(ArrayReference::new(Array::scalar(11i32).unwrap()));
        let destination = ArrayReference::new(Array::scalar(0i32).unwrap());
        let inputs = [source, TestValue::Reference(destination.clone())];
        let reference = start_copy(&context, AsyncCopyOperation::new(), &inputs);
        let token = TestValue::Reference(reference.clone());

        // A wait in the child must leave the copy pending in its original scope.
        assert_eq!(
            replay_completion_region(&context, KernelOperation::Wait(WaitOperation), token.clone()),
            Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation: WAIT_OPERATION_NAME,
                token: reference.id(),
            })),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert_eq!(context.state.pending_copies.borrow()[&reference.id()].region_scope, 0);
        assert_eq!(destination.read(), Ok(Array::scalar(0i32).unwrap()));
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::scalar(11i32).unwrap()));
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_replay_region_outer_commit() {
        let context = test_context::<TestExtension>();
        let (token, destination) = pending_update(&context, true);
        let TestValue::Reference(reference) = &token else { unreachable!() };
        let commit = KernelOperation::Extension(TestExtension::Commit { strict: true });
        let wait = KernelOperation::Extension(TestExtension::Wait { strict: true });

        // A nested commit of the right protocol still cannot satisfy the parent's required commit.
        assert_eq!(
            replay_completion_region(&context, commit.clone(), token.clone()),
            Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation: "test_commit",
                token: reference.id(),
            })),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);
        assert_incompatible_completion(&context, wait.clone(), &token);
        assert_eq!(context.bind(commit, vec![], std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(context.bind(wait, vec![], &[token]), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[destination]),
            Ok(vec![TestValue::Array(Array::vector(vec![3i32, 5]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_replay_region_pending_copies() {
        let outer = definition(false, false);
        let context = context_with_references::<NoKernelExtension>(outer.references());
        let source = ArrayReference::new(Array::scalar(17i32).unwrap());
        let destination = ArrayReference::new(Array::scalar(0i32).unwrap());
        let inputs = [TestValue::Reference(source.clone()), TestValue::Reference(destination.clone())];
        let token = TestValue::Reference(start_copy(&context, AsyncCopyOperation::new(), &inputs));

        // Only the child's pending copy counts against region exit. The enclosing instruction and scope survive.
        let instruction = InstructionId::new(outer.body().entry_region_ref().id(), 0);
        context.state.instruction.set(Some(instruction));
        let child_destination = ArrayReference::new(Array::scalar(0i32).unwrap());

        assert_eq!(
            replay_copy_region(&context, source, child_destination.clone(), false),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![] })),
        );
        assert_eq!(context.state.instruction.get(), Some(instruction));
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);
        assert_eq!(context.state.pending_copies.borrow().len(), 2);
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::scalar(17i32).unwrap()));
        assert_eq!(child_destination.read(), Ok(Array::scalar(0i32).unwrap()));
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert_eq!(context.state.pending_copies.borrow().values().next().unwrap().region_scope, 1);
    }

    #[test]
    fn test_kernel_context_replay_region_sibling_scopes() {
        let context = test_context::<ReplayExtension>();
        let destination = ArrayReference::new(Array::scalar(0i32).unwrap());
        let captured = Rc::new(RefCell::new(None));
        let copy = ReplayExtension::CapturedCopy { destination: destination.clone(), token: captured.clone() };
        let mut builder = TestBuilder::<ReplayExtension>::new();
        builder.add_instruction(KernelOperation::Extension(copy), vec![], vec![], None).unwrap();
        let first = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![], vec![]).unwrap();

        assert_eq!(
            context.replay_region(first.entry_region_ref(), vec![], false),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopies { count: 1, coordinate: vec![] })),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 1);

        let token = captured.borrow_mut().take().unwrap();
        let TestValue::Reference(reference) = &token else { unreachable!() };
        let id = reference.id();

        // Each sibling gets a fresh scope. It cannot complete the leaked copy or read its reserved destination.
        assert_eq!(
            replay_completion_region(&context, KernelOperation::Wait(WaitOperation), token),
            Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation: WAIT_OPERATION_NAME,
                token: id,
            })),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 2);

        let mut builder = TestBuilder::<ReplayExtension>::new();
        let input = builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))));
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
        let read = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert_eq!(
            context.replay_region(read.entry_region_ref(), vec![TestValue::Reference(destination)], false),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: id,
            })),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 3);

        // The same read succeeds on unrelated storage, even though the first sibling's copy remains pending.
        let other = TestValue::Reference(ArrayReference::new(Array::scalar(23i32).unwrap()));
        assert_eq!(
            context.replay_region(read.entry_region_ref(), vec![other], false),
            Ok(vec![TestValue::Array(Array::scalar(23i32).unwrap())]),
        );
        assert_eq!(context.state.region_scope.get(), 0);
        assert_eq!(context.state.next_region_scope.get(), 4);
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert_eq!(context.state.pending_copies.borrow()[&id].region_scope, 1);
    }

    #[test]
    fn test_kernel_context_replay_region_freezes_local_allocation() {
        let context = test_context::<NoKernelExtension>();
        let value = TestValue::Array(Array::scalar(5i32).unwrap());
        let mut builder = TestBuilder::new();
        let input = builder.add_input(value.r#type().into_owned());
        let local = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![input], None).unwrap()[0];
        let output = builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![local], None).unwrap()[0];
        let region = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert_eq!(context.replay_region(region.entry_region_ref(), vec![value.clone()], false), Ok(vec![value]));
        assert!(context.state.region_allocations.borrow().is_empty());
        assert!(context.state.seen_roots.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_replay_region_cannot_freeze_parent_allocation() {
        let context = test_context::<NoKernelExtension>();
        let value = TestValue::Array(Array::scalar(5i32).unwrap());
        let reference =
            context.bind(ReferenceNewOperation::new(), vec![], std::slice::from_ref(&value)).unwrap().remove(0);

        let mut builder = TestBuilder::new();
        let input = builder.add_input(reference.r#type().into_owned());
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![input], None).unwrap();
        let region = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();
        let error = ProgramError::MalformedProgram(format!(
            "`{REFERENCE_FREEZE_OPERATION_NAME}` cannot consume a reference allocated in an enclosing region",
        ));

        assert_eq!(
            context.replay_region(region.entry_region_ref(), vec![reference.clone()], false),
            Err(error.clone()),
        );
        assert_eq!(context.bind(ReferenceFreezeOperation::new(), vec![], &[reference]), Ok(vec![value]));

        // A rule can supply a handle directly, without binding an allocation through the context.
        let supplied = ArrayReference::new(Array::scalar(7i32).unwrap());
        assert_eq!(
            context.replay_region(region.entry_region_ref(), vec![TestValue::Reference(supplied.clone())], false),
            Err(error),
        );
        assert_eq!(supplied.read(), Ok(Array::scalar(7i32).unwrap()));
    }

    #[test]
    fn test_kernel_context_replay_region_cannot_release_parent_scratch() {
        let context = test_context::<TestExtension>();
        let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
        let reference = context.bind(scratch, vec![], &[]).unwrap().remove(0);
        let mut builder = TestBuilder::<TestExtension>::new();
        let input = builder.add_input(reference.r#type().into_owned());
        builder
            .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![input], None)
            .unwrap();
        let region = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();

        // The nested region must fail before the extension's release rule can run.
        assert_eq!(
            context.replay_region(region.entry_region_ref(), vec![reference.clone()], false),
            Err(ProgramError::MalformedProgram(
                "`test_release` cannot consume a reference allocated in an enclosing region".to_owned(),
            )),
        );

        let value = TestValue::Array(Array::scalar(7i32).unwrap());
        assert_eq!(
            context.bind(ReferenceWriteOperation::new(), vec![], &[reference.clone(), value.clone()]),
            Ok(vec![]),
        );
        assert_eq!(context.bind(ReferenceFreezeOperation::new(), vec![], &[reference]), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_context_replay_region_reclaims_extension_allocations() {
        for read_uninitialized in [false, true] {
            let context = test_context::<AllocationExtension>();
            let storage = Array::uninitialized(ArrayType::new_static(DataType::I32, [2])).unwrap();
            let reference = ArrayReference::new(storage);
            let mut builder = TestBuilder::<AllocationExtension>::new();
            let allocate = KernelOperation::Extension(AllocationExtension::Allocate(Some(reference.clone())));
            let local = builder.add_instruction(allocate, vec![], vec![], None).unwrap()[0];

            let expected = if read_uninitialized {
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![local], None).unwrap();
                Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                    operation: REFERENCE_READ_OPERATION_NAME,
                }))
            } else {
                Ok(vec![])
            };
            let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![], vec![]).unwrap();

            // A later failure must still retire the storage. Keep the identity so the extension cannot reuse it.
            assert_eq!(context.replay_region(program.entry_region_ref(), vec![], false), expected);
            assert_eq!(reference.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
            assert!(context.state.initialization.borrow().is_empty());
            assert!(context.state.region_allocations.borrow().is_empty());
            assert_eq!(*context.state.seen_roots.borrow(), BTreeSet::from([reference.id()]));
        }
    }

    #[test]
    fn test_kernel_context_release_region_allocations() {
        let context = test_context::<NoKernelExtension>();
        let mut builder = TestBuilder::new();
        let scalar = ArrayType::scalar(DataType::I32);
        builder
            .add_instruction(ScratchOperation::new(scalar.clone(), 4).unwrap(), vec![], vec![], None)
            .unwrap();
        builder.add_instruction(ZeroOperation::new(scalar), vec![], vec![], None).unwrap();
        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![], vec![]).unwrap();
        let interpreter = RegionInterpreter::new(context.clone(), program.entry_region_ref(), vec![]).unwrap();

        // Tracking is weak. The unused scratch storage drops at the end of its producing step, before region exit.
        let interpreter = interpreter.step().unwrap();
        assert_eq!(context.state.region_allocations.borrow().len(), 1);
        assert!(!context.state.region_allocations.borrow()[0].1.is_alive());
        assert_eq!(interpreter.step().unwrap().finish(), Ok(vec![]));
        assert_eq!(context.release_region_allocations(0, None), Ok(()));
        assert_scratch_reclaimed(&context);
    }

    #[test]
    fn test_kernel_context_release_region_allocations_returned_scratch() {
        let context = test_context::<NoKernelExtension>();
        let mut builder = TestBuilder::new();
        let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
        let output = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![], vec![Placeholder]).unwrap();

        // Returning scratch from the region transfers it to the enclosing scope, including its initialization state.
        let outputs = context.replay_region(program.entry_region_ref(), vec![], false).unwrap();
        let [TestValue::Reference(reference)] = outputs.as_slice() else { panic!("expected one scratch reference") };
        let view = reference
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();

        assert!(reference.lock_storage().is_ok());
        assert!(context.state.initialization.borrow().contains_key(&reference.id()));
        assert!(context.state.seen_roots.borrow().contains(&reference.id()));
        assert_eq!(
            context
                .state
                .region_allocations
                .borrow()
                .iter()
                .map(|(scope, root, _)| (*scope, root.id()))
                .collect::<Vec<_>>(),
            vec![(0, reference.id())],
        );

        // Exiting the enclosing scope invalidates both the returned handle and its views.
        assert_eq!(context.release_region_allocations(0, None), Ok(()));
        assert_eq!(reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
        assert_eq!(reference.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert_eq!(view.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert_scratch_reclaimed(&context);
    }

    #[test]
    fn test_kernel_context_release_region_allocations_poisoned_scratch() {
        let context = test_context::<NoKernelExtension>();
        let TestValue::Reference(poisoned) = scratch_vector(&context) else { unreachable!() };
        let TestValue::Reference(following) = scratch_vector(&context) else { unreachable!() };
        poisoned
            .lock_storage()
            .unwrap()
            .wait_until_ready()
            .unwrap()
            .take()
            .unwrap()
            .1
            .poison("test execution poisoned");

        // A lifecycle error on one root must still allow the remaining allocations to be reclaimed.
        assert_eq!(
            context.release_region_allocations(0, None),
            Err(ProgramError::custom(ReferenceError::ExecutionPoisoned {
                reason: "test execution poisoned".to_owned(),
            })),
        );
        assert_eq!(following.read(), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert_scratch_reclaimed(&context);
    }

    #[test]
    fn test_kernel_context_release_region_allocations_scheduled() {
        let (definition, state) = scheduled_scratch_definition(false);
        let interleavings = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 10).unwrap();
        assert_eq!(interleavings.len(), 6);

        let expected = Ok(vec![Array::vector(vec![42i32, 42]).unwrap()]);
        for execution in &interleavings {
            assert_eq!(execution.result(), &expected);
        }

        // Each interleaving executes both grid points and both of their nested branches.
        assert_eq!(state.invocations.get(), 12);
        state.assert_released(12);
    }

    #[test]
    fn test_kernel_context_release_region_allocations_scheduled_failure() {
        let (definition, state) = scheduled_scratch_definition(true);
        let interleavings = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 10).unwrap();
        assert_eq!(interleavings.len(), 6);

        let expected = Err(ProgramError::UnsupportedOperation { message: "injected scheduled failure".to_owned() });
        for execution in &interleavings {
            assert_eq!(execution.result(), &expected);
        }

        // The second point to start fails before allocating. The first point may still be mid-execution.
        assert_eq!(state.invocations.get(), 12);
        state.assert_released(6);
    }

    #[test]
    fn test_kernel_context_bind() {
        // Bind a read while a dead swap is the active body instruction. Even a read must clear that instruction so a
        // later, dynamically bound swap returns its old value instead of inheriting the store lowering.
        let (context, instruction) = dead_swap_context(false);
        context.state.instruction.set(Some(instruction));
        let initial = Array::vector(vec![99i32]).unwrap();
        let replacement = Array::vector(vec![7i32]).unwrap();
        let target = ArrayReference::new(initial.clone());
        let reference = TestValue::Reference(target.clone());

        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&reference)),
            Ok(vec![TestValue::Array(initial.clone())]),
        );
        assert_eq!(context.state.instruction.get(), None);
        assert_eq!(
            context.bind(ReferenceSwapOperation::new(), vec![], &[reference, TestValue::Array(replacement.clone())]),
            Ok(vec![TestValue::Array(initial)]),
        );
        assert_eq!(target.read(), Ok(replacement));
    }

    #[test]
    fn test_kernel_context_bind_lowered_swap_preserves_reported_name() {
        let replacement = TestValue::Array(Array::vector(vec![7i32]).unwrap());
        let mask = TestValue::Array(Array::vector(vec![true]).unwrap());
        let other = TestValue::Array(Array::vector(vec![0i32]).unwrap());

        for (operation, tail_inputs, expected_name) in [
            (
                KernelOperation::<NoKernelExtension>::from(ReferenceSwapOperation::new()),
                vec![replacement.clone()],
                REFERENCE_SWAP_OPERATION_NAME,
            ),
            (
                KernelOperation::MaskedSwap(MaskedSwapOperation::new()),
                vec![replacement, mask, other],
                MASKED_SWAP_OPERATION_NAME,
            ),
        ] {
            let (mut context, instruction) = dead_swap_context(matches!(operation, KernelOperation::MaskedSwap(_)));
            let read_only = ArrayReference::new(Array::vector(vec![10i32]).unwrap());
            let source = ArrayReference::new(Array::vector(vec![11i32]).unwrap());
            let destination = ArrayReference::new(Array::vector(vec![0i32]).unwrap());
            let trace = Rc::new(RefCell::new(KernelTraceState::default()));
            let state = Rc::get_mut(&mut context.state).unwrap();
            state.parameter_roots.insert(read_only.id(), ParameterRootAccess::ReadOnly);
            state.seen_roots.borrow_mut().insert(read_only.id());
            state.trace = Some(trace.clone());

            let token = context
                .bind(
                    AsyncCopyOperation::new(),
                    vec![],
                    &[TestValue::Reference(source), TestValue::Reference(destination.clone())],
                )
                .unwrap()
                .remove(0);
            let TestValue::Reference(token_reference) = &token else { unreachable!() };
            let token_id = token_reference.id();

            // Both failures should name the swap but report its effective access as a write.
            let mut inputs = vec![TestValue::Reference(destination.clone())];
            inputs.extend(tail_inputs);
            context.state.instruction.set(Some(instruction));

            assert_eq!(
                context.bind(operation.clone(), vec![], &inputs),
                Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                    operation: expected_name,
                    token: token_id,
                })),
            );
            assert_eq!(context.state.instruction.get(), None);

            inputs[0] = TestValue::Reference(read_only.clone());
            context.state.instruction.set(Some(instruction));
            assert_eq!(
                context.bind(operation, vec![], &inputs),
                Err(ProgramError::MalformedProgram(format!(
                    "`{expected_name}` cannot mutate a read-only kernel parameter reference",
                ))),
            );
            assert_eq!(context.state.instruction.get(), None);
            assert_eq!(read_only.read(), Ok(Array::vector(vec![10i32]).unwrap()));
            assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
            assert_eq!(destination.read(), Ok(Array::vector(vec![11i32]).unwrap()));

            let trace = trace.borrow();
            assert_eq!(trace.entries.len(), 4);

            for (entry, root) in [(&trace.entries[1], destination.id()), (&trace.entries[2], read_only.id())] {
                assert_eq!(entry.operation(), expected_name);
                assert_eq!(
                    entry.accesses(),
                    &[KernelTraceAccess {
                        input: 0,
                        mode: ReferenceAccessMode::Write,
                        root: trace.roots[&root],
                        path: String::new(),
                    }],
                );
                assert_eq!(entry.pending_copies(), &[trace.roots[&token_id]]);
            }
        }
    }

    #[test]
    fn test_kernel_context_bind_rejects_oversized_constant() {
        let context = test_context::<NoKernelExtension>();
        let output =
            ArrayType::new_static(DataType::U8, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        assert_eq!(
            context.bind(ZeroOperation::new(output.clone()), vec![], &[]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `{output}` requires more storage bytes than the host can allocate",
            )))),
        );
    }

    #[test]
    fn test_kernel_context_bind_unsupported_operations() {
        let nested = definition(false, false);
        let context = context_with_references::<NoKernelExtension>(nested.references());

        assert_eq!(
            context.bind(
                KernelOperation::Call(nested.operation().clone()),
                vec![nested.body().clone()],
                &[TestValue::Array(Array::scalar(5i32).unwrap())],
            ),
            Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel interpretation does not support `{KERNEL_CALL_OPERATION_NAME}` inside a kernel body",
                ),
            }),
        );

        let mut scan_body = TestBuilder::new();
        scan_body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_body.add_input(ArrayType::scalar(DataType::I32).into());
        let scan_body = scan_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![carry], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        assert_eq!(
            context.bind(
                ScanOperation::new(1, 3usize),
                vec![scan_body],
                &[TestValue::Array(Array::scalar(7i32).unwrap())],
            ),
            Err(ProgramError::UnsupportedOperation {
                message: format!("kernel interpretation does not support `{SCAN_OPERATION_NAME}` inside a kernel body"),
            }),
        );
    }

    #[test]
    fn test_kernel_context_bind_unbounded_while() {
        let context = test_context::<NoKernelExtension>();
        let mut while_condition = TestBuilder::new();
        while_condition.add_input(ArrayType::scalar(DataType::I32).into());
        let stop = while_condition.add_constant(TestValue::Array(Array::scalar(false).unwrap()));
        let while_condition = while_condition
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![stop], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut while_body = TestBuilder::new();
        let state = while_body.add_input(ArrayType::scalar(DataType::I32).into());
        let while_body = while_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![state], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert_eq!(
            context.bind(
                WhileOperation::new(),
                vec![while_condition, while_body],
                &[TestValue::Array(Array::scalar(7i32).unwrap())],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "`{WHILE_OPERATION_NAME}` inside a kernel body requires an iteration bound",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_bind_unmasked_window_access() {
        let tile = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let validity = Array::vector(vec![true, false]).unwrap();
        let context = storage_parameter_context::<AllocationExtension>(&tile, Some(validity));
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());

        // Unmasked reads of a padded tile fail before any copy starts.
        let tile = TestValue::Reference(tile);
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&tile)),
            Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        assert_eq!(
            context.bind(
                TileLoadOperation::new(vec![1], BoundaryPolicy::Masked).unwrap(),
                vec![],
                &[
                    tile.clone(),
                    TestValue::Dimension(DimensionValue::constant(0).unwrap()),
                    TestValue::Array(Array::scalar(0i32).unwrap()),
                ],
            ),
            Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess { operation: TILE_LOAD_OPERATION_NAME })),
        );
        assert_eq!(
            context.bind(AsyncCopyOperation::new(), vec![], &[tile.clone(), TestValue::Reference(destination.clone())]),
            Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess { operation: ASYNC_COPY_OPERATION_NAME })),
        );
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(destination.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));

        // The valid prefix can be read before and after a write to the entire tile.
        let read_prefix = ReferenceReadOperation::new().with_transforms(vector_slice(0, 1));
        let inputs = std::slice::from_ref(&tile);
        assert_eq!(
            context.bind(read_prefix.clone(), vec![], inputs),
            Ok(vec![TestValue::Array(Array::vector(vec![10i32]).unwrap())]),
        );
        assert_eq!(
            context.bind(
                ReferenceWriteOperation::new(),
                vec![],
                &[tile.clone(), TestValue::Array(Array::vector(vec![30i32, 40]).unwrap())],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(read_prefix, vec![], inputs),
            Ok(vec![TestValue::Array(Array::vector(vec![30i32]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_uninitialized_parameter() {
        let r#type = ArrayType::new_static(DataType::I32, [2]);
        let parameter = ArrayReference::new(Array::uninitialized(r#type.clone()).unwrap());
        let context = storage_parameter_context::<AllocationExtension>(&parameter, None);
        context.register_uninitialized(parameter.id(), &r#type).unwrap();
        let input = TestValue::Reference(parameter);

        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&input)),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );

        let value = TestValue::Array(Array::vector(vec![10i32, 20]).unwrap());
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &[input.clone(), value.clone()]), Ok(vec![]));
        assert_eq!(context.bind(ReferenceReadOperation::new(), vec![], &[input]), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_context_bind_scratch_tile_initialization() {
        let context = test_context::<NoKernelExtension>();
        let scratch = partially_written_scratch(&context);
        let load = TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap();
        let first = TestValue::Dimension(DimensionValue::constant(0).unwrap());
        let second = TestValue::Dimension(DimensionValue::constant(1).unwrap());
        let pad = TestValue::Array(Array::scalar(0i32).unwrap());

        assert_eq!(
            context.bind(load.clone(), vec![], &[scratch.clone(), first, pad.clone()]),
            Ok(vec![TestValue::Array(Array::vector(vec![42i32]).unwrap())]),
        );
        assert_eq!(
            context.bind(load, vec![], &[scratch.clone(), second.clone(), pad]),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: TILE_LOAD_OPERATION_NAME,
            })),
        );
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&scratch)),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );

        // Only the first element of this tile fits in the destination. An atomic addition would read the uninitialized
        // element, whereas a replacement completes the scratch vector.
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let values = TestValue::Array(Array::vector(vec![7i32, 8]).unwrap());
        let inputs = [scratch.clone(), second, values];
        assert_eq!(
            context.bind(store.clone().with_atomic_add(), vec![], &inputs),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: TILE_STORE_OPERATION_NAME,
            })),
        );
        assert_eq!(context.bind(store, vec![], &inputs), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[scratch]),
            Ok(vec![TestValue::Array(Array::vector(vec![42i32, 7]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_scratch_masked_accesses() {
        let context = test_context::<NoKernelExtension>();
        let scratch = partially_written_scratch(&context);
        let first = TestValue::Array(Array::vector(vec![true, false]).unwrap());
        let fallback = TestValue::Array(Array::vector(vec![-1i32, -2]).unwrap());

        assert_eq!(
            context.bind(MaskedLoadOperation::new(), vec![], &[scratch.clone(), first, fallback.clone()]),
            Ok(vec![TestValue::Array(Array::vector(vec![42i32, -2]).unwrap())]),
        );

        // Both elements belong to the window, even though only one is initialized.
        let mask = context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&scratch)).unwrap().remove(0);
        assert_eq!(mask, TestValue::Array(Array::vector(vec![true, true]).unwrap()));
        assert_eq!(
            context.bind(MaskedLoadOperation::new(), vec![], &[scratch.clone(), mask.clone(), fallback]),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: MASKED_LOAD_OPERATION_NAME,
            })),
        );

        let values = TestValue::Array(Array::vector(vec![7i32, 9]).unwrap());
        assert_eq!(
            context.bind(MaskedStoreOperation::new(), vec![], &[scratch.clone(), values.clone(), mask]),
            Ok(vec![]),
        );
        assert_eq!(context.bind(ReferenceReadOperation::new(), vec![], &[scratch]), Ok(vec![values]));
    }

    #[test]
    fn test_kernel_context_bind_masked_updates_require_initialized_elements() {
        let context = test_context::<NoKernelExtension>();
        let scratch = partially_written_scratch(&context);
        let first = TestValue::Array(Array::vector(vec![true, false]).unwrap());
        let both = TestValue::Array(Array::vector(vec![true, true]).unwrap());
        let update = TestValue::Array(Array::vector(vec![3i32, 4]).unwrap());
        let fallback = TestValue::Array(Array::vector(vec![-1i32, -2]).unwrap());

        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[scratch.clone(), update.clone(), both.clone()],
            ),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
            })),
        );
        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[scratch.clone(), update.clone(), first.clone()],
            ),
            Ok(vec![]),
        );

        // The inactive element still needs a write before a swap can return its old value.
        assert_eq!(
            context.bind(
                MaskedSwapOperation::new(),
                vec![],
                &[scratch.clone(), update.clone(), both, fallback.clone()],
            ),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: MASKED_SWAP_OPERATION_NAME,
            })),
        );
        assert_eq!(
            context.bind(MaskedSwapOperation::new(), vec![], &[scratch, update, first, fallback]),
            Ok(vec![TestValue::Array(Array::vector(vec![45i32, -2]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_scratch_freeze() {
        let context = test_context::<NoKernelExtension>();
        let scratch = scratch_vector(&context);
        let TestValue::Reference(reference) = &scratch else { unreachable!() };
        let view = TestValue::Reference(storage_prefix(reference, 1));

        // A freeze reads the entire allocation. A failed freeze leaves it live and tracked.
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&scratch)),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], std::slice::from_ref(&scratch)),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
            })),
        );
        assert!(context.state.seen_roots.borrow().contains(&reference.id()));
        assert!(context.state.initialization.borrow().contains_key(&reference.id()));

        let value = TestValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &[scratch.clone(), value.clone()]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], std::slice::from_ref(&scratch)),
            Ok(vec![value]),
        );
        assert!(context.state.seen_roots.borrow().is_empty());
        assert!(context.state.initialization.borrow().is_empty());
        assert!(context.state.region_allocations.borrow().is_empty());

        // Even an empty clipped store must check the lifetime of the root and any surviving views.
        let store = TileStoreOperation::new(vec![1], BoundaryPolicy::Masked).unwrap();
        let tile = TestValue::Array(Array::vector(vec![99i32]).unwrap());
        for (target, start) in [(scratch, 2), (view, 1)] {
            assert_eq!(
                context.bind(WindowMaskOperation::new(), vec![], std::slice::from_ref(&target)),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );

            let start = TestValue::Dimension(DimensionValue::constant(start).unwrap());
            assert_eq!(
                context.bind(store.clone(), vec![], &[target, start, tile.clone()]),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_window_mask_rejects_frozen_parameters() {
        let parameter = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let validity = Array::vector(vec![true, false]).unwrap();
        let context = storage_parameter_context::<AllocationExtension>(&parameter, Some(validity.clone()));
        let view = storage_prefix(&parameter, 1);

        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], &[TestValue::Reference(parameter.clone())]),
            Ok(vec![TestValue::Array(validity)]),
        );

        // The validity buffer has its own storage, but the parameter must still be live.
        parameter.freeze().unwrap();
        for target in [parameter, view] {
            assert_eq!(
                context.bind(WindowMaskOperation::new(), vec![], &[TestValue::Reference(target)]),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_allocation_rejects_views() {
        let context = test_context::<AllocationExtension>();
        let backing = ArrayReference::new(Array::uninitialized(ArrayType::new_static(DataType::I32, [3])).unwrap());
        let allocation = AllocationExtension::Allocate(Some(storage_prefix(&backing, 2)));

        assert_eq!(
            context.bind(KernelOperation::Extension(allocation), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "`test_local_allocate` allocation output 0 must be a storage root physical array reference".to_owned(),
            )),
        );
        assert!(context.state.initialization.borrow().is_empty());
        assert!(context.state.seen_roots.borrow().is_empty());
        assert!(context.state.region_allocations.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_extension_allocation_requires_fresh_live_roots() {
        let context = test_context::<AllocationExtension>();
        let values = Array::vector(vec![1i32, 2]).unwrap();
        let frozen = ArrayReference::new(values.clone());
        frozen.freeze().unwrap();
        let allocation = AllocationExtension::Allocate(Some(frozen));

        assert_eq!(
            context.bind(KernelOperation::Extension(allocation), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "`test_local_allocate` allocation output 0 must be a live storage root reference".to_owned(),
            )),
        );

        // A portable allocation is live but its identity is already known to this invocation.
        let local = context.bind(ReferenceNewOperation::new(), vec![], &[TestValue::Array(values)]).unwrap().remove(0);
        let TestValue::Reference(reference) = local else { unreachable!() };
        let allocation = AllocationExtension::Allocate(Some(reference));
        assert_eq!(
            context.bind(KernelOperation::Extension(allocation), vec![], &[]),
            Err(ProgramError::MalformedProgram(
                "`test_local_allocate` allocation output 0 must be a fresh storage root reference".to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_release_uninitialized_allocation() {
        // The interpreter must retire the root whether the extension freezes it during release or leaves it live.
        for freeze in [true, false] {
            let context = test_context::<AllocationExtension>();
            let allocate = KernelOperation::Extension(AllocationExtension::Allocate(None));
            let allocated = context.bind(allocate, vec![], &[]).unwrap().remove(0);
            let TestValue::Reference(reference) = &allocated else { unreachable!() };
            let input = std::slice::from_ref(&allocated);

            assert_eq!(
                context.bind(ReferenceReadOperation::new(), vec![], input),
                Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                    operation: REFERENCE_READ_OPERATION_NAME,
                })),
            );

            let release = KernelOperation::Extension(AllocationExtension::Release { freeze });
            assert_eq!(context.bind(release.clone(), vec![], input), Ok(vec![]));
            assert!(context.state.initialization.borrow().is_empty());
            assert!(context.state.region_allocations.borrow().is_empty());
            assert!(context.state.seen_roots.borrow().contains(&reference.id()));
            assert_eq!(context.bind(release, vec![], input), Err(ProgramError::custom(ReferenceError::Frozen)));
            assert_eq!(
                context.bind(ReferenceReadOperation::new(), vec![], input),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );

            let reuse = AllocationExtension::Allocate(Some(reference.clone()));
            assert_eq!(
                context.bind(KernelOperation::Extension(reuse), vec![], &[]),
                Err(ProgramError::MalformedProgram(
                    "`test_local_allocate` allocation output 0 must be a live storage root reference".to_owned(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_release_requires_storage_root() {
        let context = test_context::<AllocationExtension>();
        let allocate = KernelOperation::Extension(AllocationExtension::Allocate(None));
        let allocated = context.bind(allocate, vec![], &[]).unwrap().remove(0);
        let TestValue::Reference(reference) = &allocated else { unreachable!() };
        let view = TestValue::Reference(storage_prefix(reference, 1));
        let release = KernelOperation::Extension(AllocationExtension::Release { freeze: true });

        assert_eq!(
            context.bind(release.clone(), vec![], std::slice::from_ref(&view)),
            Err(ProgramError::MalformedProgram(
                "`test_local_release` released reference must be a storage root reference".to_owned(),
            )),
        );

        // Only releasing the root invalidates both handles.
        assert_eq!(context.bind(release, vec![], std::slice::from_ref(&allocated)), Ok(vec![]));

        for target in [allocated, view] {
            assert_eq!(
                context.bind(WindowMaskOperation::new(), vec![], &[target]),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_release_rejects_parameters() {
        let parameter = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let release = KernelOperation::Extension(AllocationExtension::Release { freeze: true });

        // A release checks ownership before the validity of the parameter window.
        for validity in [None, Some(Array::vector(vec![true, false]).unwrap())] {
            let context = storage_parameter_context::<AllocationExtension>(&parameter, validity);
            assert_eq!(
                context.bind(release.clone(), vec![], &[TestValue::Reference(parameter.clone())]),
                Err(ProgramError::MalformedProgram(
                    "`test_local_release` cannot release a kernel parameter reference".to_owned(),
                )),
            );
        }

        assert_eq!(parameter.read(), Ok(Array::vector(vec![10i32, 20]).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_extension_release_rejects_pending_copy() {
        let context = test_context::<AllocationExtension>();
        let values = Array::vector(vec![7i32, 9]).unwrap();
        let source = TestValue::Reference(ArrayReference::new(values.clone()));
        let destination = TestValue::Reference(ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap()));
        let token = context
            .bind(AsyncCopyOperation::new(), vec![], &[source.clone(), destination.clone()])
            .unwrap()
            .remove(0);
        let TestValue::Reference(reference) = &token else { unreachable!() };
        let release = KernelOperation::Extension(AllocationExtension::Release { freeze: true });

        for target in [&source, &destination, &token] {
            assert_eq!(
                context.bind(release.clone(), vec![], std::slice::from_ref(target)),
                Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                    operation: release.name(),
                    token: reference.id(),
                })),
            );
        }

        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[destination]),
            Ok(vec![TestValue::Array(values)]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_release_rechecks_nested_reservations() {
        let context = test_context::<AllocationExtension>();
        let allocated = context
            .bind(KernelOperation::Extension(AllocationExtension::Allocate(None)), vec![], &[])
            .unwrap()
            .remove(0);
        let token = Rc::new(RefCell::new(None));
        let release = KernelOperation::Extension(AllocationExtension::CopyOnRelease(token.clone()));
        let result = context.bind(release, vec![], std::slice::from_ref(&allocated));
        let token = token.borrow_mut().take().unwrap();
        let TestValue::Reference(reference) = &token else { unreachable!() };

        assert_eq!(
            result,
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: "test_local_release",
                token: reference.id(),
            })),
        );

        // The allocation remains live until the nested copy publishes its write.
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], &[allocated]),
            Ok(vec![TestValue::Array(Array::vector(vec![7i32, 9]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_release_requires_physical_storage() {
        let context = test_context::<AllocationExtension>();
        let release = KernelOperation::Extension(AllocationExtension::Release { freeze: true });
        for data_type in [DataType::Token, DataType::Zero] {
            let reference = ArrayReference::new(Array::new(ArrayType::scalar(data_type), vec![]).unwrap());
            assert_eq!(
                context.bind(release.clone(), vec![], &[TestValue::Reference(reference)]),
                Err(ProgramError::MalformedProgram(
                    "extension `test_local_release` release requires a physical non-token allocation".to_owned(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_nested_regions() {
        let context = test_context::<AllocationExtension>();
        let nested = TestBuilder::<AllocationExtension>::new()
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![], vec![])
            .unwrap();

        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::WithNestedRegion), vec![nested], &[]),
            Err(ProgramError::MalformedProgram(
                "extension `test_with_nested_region` cannot carry nested regions inside a kernel body".to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_inconsistent_effects() {
        let context = test_context::<AllocationExtension>();
        let reference = TestValue::Reference(ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap()));
        let input = std::slice::from_ref(&reference);

        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::SynchronousConsume), vec![], input),
            Err(ProgramError::MalformedProgram(
                "extension `test_synchronous_consume` cannot allocate or consume references with synchronous memory \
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
            context.bind(KernelOperation::Extension(AllocationExtension::AsynchronousConsume), vec![], input),
            Err(ProgramError::MalformedProgram(
                "extension `test_asynchronous_consume` asynchronous operation must allocate only its completion output \
                 without consuming or aliasing references"
                    .to_owned(),
            )),
        );
        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::ReleaseReadAccess), vec![], input),
            Err(ProgramError::MalformedProgram(
                "extension `test_release_read_access` wait or release must consume only its declared reference with no \
                 aliases"
                    .to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_token_aliases_and_transforms() {
        let context = test_context::<AllocationExtension>();
        let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
        let token = TestValue::Reference(ArrayReference::new(token));
        let input = std::slice::from_ref(&token);

        assert_eq!(
            context.bind(KernelOperation::Extension(AllocationExtension::SynchronousTokenAlias), vec![], input),
            Err(ProgramError::MalformedProgram(
                "extension `test_synchronous_token_alias` cannot alias token references with synchronous memory \
                 semantics"
                    .to_owned(),
            )),
        );

        let commit = AllocationExtension::TransformedCommit(vec![ArrayReferenceTransform::Slice { axes: vec![] }]);
        assert_eq!(
            context.bind(KernelOperation::Extension(commit), vec![], input),
            Err(ProgramError::MalformedProgram(
                "extension `test_transformed_commit` commit completion access cannot apply reference transforms"
                    .to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_context_bind_async_completion() {
        let context = test_context::<NoKernelExtension>();
        let initial = Array::vector(vec![0i32, 0]).unwrap();
        let destination = ArrayReference::new(initial.clone());
        let token = pending_vector_copy(&context, &destination);
        let input = TestValue::Reference(token.clone());
        assert_eq!(destination.read(), Ok(initial));

        assert_eq!(context.bind(WaitOperation, vec![], std::slice::from_ref(&input)), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![11i32, 13]).unwrap()));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert!(!context.state.seen_roots.borrow().contains(&token.id()));
        assert_eq!(token.read(), Err(ProgramError::custom(ReferenceError::Frozen)));

        let error = context.bind(WaitOperation, vec![], &[input]).unwrap_err();
        assert_eq!(error, ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() }));
        assert_eq!(error.to_string(), "async copy completion token is unknown or already consumed");
    }

    #[test]
    fn test_kernel_context_bind_async_copy_rejects_frozen_destinations() {
        let context = test_context::<NoKernelExtension>();
        let source = TestValue::Reference(ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap()));
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let view = storage_prefix(&destination, 2);
        destination.freeze().unwrap();

        for target in [destination, view] {
            assert_eq!(
                context.bind(AsyncCopyOperation::new(), vec![], &[source.clone(), TestValue::Reference(target)]),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
        }
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_async_copy_requires_initialized_source() {
        let context = test_context::<NoKernelExtension>();
        let source = partially_written_scratch(&context);
        let TestValue::Reference(destination) = scratch_vector(&context) else { unreachable!() };
        let inputs = [source, TestValue::Reference(destination.clone())];

        assert_eq!(
            context.bind(AsyncCopyOperation::new(), vec![], &inputs),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        );
        assert!(context.state.pending_copies.borrow().is_empty());

        // Copying the initialized prefix publishes exactly one destination element at the wait.
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vector_slice(0, 1))
            .with_destination_transforms(vector_slice(1, 1));
        let token = start_copy(&context, copy, &inputs);

        assert_eq!(context.state.initialization.borrow()[&destination.id()].initialized, vec![false, false]);
        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(context.state.initialization.borrow()[&destination.id()].initialized, vec![false, true]);

        let read = ReferenceReadOperation::new().with_transforms(vector_slice(1, 1));
        assert_eq!(
            context.bind(read, vec![], &[TestValue::Reference(destination)]),
            Ok(vec![TestValue::Array(Array::vector(vec![42i32]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_async_completion_requires_root_token() {
        let context = test_context::<NoKernelExtension>();
        let initial = Array::vector(vec![0i32, 0]).unwrap();
        let destination = ArrayReference::new(initial.clone());
        let token = pending_vector_copy(&context, &destination);
        let view = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();

        assert_eq!(
            context.bind(WaitOperation, vec![], &[TestValue::Reference(view)]),
            Err(ProgramError::MalformedProgram(format!(
                "`{WAIT_OPERATION_NAME}` completion token must be a storage root reference",
            ))),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&token.id()));
        assert_eq!(destination.read(), Ok(initial));

        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![11i32, 13]).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_async_completion_restores_failed_copy() {
        let context = test_context::<NoKernelExtension>();
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let token = pending_vector_copy(&context, &destination);

        // Freeze the destination outside the interpreter to force a failure while publishing the copy.
        destination.freeze().unwrap();
        assert_eq!(
            context.bind(WaitOperation, vec![], &[TestValue::Reference(token.clone())]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&token.id()));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[TestValue::Reference(destination)]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token.id(),
            })),
        );
    }

    #[test]
    fn test_kernel_context_bind_async_completion_rejects_frozen_token() {
        let context = test_context::<NoKernelExtension>();
        let TestValue::Reference(destination) = partially_written_scratch(&context) else { unreachable!() };
        let token = pending_vector_copy(&context, &destination);
        token.freeze().unwrap();

        assert_eq!(
            context.bind(WaitOperation, vec![], &[TestValue::Reference(token.clone())]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(context.state.pending_copies.borrow().contains_key(&token.id()));

        // The failed wait preserves the initialized prefix and leaves the second element unwritten.
        assert_eq!(storage_prefix(&destination, 1).read(), Ok(Array::vector(vec![42i32]).unwrap()));
        assert_eq!(context.state.initialization.borrow()[&destination.id()].initialized, vec![true, false]);
    }

    #[test]
    fn test_kernel_context_bind_async_completion_transforms() {
        let context = test_context::<NoKernelExtension>();
        let source = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 11, 13]).unwrap());
        let initial = Array::matrix(3, 2, vec![0i32; 6]).unwrap();
        let destination = ArrayReference::new(initial.clone());
        let row = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vec![row.clone()])
            .with_destination_transforms(vec![row]);

        let inputs = [
            TestValue::Reference(source),
            TestValue::Reference(destination.clone()),
            TestValue::Array(Array::scalar(1i64).unwrap()),
            TestValue::Array(Array::scalar(2i64).unwrap()),
        ];
        let token = start_copy(&context, copy, &inputs);

        assert_eq!(destination.read(), Ok(initial));
        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::matrix(3, 2, vec![0i32, 0, 0, 0, 11, 13]).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_async_reservations() {
        let context = test_context::<NoKernelExtension>();
        let (root, token) = reserved_vector(&context);
        let input = std::slice::from_ref(&root);

        // The source admits concurrent reads. Only the unreserved suffix admits writes.
        let read_source = ReferenceReadOperation::new().with_transforms(vector_slice(0, 2));
        assert_eq!(
            context.bind(read_source, vec![], input),
            Ok(vec![TestValue::Array(Array::vector(vec![10i32, 20]).unwrap())]),
        );

        let values = TestValue::Array(Array::vector(vec![70i32, 80]).unwrap());
        let write_suffix = ReferenceWriteOperation::new().with_transforms(vector_slice(4, 2));
        assert_eq!(context.bind(write_suffix, vec![], &[root.clone(), values.clone()]), Ok(vec![]));

        let write_source = ReferenceWriteOperation::new().with_transforms(vector_slice(1, 1));
        let value = TestValue::Array(Array::vector(vec![99i32]).unwrap());
        assert_eq!(
            context.bind(write_source, vec![], &[root.clone(), value]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_WRITE_OPERATION_NAME,
                token: token.id(),
            })),
        );

        // The destination is exclusive until the wait, and freezing the root would consume both reservations.
        let read_destination = ReferenceReadOperation::new().with_transforms(vector_slice(2, 2));
        assert_eq!(
            context.bind(read_destination, vec![], input),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token.id(),
            })),
        );

        let write_destination = ReferenceWriteOperation::new().with_transforms(vector_slice(2, 2));
        assert_eq!(
            context.bind(write_destination, vec![], &[root.clone(), values]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_WRITE_OPERATION_NAME,
                token: token.id(),
            })),
        );
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], input),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
                token: token.id(),
            })),
        );

        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], input),
            Ok(vec![TestValue::Array(Array::vector(vec![10i32, 20, 10, 20, 70, 80]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_async_reservations_empty_slices() {
        let context = test_context::<NoKernelExtension>();
        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap()));
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vector_slice(0, 0))
            .with_destination_transforms(vector_slice(1, 0));
        let token = start_copy(&context, copy, &[root.clone(), root.clone()]);

        // No elements overlap, but consuming the root would invalidate the pending destination.
        let value = TestValue::Array(Array::vector(vec![3i32, 4]).unwrap());
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &[root.clone(), value.clone()]), Ok(vec![]));

        let inputs = [root];
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], &inputs),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
                token: token.id(),
            })),
        );
        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(context.bind(ReferenceFreezeOperation::new(), vec![], &inputs), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_context_bind_async_reservations_reject_overlapping_views() {
        let context = test_context::<NoKernelExtension>();
        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![10i32, 20, 30, 40, 50, 60]).unwrap()));
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vector_slice(0, 3))
            .with_destination_transforms(vector_slice(2, 3));

        assert_eq!(
            context.bind(copy, vec![], &[root.clone(), root]),
            Err(ProgramError::custom(KernelInterpretationError::OverlappingCopy {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        );
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_async_reservations_protect_token() {
        let context = test_context::<NoKernelExtension>();
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let token = pending_vector_copy(&context, &destination);
        let id = token.id();
        let token = TestValue::Reference(token);

        let input = std::slice::from_ref(&token);
        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], input),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_FREEZE_OPERATION_NAME,
                token: id,
            })),
        );

        // Even passing the token to an input without a reference access effect is forbidden.
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], input),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: WINDOW_MASK_OPERATION_NAME,
                token: id,
            })),
        );

        let mut builder = TestBuilder::new();
        builder.add_input(token.r#type().into_owned());
        let branch = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();
        let predicate = TestValue::Array(Array::scalar(true).unwrap());

        assert_eq!(
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch.clone(), branch],
                &[predicate, token.clone()],
            ),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: CONDITION_OPERATION_NAME,
                token: id,
            })),
        );

        assert_eq!(context.bind(WaitOperation, vec![], input), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![11i32, 13]).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_async_reservations_masked_stores() {
        let context = test_context::<NoKernelExtension>();
        let (root, token) = reserved_vector(&context);

        // A mask may cover reserved elements as long as it selects only the unreserved suffix.
        let values = TestValue::Array(Array::vector(vec![1i32, 2, 3, 4, 90, 100]).unwrap());
        let suffix = TestValue::Array(Array::vector(vec![false, false, false, false, true, true]).unwrap());
        assert_eq!(context.bind(MaskedStoreOperation::new(), vec![], &[root.clone(), values, suffix]), Ok(vec![]));

        let reserved = MaskedStoreOperation::new().with_transforms(vector_slice(0, 4));
        let values = TestValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap());
        let inactive = TestValue::Array(Array::vector(vec![false; 4]).unwrap());
        assert_eq!(context.bind(reserved.clone(), vec![], &[root.clone(), values.clone(), inactive]), Ok(vec![]));

        let source = TestValue::Array(Array::vector(vec![false, true, false, false]).unwrap());
        assert_eq!(
            context.bind(reserved, vec![], &[root.clone(), values, source]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: MASKED_STORE_OPERATION_NAME,
                token: token.id(),
            })),
        );

        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[root]),
            Ok(vec![TestValue::Array(Array::vector(vec![10i32, 20, 10, 20, 90, 100]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_async_reservations_composed_transforms() {
        let context = test_context::<NoKernelExtension>();
        let matrix = Array::matrix(3, 3, vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        let root = TestValue::Reference(ArrayReference::new(matrix));
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 2, 1)],
            }])
            .with_destination_transforms(vec![ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(1, 1, 1), ArraySliceAxis::new(1, 2, 1)],
            }]);
        let token = start_copy(&context, copy, &[root.clone(), root.clone()]);

        // The same column in the next row falls outside the destination. Decode both axes of the mask relative to the
        // slice before comparing them with the reservation in root coordinates.
        let slice =
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1), ArraySliceAxis::new(0, 3, 1)] };
        let store = MaskedStoreOperation::new().with_transforms(vec![slice.clone()]);
        let values = TestValue::Array(Array::matrix(2, 3, vec![10i32, 20, 30, 40, 50, 60]).unwrap());
        let mask = TestValue::Array(Array::matrix(2, 3, vec![false, false, false, false, true, false]).unwrap());
        assert_eq!(context.bind(store, vec![], &[root.clone(), values, mask]), Ok(vec![]));

        // Row zero of the slice is row one of the root. Only its first column is outside the destination.
        let store = MaskedStoreOperation::new().with_transforms(vec![
            slice,
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
        ]);
        let values = TestValue::Array(Array::vector(vec![40i32, 50, 60]).unwrap());
        let first = TestValue::Array(Array::vector(vec![true, false, false]).unwrap());
        assert_eq!(context.bind(store.clone(), vec![], &[root.clone(), values.clone(), first]), Ok(vec![]));

        let second = TestValue::Array(Array::vector(vec![false, true, false]).unwrap());
        assert_eq!(
            context.bind(store, vec![], &[root.clone(), values, second]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: MASKED_STORE_OPERATION_NAME,
                token: token.id(),
            })),
        );

        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[root]),
            Ok(vec![TestValue::Array(Array::matrix(3, 3, vec![1i32, 2, 3, 40, 1, 2, 7, 50, 9]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_portable_completion_protocol() {
        let context = test_context::<TestExtension>();
        let source = TestValue::Reference(ArrayReference::new(Array::vector(vec![3i32, 5]).unwrap()));
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let token = context
            .bind(AsyncCopyOperation::new(), vec![], &[source, TestValue::Reference(destination.clone())])
            .unwrap()
            .remove(0);

        // Neither extension completion can publish a portable copy. Its own wait still succeeds.
        let commit = KernelOperation::Extension(TestExtension::Commit { strict: false });
        let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
        assert_incompatible_completion(&context, commit, &token);
        assert_incompatible_completion(&context, wait, &token);
        assert_eq!(destination.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![3i32, 5]).unwrap()));
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_extension_completion_protocol() {
        let context = test_context::<TestExtension>();
        let (token, destination) = pending_update(&context, false);
        let TestValue::Reference(reference) = &token else { unreachable!() };
        let commit = KernelOperation::Extension(TestExtension::Commit { strict: false });
        let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
        assert_incompatible_completion(&context, KernelOperation::Wait(WaitOperation), &token);

        // Repeated commits are allowed. The destination remains reserved until the extension wait consumes the token.
        let inputs = std::slice::from_ref(&token);
        assert_eq!(context.bind(commit.clone(), vec![], inputs), Ok(vec![]));
        assert_eq!(context.bind(commit, vec![], inputs), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&destination)),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: reference.id(),
            })),
        );
        assert_eq!(context.bind(wait.clone(), vec![], inputs), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[destination]),
            Ok(vec![TestValue::Array(Array::vector(vec![3i32, 5]).unwrap())]),
        );
        assert_eq!(
            context.bind(wait, vec![], inputs),
            Err(ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: reference.id() })),
        );

        // The default protocol also accepts a wait without a preceding commit.
        let (token, _) = pending_update(&context, false);
        let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
        assert_eq!(context.bind(wait, vec![], &[token]), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_strict_completion_protocol() {
        let context = test_context::<TestExtension>();
        let (token, _) = pending_update(&context, true);
        let TestValue::Reference(reference) = &token else { unreachable!() };
        let commit = KernelOperation::Extension(TestExtension::Commit { strict: true });
        let wait = KernelOperation::Extension(TestExtension::Wait { strict: true });
        let other_commit = KernelOperation::Extension(TestExtension::Commit { strict: false });
        let other_wait = KernelOperation::Extension(TestExtension::Wait { strict: false });

        // Exactly one commit of the issuing protocol must precede the wait.
        assert_incompatible_completion(&context, wait.clone(), &token);
        assert_incompatible_completion(&context, other_commit, &token);
        assert_eq!(context.bind(commit.clone(), vec![], std::slice::from_ref(&token)), Ok(vec![]));
        assert!(context.state.pending_copies.borrow()[&reference.id()].committed);
        assert_incompatible_completion(&context, commit, &token);
        assert_incompatible_completion(&context, other_wait, &token);
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert_eq!(context.bind(wait, vec![], std::slice::from_ref(&token)), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(reference.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
    }

    #[test]
    fn test_kernel_context_bind_extension_read_condition() {
        let context = test_context::<InvariantExtension>();
        let source = TestValue::Reference(ArrayReference::new(Array::scalar(3i32).unwrap()));
        let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
        let destination = context.bind(scratch, vec![], &[]).unwrap().remove(0);
        let update = |source: &TestValue, destination: &TestValue, read: bool| {
            let operation = InvariantExtension::Asynchronous(TokenSource::ConditionalUpdate { condition: 2 });
            let inputs = [source.clone(), destination.clone(), TestValue::Array(Array::scalar(read).unwrap())];
            context.bind(KernelOperation::Extension(operation), vec![], &inputs)
        };

        // A false condition skips only the read of the destination. The source still needs initialized,
        // non-overlapping storage.
        let uninitialized = Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
            operation: "test_invariant_async",
        }));
        assert_eq!(update(&source, &destination, true), uninitialized);
        assert_eq!(update(&destination, &source, false), uninitialized);
        assert_eq!(
            update(&destination, &destination, false),
            Err(ProgramError::custom(KernelInterpretationError::OverlappingCopy { operation: "test_invariant_async" })),
        );

        // Replace the uninitialized value, then add to the completed result. Both updates reserve the destination.
        for read in [false, true] {
            let outputs = update(&source, &destination, read).unwrap();
            let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
            assert_eq!(
                update(&source, &destination, false),
                Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                    operation: "test_invariant_async",
                    token: token.id(),
                })),
            );

            let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
            let wait = InvariantExtension::Wait { action: CompletionAction::KeepLive, publish: None };
            assert_eq!(bind_invariant(&context, commit, &[token]), Ok(vec![]));
            assert_eq!(bind_invariant(&context, wait, &[token]), Ok(vec![]));
        }

        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[destination]),
            Ok(vec![TestValue::Array(Array::scalar(6i32).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_read_condition_on_padded_window() {
        let tile = ArrayReference::new(Array::vector(vec![3i32, 0]).unwrap());
        let validity = Array::vector(vec![true, false]).unwrap();
        let context = storage_parameter_context::<InvariantExtension>(&tile, Some(validity));
        let element = |index| {
            let transform =
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(index) };
            TestValue::Reference(tile.with_transform(transform).unwrap())
        };
        let update = |source, destination, read: bool| {
            let operation = InvariantExtension::Asynchronous(TokenSource::ConditionalUpdate { condition: 2 });
            let inputs = [element(source), element(destination), TestValue::Array(Array::scalar(read).unwrap())];
            context.bind(KernelOperation::Extension(operation), vec![], &inputs)
        };

        // The padding can receive a replacement but cannot supply either input of an addition.
        let error =
            Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess { operation: "test_invariant_async" }));
        assert_eq!(update(0, 1, true), error);
        assert_eq!(update(1, 0, false), error);

        let outputs = update(0, 1, false).unwrap();
        let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        let wait = InvariantExtension::Wait { action: CompletionAction::KeepLive, publish: None };
        assert_eq!(bind_invariant(&context, commit, &[token]), Ok(vec![]));
        assert_eq!(bind_invariant(&context, wait, &[token]), Ok(vec![]));
        assert_eq!(tile.read(), Ok(Array::vector(vec![3i32, 3]).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_extension_read_condition_requires_scalar_boolean() {
        let context = test_context::<InvariantExtension>();
        let source = TestValue::Reference(ArrayReference::new(Array::scalar(3i32).unwrap()));
        let destination = TestValue::Reference(ArrayReference::new(Array::scalar(0i32).unwrap()));
        for (condition, value) in [
            (3, Array::scalar(false).unwrap()),
            (2, Array::scalar(0u32).unwrap()),
            (2, Array::vector(vec![false]).unwrap()),
        ] {
            let operation = InvariantExtension::Asynchronous(TokenSource::ConditionalUpdate { condition });
            let inputs = [source.clone(), destination.clone(), TestValue::Array(value)];
            assert_eq!(
                context.bind(KernelOperation::Extension(operation), vec![], &inputs),
                Err(ProgramError::MalformedProgram(
                    "extension `test_invariant_async` read condition must be a scalar Boolean input".to_owned(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_slice_requires_local_storage_root() {
        let context = test_context::<InvariantExtension>();
        let TestValue::Reference(scratch) = scratch_vector(&context) else { unreachable!() };
        let view = storage_prefix(&scratch, 2);
        let external = ArrayReference::new(Array::vector(vec![0i32, 1]).unwrap());

        for destination in [view, external] {
            let operation = KernelOperation::Extension(InvariantExtension::Asynchronous(TokenSource::ReserveSlice));
            let inputs = [TestValue::Reference(destination), TestValue::Array(Array::scalar(0u32).unwrap())];
            assert_eq!(
                context.bind(operation, vec![], &inputs),
                Err(ProgramError::MalformedProgram(
                    "extension `test_invariant_async` slice at input 0 requires a whole local physical allocation"
                        .to_owned(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_slice_requires_untransformed_access() {
        let context = test_context::<InvariantExtension>();
        let scratch = scratch_vector(&context);
        let value = TestValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &[scratch.clone(), value]), Ok(vec![]));

        let TestValue::Reference(root) = scratch else { unreachable!() };
        let read = |transforms, semantics| {
            bind_invariant(&context, InvariantExtension::Slice { transforms, semantics }, &[&root])
        };
        let error = Err(ProgramError::MalformedProgram(
            "extension `test_invariant_sync` slice at input 0 requires an untransformed synchronous or asynchronous \
             access"
                .to_owned(),
        ));
        assert_eq!(read(vec![], KernelExtensionMemorySemantics::Synchronous), Ok(vec![]));
        assert_eq!(read(vector_slice(0, 1), KernelExtensionMemorySemantics::Synchronous), error);
        assert_eq!(read(vec![], KernelExtensionMemorySemantics::Exchange), error);
    }

    #[test]
    fn test_kernel_context_bind_synchronous_extension_accumulation_numerics() {
        // The rule itself leaves the infinity in place, so only the check after an accumulation can report it.
        let mut context = test_context::<InvariantExtension>();
        Rc::get_mut(&mut context.state).unwrap().infinity_checks = true;
        let update = |value: f32, mode| {
            let reference = ArrayReference::new(Array::scalar(value).unwrap());
            let operation = InvariantExtension::Synchronous { access_mode: Some(mode), freeze_input: false };
            bind_invariant(&context, operation, &[&reference])
        };
        let error = Err(ProgramError::custom(KernelInterpretationError::Infinity {
            operation: "test_invariant_sync",
            position: "output",
            value: 0,
            element: 0,
            data_type: DataType::F32,
            coordinate: vec![],
            provenance: Provenance::unknown(),
        }));
        assert_eq!(update(1.0, ReferenceAccessMode::AtomicAccumulate), Ok(vec![]));
        assert_eq!(update(f32::INFINITY, ReferenceAccessMode::Accumulate), error);
        assert_eq!(update(f32::INFINITY, ReferenceAccessMode::AtomicAccumulate), error);
        assert_eq!(update(f32::INFINITY, ReferenceAccessMode::Write), Ok(vec![]));
    }

    #[test]
    fn test_kernel_context_bind_synchronous_extension_slice_overlap() {
        let context = test_context::<InvariantExtension>();
        let scratch = scratch_vector(&context);
        let value = TestValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &[scratch.clone(), value]), Ok(vec![]));

        let TestValue::Reference(root) = scratch else { unreachable!() };
        let pair =
            |second, slices| bind_invariant(&context, InvariantExtension::Pair { second, slices }, &[&root, &root]);
        let first = Some(KernelReferenceSlice::new(0, 0, 1));
        let second = Some(KernelReferenceSlice::new(0, 1, 1));
        assert_eq!(pair(ReferenceAccessMode::Write, [None, None]), Ok(vec![]));
        assert_eq!(pair(ReferenceAccessMode::Read, [first, first]), Ok(vec![]));
        assert_eq!(pair(ReferenceAccessMode::Write, [first, second]), Ok(vec![]));
        assert_eq!(
            pair(ReferenceAccessMode::Write, [None, second]),
            Err(ProgramError::MalformedProgram(
                "extension `test_invariant_sync` has a sliced write overlapping another access to the same allocation"
                    .to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_slice_reservations() {
        let mut context = test_context::<InvariantExtension>();
        let trace = Rc::new(RefCell::new(KernelTraceState::default()));
        Rc::get_mut(&mut context.state).unwrap().trace = Some(trace.clone());

        let scratch = scratch_vector(&context);
        let operation = KernelOperation::Extension(InvariantExtension::Asynchronous(TokenSource::ReserveSlice));
        let inputs = [scratch.clone(), TestValue::Array(Array::scalar(1u32).unwrap())];
        let outputs = context.bind(operation, vec![], &inputs).unwrap();
        let [TestValue::Reference(token)] = outputs.as_slice() else { unreachable!() };
        assert_eq!(trace.borrow().entries[1].accesses()[0].path(), "/slice(axes=[1:2])");

        // Only the second element is reserved. The first remains uninitialized even after the wait.
        let read = |index| {
            let operation = ReferenceReadOperation::new().with_transforms(vector_slice(index, 1));
            context.bind(operation, vec![], std::slice::from_ref(&scratch))
        };
        let uninitialized = Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
            operation: REFERENCE_READ_OPERATION_NAME,
        }));
        assert_eq!(read(0), uninitialized);
        assert_eq!(
            read(1),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token.id(),
            })),
        );

        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        let wait = InvariantExtension::Wait { action: CompletionAction::KeepLive, publish: None };
        assert_eq!(bind_invariant(&context, commit, &[token]), Ok(vec![]));
        assert_eq!(bind_invariant(&context, wait, &[token]), Ok(vec![]));
        assert_eq!(read(0), uninitialized);
        assert_eq!(read(1), Ok(vec![TestValue::Array(Array::vector(vec![7i32]).unwrap())]));
    }

    #[test]
    fn test_kernel_context_bind_extension_traces_pending_copies_by_root() {
        let mut context = test_context::<InvariantExtension>();
        let trace = Rc::new(RefCell::new(KernelTraceState::default()));
        Rc::get_mut(&mut context.state).unwrap().trace = Some(trace.clone());

        // Start the copies in reverse `ReferenceId` order so sorting by process identity would give the wrong trace.
        let mut tokens = [completion_token(), completion_token()];
        tokens.sort_by_key(|token| token.id());
        let [second, first] = tokens;
        for token in [&first, &second] {
            let start = InvariantExtension::Asynchronous(TokenSource::Existing(token.clone()));
            assert_eq!(bind_invariant(&context, start, &[]), Ok(vec![TestValue::Reference(token.clone())]));
        }

        // Complete the second copy first. Its token must appear in its own wait entry and disappear on the next bind.
        for token in [&second, &first] {
            let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
            let wait = InvariantExtension::Wait { action: CompletionAction::Freeze, publish: None };
            assert_eq!(bind_invariant(&context, commit, &[token]), Ok(vec![]));
            assert_eq!(bind_invariant(&context, wait, &[token]), Ok(vec![]));
        }

        let trace = trace.borrow();
        assert_eq!(
            trace.entries.iter().map(|entry| entry.pending_copies().to_vec()).collect::<Vec<_>>(),
            vec![vec![], vec![0], vec![0, 1], vec![0, 1], vec![0], vec![0]],
        );
        assert_eq!(trace.entries[3].accesses()[0].root(), 1);
        assert_eq!(trace.entries[5].accesses()[0].root(), 0);
    }

    #[test]
    fn test_kernel_context_bind_extension_requires_root_token() {
        let context = test_context::<InvariantExtension>();
        let token = completion_token();
        let view = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        let operation = InvariantExtension::Asynchronous(TokenSource::Existing(view));

        assert_eq!(
            bind_invariant(&context, operation, &[]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_async` completion output 0 must be a storage root scalar token reference".to_owned(),
            )),
        );
        assert!(!context.state.seen_roots.borrow().contains(&token.id()));
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_reused_tokens() {
        let context = test_context::<InvariantExtension>();
        let (pending, destination) = pending_extension_write(&context);
        let reuse = InvariantExtension::Asynchronous(TokenSource::Input);

        assert_eq!(
            bind_invariant(&context, reuse.clone(), &[&pending]),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: "test_invariant_async",
                token: pending.id(),
            })),
        );

        // Passing a live token as an input records its identity even when the producer fails.
        let idle = completion_token();
        let error = ProgramError::MalformedProgram(
            "`test_invariant_async` completion output 0 must be a fresh token reference".to_owned(),
        );
        assert_eq!(bind_invariant(&context, reuse, &[&idle]), Err(error.clone()));

        let value = TestValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap());
        let outputs = context.bind(ReferenceNewOperation::new(), vec![], &[value]).unwrap();
        let [TestValue::Reference(portable)] = outputs.as_slice() else { unreachable!() };
        for token in [&idle, portable, &pending] {
            let operation = InvariantExtension::Asynchronous(TokenSource::Existing(token.clone()));
            assert_eq!(bind_invariant(&context, operation, &[]), Err(error.clone()));
        }
        assert_pending_extension_write(&context, &pending, &destination, false);
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_nested_copy_to_reserved_destination() {
        let context = test_context::<InvariantExtension>();
        let scalar = ArrayType::scalar(DataType::I32);
        let destination = ArrayReference::new(Array::uninitialized(scalar.clone()).unwrap());
        context.register_uninitialized(destination.id(), &scalar).unwrap();

        // The destination is available on entry, but the rule reserves it before returning its own token.
        let inner = Rc::new(RefCell::new(None));
        let operation = InvariantExtension::Asynchronous(TokenSource::NestedCopy(inner.clone()));
        let result = bind_invariant(&context, operation, &[&destination]);
        let token = inner.borrow_mut().take().unwrap();

        assert_eq!(
            result,
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: "test_invariant_async",
                token: token.id(),
            })),
        );
        assert_eq!(context.state.pending_copies.borrow().len(), 1);
        assert!(context.state.pending_copies.borrow().contains_key(&token.id()));
        assert_eq!(context.state.initialization.borrow()[&destination.id()].initialized, vec![false]);
        assert_eq!(context.bind(WaitOperation, vec![], &[TestValue::Reference(token)]), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[TestValue::Reference(destination)]),
            Ok(vec![TestValue::Array(Array::scalar(42i32).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_frozen_inputs() {
        let context = test_context::<InvariantExtension>();
        let reference = ArrayReference::new(Array::scalar(3i32).unwrap());
        let view = reference.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        reference.freeze().unwrap();
        let allocated = Rc::new(RefCell::new(None));

        // Even inputs with no declared access must be live before the extension can run.
        for target in [&reference, &view] {
            for operation in [
                InvariantExtension::Synchronous { access_mode: None, freeze_input: false },
                InvariantExtension::Synchronous { access_mode: Some(ReferenceAccessMode::Write), freeze_input: false },
                InvariantExtension::Allocation { allocated: allocated.clone(), freeze_input: false },
                InvariantExtension::Asynchronous(TokenSource::Input),
                InvariantExtension::Asynchronous(TokenSource::ReserveDestination),
            ] {
                assert_eq!(
                    bind_invariant(&context, operation, &[target]),
                    Err(ProgramError::custom(ReferenceError::Frozen)),
                );
            }
        }

        assert_eq!(*allocated.borrow(), None);
        assert!(context.state.initialization.borrow().is_empty());
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_extension_rejects_consumed_inputs() {
        let context = test_context::<InvariantExtension>();
        for access_mode in [None, Some(ReferenceAccessMode::Write)] {
            let scalar = ArrayType::scalar(DataType::I32);
            let input = ArrayReference::new(Array::uninitialized(scalar.clone()).unwrap());
            context.register_uninitialized(input.id(), &scalar).unwrap();
            let operation = InvariantExtension::Synchronous { access_mode, freeze_input: true };

            assert_eq!(
                bind_invariant(&context, operation, &[&input]),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_sync` cannot consume reference input 0".to_owned(),
                )),
            );
            assert_eq!(context.state.initialization.borrow()[&input.id()].initialized, vec![false]);
        }

        // Neither a fresh allocation nor a completion becomes visible if its producer consumed an input.
        let allocated = Rc::new(RefCell::new(None));
        let input = ArrayReference::new(Array::scalar(5i32).unwrap());
        let operation = InvariantExtension::Allocation { allocated: allocated.clone(), freeze_input: true };

        assert_eq!(
            bind_invariant(&context, operation, &[&input]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_allocate` cannot consume reference input 0".to_owned(),
            )),
        );

        let id = allocated.borrow().unwrap();
        assert!(!context.state.seen_roots.borrow().contains(&id));
        assert!(!context.state.initialization.borrow().contains_key(&id));

        let input = ArrayReference::new(Array::scalar(5i32).unwrap());
        let token = completion_token();
        let operation = InvariantExtension::Asynchronous(TokenSource::ConsumeDestination(token.clone()));
        assert_eq!(
            bind_invariant(&context, operation, &[&input]),
            Err(ProgramError::MalformedProgram("`test_invariant_async` cannot consume reference input 0".to_owned())),
        );
        assert!(!context.state.seen_roots.borrow().contains(&token.id()));
        assert!(context.state.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_kernel_context_bind_extension_commit_failures() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let view = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);

        assert_eq!(
            bind_invariant(&context, commit.clone(), &[&view]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_commit` completion token must be a storage root reference".to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, false);

        let extra = TestValue::Array(Array::scalar(0i32).unwrap());
        assert_eq!(
            context.bind(
                KernelOperation::Extension(commit.clone()),
                vec![],
                &[TestValue::Reference(token.clone()), extra],
            ),
            Err(ProgramError::MalformedProgram(
                "operation `test_invariant_commit` reference transforms require 1 inputs but the instruction has 2"
                    .to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, false);

        let fail = InvariantExtension::Commit(CompletionAction::Fail);
        assert_eq!(
            bind_invariant(&context, fail, &[&token]),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_pending_extension_write(&context, &token, &destination, false);

        let unexpected = InvariantExtension::Commit(CompletionAction::Return {
            inferred: vec![],
            actual: vec![TestValue::Array(Array::scalar(1i32).unwrap())],
        });

        assert_eq!(
            bind_invariant(&context, unexpected, &[&token]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_commit` returned 1 outputs but inferred 0 output types".to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, false);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));
        assert_pending_extension_write(&context, &token, &destination, true);
    }

    #[test]
    fn test_kernel_context_bind_extension_commit_rejects_nan_before_committing() {
        let mut context = test_context::<InvariantExtension>();
        Rc::get_mut(&mut context.state).unwrap().nan_checks = true;
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::Return {
            inferred: vec![ArrayType::scalar(DataType::F32).into()],
            actual: vec![TestValue::Array(Array::scalar(f32::NAN).unwrap())],
        });

        assert_eq!(
            bind_invariant(&context, commit, &[&token]),
            Err(ProgramError::custom(KernelInterpretationError::NaN {
                operation: "test_invariant_commit",
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            })),
        );
        assert_pending_extension_write(&context, &token, &destination, false);
        assert!(token.lock_storage().is_ok());

        let retry = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, retry, &[&token]), Ok(vec![]));
        assert_pending_extension_write(&context, &token, &destination, true);
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_rejects_nan_before_publication() {
        let mut context = test_context::<InvariantExtension>();
        Rc::get_mut(&mut context.state).unwrap().nan_checks = true;
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));

        let wait = InvariantExtension::Wait {
            action: CompletionAction::Return {
                inferred: vec![ArrayType::scalar(DataType::F32).into()],
                actual: vec![TestValue::Array(Array::scalar(f32::NAN).unwrap())],
            },
            publish: None,
        };

        assert_eq!(
            bind_invariant(&context, wait, &[&token]),
            Err(ProgramError::custom(KernelInterpretationError::NaN {
                operation: "test_invariant_wait",
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::F32,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            })),
        );
        assert_pending_extension_write(&context, &token, &destination, true);
        assert!(token.lock_storage().is_ok());

        let retry =
            InvariantExtension::Wait { action: CompletionAction::Freeze, publish: Some((destination.clone(), 3)) };
        assert_eq!(bind_invariant(&context, retry, &[&token]), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(destination.read(), Ok(Array::scalar(3i32).unwrap()));
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_failures() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));

        let view = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        let wait = InvariantExtension::Wait { action: CompletionAction::Freeze, publish: None };
        assert_eq!(
            bind_invariant(&context, wait, &[&view]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` completion token must be a storage root reference".to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, true);

        let fail = InvariantExtension::Wait { action: CompletionAction::Fail, publish: None };
        assert_eq!(
            bind_invariant(&context, fail, &[&token]),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_pending_extension_write(&context, &token, &destination, true);

        // The wait temporarily removes the reservation so its rule can publish through the driver. A failed rule
        // restores the reservation and leaves the destination unreadable.
        let read = TestValue::Reference(destination.clone());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&read)),
            Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
                token: token.id(),
            })),
        );

        let retry = InvariantExtension::Wait { action: CompletionAction::Freeze, publish: Some((destination, 77)) };
        assert_eq!(bind_invariant(&context, retry, &[&token]), Ok(vec![]));
        assert!(context.state.pending_copies.borrow().is_empty());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[read]),
            Ok(vec![TestValue::Array(Array::scalar(77i32).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_rejects_invalid_outputs() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));

        let count =
            CompletionAction::Return { inferred: vec![], actual: vec![TestValue::Array(Array::scalar(1i32).unwrap())] };
        assert_eq!(
            bind_invariant(&context, InvariantExtension::Wait { action: count, publish: None }, &[&token]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` returned 1 outputs but inferred 0 output types".to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, true);

        let wrong_type = CompletionAction::Return {
            inferred: vec![ArrayType::scalar(DataType::I32).into()],
            actual: vec![TestValue::Array(Array::scalar(1.0f32).unwrap())],
        };

        assert_eq!(
            bind_invariant(&context, InvariantExtension::Wait { action: wrong_type, publish: None }, &[&token]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_wait` output 0 has type `f32[]` instead of inferred type `i32[]`".to_owned(),
            )),
        );
        assert_pending_extension_write(&context, &token, &destination, true);
        assert!(token.lock_storage().is_ok());
    }

    #[test]
    fn test_kernel_context_bind_extension_retires_tokens() {
        let context = test_context::<InvariantExtension>();
        let frozen = completion_token();
        frozen.freeze().unwrap();
        let invalid = InvariantExtension::Asynchronous(TokenSource::Existing(frozen));
        let error = ProgramError::MalformedProgram(
            "`test_invariant_async` completion output 0 must be a live token reference".to_owned(),
        );

        assert_eq!(bind_invariant(&context, invalid, &[]), Err(error.clone()));

        // The context must consume the token even when the wait rule leaves it live.
        for action in [CompletionAction::Freeze, CompletionAction::KeepLive] {
            let token = pending_extension_token(&context);
            let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
            let wait = InvariantExtension::Wait { action, publish: None };
            assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));
            assert_eq!(bind_invariant(&context, wait, &[&token]), Ok(vec![]));
            assert!(context.state.pending_copies.borrow().is_empty());

            let inputs = [TestValue::Reference(token.clone())];
            assert_eq!(
                context.bind(ReferenceReadOperation::new(), vec![], &inputs),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );
            assert_eq!(
                context.bind(ReferenceFreezeOperation::new(), vec![], &inputs),
                Err(ProgramError::custom(ReferenceError::Frozen)),
            );

            let reuse = InvariantExtension::Asynchronous(TokenSource::Existing(token));
            assert_eq!(bind_invariant(&context, reuse, &[]), Err(error.clone()));
        }
    }

    #[test]
    fn test_kernel_context_bind_extension_commit_cannot_consume_token() {
        let context = test_context::<InvariantExtension>();
        let token = pending_extension_token(&context);
        let freeze = InvariantExtension::Commit(CompletionAction::Freeze);

        assert_eq!(
            bind_invariant(&context, freeze, &[&token]),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_commit` cannot consume its completion token reference".to_owned(),
            )),
        );
        assert!(!context.state.pending_copies.borrow()[&token.id()].committed);

        let retry = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, retry, &[&token]), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert!(!context.state.pending_copies.borrow()[&token.id()].committed);
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_rejects_frozen_token() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));
        token.freeze().unwrap();
        let wait = InvariantExtension::Wait { action: CompletionAction::KeepLive, publish: None };
        assert_eq!(bind_invariant(&context, wait, &[&token]), Err(ProgramError::custom(ReferenceError::Frozen)));
        assert_pending_extension_write(&context, &token, &destination, true);
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_poisoned_token() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));

        let wait = InvariantExtension::Wait { action: CompletionAction::Poison, publish: None };
        assert_eq!(
            bind_invariant(&context, wait, &[&token]),
            Err(ProgramError::custom(ReferenceError::ExecutionPoisoned { reason: "injected token poison".to_owned() })),
        );
        assert_pending_extension_write(&context, &token, &destination, true);
    }

    #[test]
    fn test_kernel_context_bind_extension_commit_preserves_extra_inputs() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let frozen = ArrayReference::new(Array::scalar(3i32).unwrap());
        frozen.freeze().unwrap();
        let commit = InvariantExtension::Commit(CompletionAction::FreezeExtraInput);

        assert_eq!(
            bind_invariant(&context, commit.clone(), &[&token, &frozen]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_pending_extension_write(&context, &token, &destination, false);

        let live = ArrayReference::new(Array::scalar(6i32).unwrap());
        assert_eq!(
            bind_invariant(&context, commit, &[&token, &live]),
            Err(ProgramError::MalformedProgram("`test_invariant_commit` cannot consume reference input 1".to_owned())),
        );
        assert_pending_extension_write(&context, &token, &destination, false);

        let retry = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, retry, &[&token]), Ok(vec![]));
    }

    #[test]
    fn test_kernel_context_bind_extension_wait_preserves_extra_inputs() {
        let context = test_context::<InvariantExtension>();
        let (token, destination) = pending_extension_write(&context);
        let commit = InvariantExtension::Commit(CompletionAction::KeepLive);
        assert_eq!(bind_invariant(&context, commit, &[&token]), Ok(vec![]));

        // Frozen inputs must be rejected before the wait rule can write to the reserved destination.
        let frozen = ArrayReference::new(Array::scalar(3i32).unwrap());
        frozen.freeze().unwrap();
        let wait = InvariantExtension::Wait {
            action: CompletionAction::FreezeExtraInput,
            publish: Some((destination.clone(), 91)),
        };

        assert_eq!(
            bind_invariant(&context, wait, &[&token, &frozen]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert_pending_extension_write(&context, &token, &destination, true);

        let live = ArrayReference::new(Array::scalar(7i32).unwrap());
        let wait = InvariantExtension::Wait { action: CompletionAction::FreezeExtraInput, publish: None };
        assert_eq!(
            bind_invariant(&context, wait, &[&token, &live]),
            Err(ProgramError::MalformedProgram("`test_invariant_wait` cannot consume reference input 1".to_owned())),
        );
        assert!(token.lock_storage().is_ok());
        assert_pending_extension_write(&context, &token, &destination, true);

        let retry =
            InvariantExtension::Wait { action: CompletionAction::Freeze, publish: Some((destination.clone(), 91)) };
        assert_eq!(bind_invariant(&context, retry, &[&token]), Ok(vec![]));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[TestValue::Reference(destination)]),
            Ok(vec![TestValue::Array(Array::scalar(91i32).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_context_bind_extension_release_preserves_live_allocation_on_failure() {
        let context = test_context::<InvariantExtension>();
        let input = ArrayReference::new(Array::scalar(8i32).unwrap());
        let allocated = Rc::new(RefCell::new(None));
        let allocate = InvariantExtension::Allocation { allocated: allocated.clone(), freeze_input: false };
        let outputs = bind_invariant(&context, allocate, &[&input]).unwrap();
        let [TestValue::Reference(allocation)] = outputs.as_slice() else { unreachable!() };

        assert_eq!(*allocated.borrow(), Some(allocation.id()));
        assert_eq!(input.read(), Ok(Array::scalar(8i32).unwrap()));

        // Releasing a root while also using it through another input is illegal even through a view.
        let view = allocation.with_transform(ArrayReferenceTransform::Slice { axes: vec![] }).unwrap();
        let release = InvariantExtension::Release { extra_input: true, freeze_extra_input: false };
        for duplicate in [allocation, &view] {
            assert_eq!(
                bind_invariant(&context, release.clone(), &[allocation, duplicate]),
                Err(ProgramError::MalformedProgram(
                    "`test_invariant_release` cannot use and release the same reference in one instruction".to_owned(),
                )),
            );
            assert!(allocation.lock_storage().is_ok());
            assert_eq!(context.state.initialization.borrow()[&allocation.id()].initialized, vec![false]);
        }

        let frozen = ArrayReference::new(Array::scalar(3i32).unwrap());
        frozen.freeze().unwrap();
        assert_eq!(
            bind_invariant(&context, release, &[allocation, &frozen]),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
        assert!(allocation.lock_storage().is_ok());
        assert_eq!(context.state.initialization.borrow()[&allocation.id()].initialized, vec![false]);

        let live = ArrayReference::new(Array::scalar(9i32).unwrap());
        let release = InvariantExtension::Release { extra_input: true, freeze_extra_input: true };
        assert_eq!(
            bind_invariant(&context, release, &[allocation, &live]),
            Err(ProgramError::MalformedProgram("`test_invariant_release` cannot consume reference input 1".to_owned())),
        );
        assert!(allocation.lock_storage().is_ok());
        assert_eq!(context.state.initialization.borrow()[&allocation.id()].initialized, vec![false]);

        let retry = InvariantExtension::Release { extra_input: false, freeze_extra_input: false };
        assert_eq!(bind_invariant(&context, retry, &[allocation]), Ok(vec![]));
        assert_eq!(allocation.lock_storage().err(), Some(ProgramError::custom(ReferenceError::Frozen)));
        assert!(!context.state.initialization.borrow().contains_key(&allocation.id()));
    }

    #[test]
    fn test_kernel_context_bind_rejects_shared_completion_tokens_across_grid_points() {
        // Serial grid points retire their tokens before the next producer runs. Overlapping executions see a shared
        // live token, which the second producer must reject even when it belongs to another grid point.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let mut builder = TestBuilder::<InvariantExtension>::new();
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let shared = TokenSource::Shared(Rc::new(RefCell::new(None)));
        let producer = KernelOperation::Extension(InvariantExtension::Asynchronous(shared));
        let token = builder.add_instruction(producer, vec![], vec![], None).unwrap()[0];
        let commit = KernelOperation::Extension(InvariantExtension::Commit(CompletionAction::KeepLive));
        builder.add_instruction(commit, vec![], vec![token], None).unwrap();
        let wait =
            KernelOperation::Extension(InvariantExtension::Wait { action: CompletionAction::Freeze, publish: None });
        builder.add_instruction(wait, vec![], vec![token], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![]));

        let executions = definition.interpret_interleavings(vec![], &KernelDebugOptions::new(), 20).unwrap();
        assert_eq!(executions.len(), 20);

        let orders = executions.iter().map(|execution| execution.order()).collect::<BTreeSet<_>>();
        assert_eq!(orders.len(), 20);

        for execution in executions {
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
    fn test_kernel_context_bind_masked_views_project_validity() {
        let reference = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap());
        let validity = Array::matrix(2, 2, vec![false, false, true, false]).unwrap();
        let context = storage_parameter_context::<AllocationExtension>(&reference, Some(validity));

        let operation = MaskedLoadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(1),
        }]);
        let fill = TestValue::Array(Array::vector(vec![-1i32, -2]).unwrap());

        // Only the first element of the selected row is valid, whether or not the caller masks the padding.
        for (mask, expected) in
            [(vec![true, true], vec![3i32, -2]), (vec![true, false], vec![3, -2]), (vec![false, true], vec![-1, -2])]
        {
            let mask = TestValue::Array(Array::vector(mask).unwrap());
            let inputs = [TestValue::Reference(reference.clone()), mask, fill.clone()];
            assert_eq!(
                context.bind(operation.clone(), vec![], &inputs),
                Ok(vec![TestValue::Array(Array::vector(expected).unwrap())]),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_non_reference_at_reference_access_slot() {
        let trace = Rc::new(RefCell::new(KernelTraceState::default()));
        let mut context = test_context::<TestExtension>();
        let state = Rc::get_mut(&mut context.state).unwrap();
        state.coordinate = vec![2];
        state.trace = Some(trace.clone());

        let array = TestValue::Array(Array::scalar(1i32).unwrap());

        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], std::slice::from_ref(&array)),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{REFERENCE_READ_OPERATION_NAME}` input 0 must be an array reference",
            )))),
        );
        assert_eq!(context.state.remaining_steps.get(), 99);

        assert_eq!(
            context.bind(
                KernelOperation::Extension(TestExtension::Commit { strict: false }),
                vec![],
                std::slice::from_ref(&array),
            ),
            Err(ProgramError::Type(TypeError::invalid("`test_commit` input 0 must be an array reference"))),
        );
        assert_eq!(context.state.remaining_steps.get(), 98);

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
    fn test_kernel_context_bind_rejects_consuming_parameter_roots_and_views() {
        for access in [
            ParameterRootAccess::ReadOnly,
            ParameterRootAccess::Unmutated,
            ParameterRootAccess::AtomicOnly,
            ParameterRootAccess::Mutable,
        ] {
            let (context, root) = parameter_context(access);
            let view = root
                .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
                .unwrap();

            for reference in [root.clone(), view] {
                assert_eq!(
                    context.bind(ReferenceFreezeOperation::new(), vec![], &[TestValue::Reference(reference)]),
                    Err(ProgramError::MalformedProgram(format!(
                        "`{REFERENCE_FREEZE_OPERATION_NAME}` cannot consume a kernel parameter reference",
                    ))),
                );
            }

            assert_eq!(root.read(), Ok(Array::vector(vec![1i32, 2]).unwrap()));
        }
    }

    #[test]
    fn test_kernel_context_bind_rejects_non_atomic_parameter_mutations() {
        let replacement = TestValue::Array(Array::vector(vec![99i32, 100]).unwrap());
        let mask = TestValue::Array(Array::vector(vec![true, false]).unwrap());
        let source = TestValue::Reference(ArrayReference::new(Array::vector(vec![50i32, 60]).unwrap()));

        for (access, reason) in [
            (ParameterRootAccess::ReadOnly, "cannot mutate a read-only"),
            (ParameterRootAccess::Unmutated, "cannot mutate an unmutated"),
            (ParameterRootAccess::AtomicOnly, "can only atomically accumulate into an atomic-only"),
        ] {
            let (context, root) = parameter_context(access);
            let parameter = TestValue::Reference(root.clone());
            let inputs = [parameter.clone(), replacement.clone()];
            let tile = [
                parameter.clone(),
                TestValue::Dimension(DimensionValue::constant(0).unwrap()),
                TestValue::Array(Array::vector(vec![99i32]).unwrap()),
            ];
            let masked = [parameter.clone(), replacement.clone(), mask.clone(), replacement.clone()];

            // Copies access the parameter through the destination slot, including in extension rules.
            let copy_inputs = [source.clone(), parameter];
            let copy = TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] };
            for (operation, inputs, name) in [
                (ReferenceWriteOperation::new().into(), &inputs[..], REFERENCE_WRITE_OPERATION_NAME),
                (ReferenceSwapOperation::new().into(), &inputs[..], REFERENCE_SWAP_OPERATION_NAME),
                (ReferenceAddUpdateOperation::new().into(), &inputs[..], REFERENCE_ADD_UPDATE_OPERATION_NAME),
                (
                    TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap().into(),
                    &tile[..],
                    TILE_STORE_OPERATION_NAME,
                ),
                (MaskedStoreOperation::new().into(), &masked[..3], MASKED_STORE_OPERATION_NAME),
                (MaskedSwapOperation::new().into(), &masked[..], MASKED_SWAP_OPERATION_NAME),
                (AsyncCopyOperation::new().into(), &copy_inputs[..], ASYNC_COPY_OPERATION_NAME),
                (KernelOperation::Extension(copy), &copy_inputs[..], "test_copy_into"),
            ] {
                assert_eq!(
                    context.bind(operation, vec![], inputs),
                    Err(ProgramError::MalformedProgram(format!("`{name}` {reason} kernel parameter reference"))),
                );
            }

            assert!(context.state.pending_copies.borrow().is_empty());
            assert_eq!(root.read(), Ok(Array::vector(vec![1i32, 2]).unwrap()));
        }
    }

    #[test]
    fn test_kernel_context_bind_read_only_and_unmutated_parameters() {
        let increment = TestValue::Array(Array::vector(vec![10i32, 20]).unwrap());
        let mask = TestValue::Array(Array::vector(vec![true, false]).unwrap());
        for (access, kind) in
            [(ParameterRootAccess::ReadOnly, "a read-only"), (ParameterRootAccess::Unmutated, "an unmutated")]
        {
            let (context, parameter) = parameter_context(access);
            let inputs = [TestValue::Reference(parameter), increment.clone(), mask.clone()];
            assert_eq!(
                context.bind(ReferenceAtomicAddUpdateOperation::new(), vec![], &inputs[..2]),
                Err(ProgramError::MalformedProgram(format!(
                    "`{REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &inputs),
                Err(ProgramError::MalformedProgram(format!(
                    "`{MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate {kind} kernel parameter reference",
                ))),
            );
            assert_eq!(
                context.bind(ReferenceReadOperation::new(), vec![], &inputs[..1]),
                Ok(vec![TestValue::Array(Array::vector(vec![1i32, 2]).unwrap())]),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_atomic_only_parameter() {
        let (context, parameter) = parameter_context(ParameterRootAccess::AtomicOnly);
        let inputs = [
            TestValue::Reference(parameter.clone()),
            TestValue::Array(Array::vector(vec![10i32, 20]).unwrap()),
            TestValue::Array(Array::vector(vec![true, false]).unwrap()),
        ];

        assert_eq!(context.bind(ReferenceAtomicAddUpdateOperation::new(), vec![], &inputs[..2]), Ok(vec![]));
        assert_eq!(parameter.read(), Ok(Array::vector(vec![11i32, 22]).unwrap()));
        assert_eq!(context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &inputs), Ok(vec![]));
        assert_eq!(parameter.read(), Ok(Array::vector(vec![21i32, 22]).unwrap()));
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &inputs[..1]),
            Err(ProgramError::MalformedProgram(format!(
                "`{REFERENCE_READ_OPERATION_NAME}` can only atomically accumulate into an atomic-only kernel \
                 parameter reference",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_bind_mutable_parameter() {
        // Write-only parameters and read-write parameters with non-atomic mutations share this allowance.
        let (context, parameter) = parameter_context(ParameterRootAccess::Mutable);
        let replacement = Array::vector(vec![99i32, 100]).unwrap();
        let inputs = [TestValue::Reference(parameter.clone()), TestValue::Array(replacement.clone())];
        assert_eq!(context.bind(ReferenceWriteOperation::new(), vec![], &inputs), Ok(vec![]));
        assert_eq!(parameter.read(), Ok(replacement));
    }

    #[test]
    fn test_kernel_context_bind_dynamic_mutation_of_unmutated_parameter() {
        assert_dynamic_mutation(
            BindingExtension::Unmutated { atomic: false },
            Err(ProgramError::MalformedProgram(format!(
                "`{REFERENCE_WRITE_OPERATION_NAME}` cannot mutate an unmutated kernel parameter reference",
            ))),
        );
        assert_dynamic_mutation(
            BindingExtension::Unmutated { atomic: true },
            Err(ProgramError::MalformedProgram(format!(
                "`{REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME}` cannot mutate an unmutated kernel parameter reference",
            ))),
        );
    }

    #[test]
    fn test_kernel_context_bind_dynamic_mutation_of_atomic_only_parameter() {
        assert_dynamic_mutation(
            BindingExtension::AtomicOnly { atomic: false },
            Err(ProgramError::MalformedProgram(format!(
                "`{REFERENCE_WRITE_OPERATION_NAME}` can only atomically accumulate into an atomic-only kernel \
                 parameter reference",
            ))),
        );
        assert_dynamic_mutation(BindingExtension::AtomicOnly { atomic: true }, Ok(vec![Array::scalar(13i32).unwrap()]));
    }

    #[test]
    fn test_kernel_context_bind_synchronous_alias_preserves_root_and_path() {
        let context = test_context::<DeclarationExtension>();
        let root = ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap());
        let view = root
            .with_transform(ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] })
            .unwrap();

        for reference in [root.clone(), view] {
            let input = TestValue::Reference(reference);
            assert_eq!(
                context.bind(
                    KernelOperation::Extension(DeclarationExtension::Alias),
                    vec![],
                    std::slice::from_ref(&input),
                ),
                Ok(vec![input]),
            );
        }

        root.freeze().unwrap();
        assert_eq!(
            context.bind(
                KernelOperation::Extension(DeclarationExtension::Alias),
                vec![],
                &[TestValue::Reference(root)],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
    }

    #[test]
    fn test_kernel_context_bind_rejects_mismatched_synchronous_aliases() {
        // A full slice has the inferred type and the same root, but a different path.
        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap()));
        for extension in [DeclarationExtension::MismatchedRoot, DeclarationExtension::MismatchedPath] {
            let context = test_context::<DeclarationExtension>();
            assert_eq!(
                context.bind(KernelOperation::Extension(extension), vec![], std::slice::from_ref(&root)),
                Err(ProgramError::MalformedProgram(
                    "`test_sync_alias` output 0 must alias reference input 0 with the same root and path".to_owned(),
                )),
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_allocation_alias_preserves_initialization() {
        let context = test_context::<DeclarationExtension>();
        let outputs = context.bind(KernelOperation::Extension(DeclarationExtension::Allocate), vec![], &[]).unwrap();
        let [TestValue::Reference(allocated)] = outputs.as_slice() else { panic!("expected one allocation") };
        let referent = ArrayType::new_static(DataType::I32, [2]);

        assert!(allocated.is_storage_root());
        assert_eq!(allocated.r#type().into_owned(), ReferenceType::new(referent.clone()));
        assert_eq!(
            context
                .state
                .initialization
                .borrow()
                .get(&allocated.id())
                .map(|mask| (mask.addressing.r#type().clone(), mask.initialized.clone())),
            Some((referent, vec![false, false])),
        );

        // Returning a live alias accesses no elements and cannot initialize the underlying allocation.
        let alias = context.bind(KernelOperation::Extension(DeclarationExtension::Alias), vec![], &outputs).unwrap();
        assert_eq!(alias, outputs);
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &alias),
            Err(ProgramError::custom(KernelInterpretationError::UninitializedRead {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_kernel_context_bind_rejects_invalid_alias_declarations() {
        let value = TestValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap()));
        assert_invalid_declaration(
            DeclarationExtension::InvalidAlias { input: 3, output: root.r#type().into_owned() },
            std::slice::from_ref(&root),
            "extension `test_invalid_alias` reference alias output 0 and input 3 must both be array references",
        );
        assert_invalid_declaration(
            DeclarationExtension::InvalidAlias { input: 0, output: root.r#type().into_owned() },
            std::slice::from_ref(&value),
            "extension `test_invalid_alias` reference alias output 0 and input 0 must both be array references",
        );
        assert_invalid_declaration(
            DeclarationExtension::InvalidAlias { input: 0, output: value.r#type().into_owned() },
            std::slice::from_ref(&root),
            "extension `test_invalid_alias` reference alias output 0 and input 0 must both be array references",
        );

        let zero = Array::new(ArrayType::scalar(DataType::Zero), vec![]).unwrap();
        let zero = TestValue::Reference(ArrayReference::new(zero));
        assert_invalid_declaration(
            DeclarationExtension::InvalidAlias { input: 0, output: zero.r#type().into_owned() },
            &[zero],
            "extension `test_invalid_alias` cannot alias zero references with synchronous memory semantics",
        );

        let shorter = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [1])));
        assert_invalid_declaration(
            DeclarationExtension::InvalidAlias { input: 0, output: shorter },
            &[root],
            "extension `test_invalid_alias` reference alias output 0 and input 0 must have matching referent shapes",
        );
    }

    #[test]
    fn test_kernel_context_bind_rejects_unaccounted_reference_outputs() {
        assert_invalid_declaration(
            DeclarationExtension::UnaccountedSynchronousOutput,
            &[],
            "extension `test_unaccounted_sync_output` reference output 0 must declare an allocation or input alias",
        );

        let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
        assert_invalid_declaration(
            DeclarationExtension::UnaccountedCommitOutput,
            &[TestValue::Reference(ArrayReference::new(token))],
            "extension `test_unaccounted_commit_output` reference output 0 must declare an allocation or input alias",
        );
    }

    #[test]
    fn test_kernel_context_bind_rejects_invalid_allocation_outputs() {
        assert_invalid_declaration(
            DeclarationExtension::InvalidAllocation(ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2]))),
            &[],
            "extension `test_invalid_allocation` allocation output 0 must be an array reference",
        );

        let extent = DimensionVariable::new("extent", DimensionBounds::unbounded());
        for referent in [
            ArrayType::scalar(DataType::Token),
            ArrayType::scalar(DataType::Zero),
            ArrayType::new(DataType::I32, Shape::new(vec![extent.into()])),
            ArrayType::new_static(DataType::I32, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![0]))),
        ] {
            assert_invalid_declaration(
                DeclarationExtension::InvalidAllocation(ArrayIrType::Reference(ReferenceType::new(referent))),
                &[],
                "extension `test_invalid_allocation` allocation output 0 requires a physical addressable \
                 array referent",
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_requires_scalar_token_completion_references() {
        for output in [
            ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32))),
            ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::Token, [1]))),
        ] {
            assert_invalid_declaration(
                DeclarationExtension::InvalidAsynchronous(output),
                &[],
                "extension `test_invalid_async` completion output 0 must be a scalar token reference",
            );
        }

        let root = TestValue::Reference(ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap()));
        assert_invalid_declaration(
            DeclarationExtension::InvalidCommit(ReferenceAccessMode::Read),
            std::slice::from_ref(&root),
            "extension `test_invalid_commit` completion input 0 must be a scalar token reference",
        );
        assert_invalid_declaration(
            DeclarationExtension::InvalidWait,
            &[root],
            "extension `test_invalid_wait` completion input 0 must be a scalar token reference",
        );
    }

    #[test]
    fn test_kernel_context_bind_rejects_invalid_commit_effects_and_aliases() {
        let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
        let input = TestValue::Reference(ArrayReference::new(token));
        for extension in
            [DeclarationExtension::InvalidCommit(ReferenceAccessMode::Consume), DeclarationExtension::CommitWithAlias]
        {
            assert_invalid_declaration(
                extension,
                std::slice::from_ref(&input),
                "extension `test_invalid_commit` commit must read only its declared completion reference with no \
                 aliases",
            );
        }
    }

    #[test]
    fn test_kernel_context_bind_scheduled_consumption_scope() {
        let mut context = test_context::<NoKernelExtension>();
        Rc::get_mut(&mut context.state).unwrap().scheduled = true;
        let array = Array::scalar(7i32).unwrap();
        let supplied = ArrayReference::new(array.clone());

        assert_eq!(
            context.bind(ReferenceFreezeOperation::new(), vec![], &[TestValue::Reference(supplied.clone())]),
            Err(ProgramError::MalformedProgram(format!(
                "`{REFERENCE_FREEZE_OPERATION_NAME}` cannot consume a reference allocated in an enclosing region",
            ))),
        );
        assert_eq!(supplied.read(), Ok(array.clone()));

        let value = TestValue::Array(array);
        let local = context.bind(ReferenceNewOperation::new(), vec![], std::slice::from_ref(&value)).unwrap();
        assert_eq!(context.bind(ReferenceFreezeOperation::new(), vec![], &local), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_context_bind_scheduled_extension_replay_cost() {
        let mut context = test_context::<BindingExtension>();
        Rc::get_mut(&mut context.state).unwrap().scheduled = true;
        for (cost, reason) in BindingExtension::INVALID_REPLAY_COSTS {
            assert_eq!(
                context.bind(KernelOperation::Extension(BindingExtension::Inner(cost)), vec![], &[]),
                Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason })),
            );
        }

        assert_eq!(context.bind(KernelOperation::Extension(BindingExtension::Inner(Some(1))), vec![], &[]), Ok(vec![]));
    }

    #[test]
    fn test_kernel_context_bind_scheduled_nested_extension_replay_cost() {
        for (cost, reason) in BindingExtension::INVALID_REPLAY_COSTS {
            assert_nested_replay_cost(cost, Err(ProgramError::custom(KernelSchedulingError::Unsupported { reason })));
        }
        assert_nested_replay_cost(Some(1), Ok(vec![]));
    }

    #[test]
    fn test_initialization_mask_mark_initialized() {
        // The middle columns occupy two disjoint logical ranges. The active mask is indexed in view order.
        let mut mask = InitializationMask::new(&ArrayType::new_static(DataType::I32, [2, 4])).unwrap();
        let columns = [ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(1, 2, 1)];
        assert_eq!(mask.mark_initialized(&columns, Some(&[true, false, false, true])), Ok(()));
        assert_eq!(mask.initialized, [false, true, false, false, false, false, true, false]);

        // A later write leaves previously initialized elements intact even when its mask excludes them.
        assert_eq!(mask.mark_initialized(&columns, Some(&[false, false, true, false])), Ok(()));
        assert_eq!(mask.initialized, [false, true, false, false, false, true, true, false]);
        assert_eq!(mask.mark_initialized(&columns, None), Ok(()));
        assert_eq!(mask.initialized, [false, true, true, false, false, true, true, false]);
    }
}
