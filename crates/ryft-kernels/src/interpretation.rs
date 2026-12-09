//! Contains the host interpreter for qualified kernel calls, which executes kernels on host [`Array`]s through
//! canonical references and program replay.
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
//! initialization, coverage, and disjointness before any storage is created, and it produces the validated reference
//! summary that replay uses to lower each swap whose old value is never used to a store.
//!
//! Input arrays remain immutable. Every invocation owns one private reference root per kernel parameter, which starts
//! from the input array of a read-only or read-write parameter and from uninitialized storage for a write-only
//! parameter. Only the completed roots of writable parameters become results, and a failure never publishes a
//! partially updated array.
//!
//! Uninitialized storage (i.e., write-only roots, the private tiles of masked windows, and scratch storage) is
//! allocated by [`Array::uninitialized`] with the checked storage size of its type. Its zero bytes are a valid encoding
//! of every data type, including types that cannot represent the number zero (e.g., [`DataType::F8E8M0FNU`]), so
//! allocation never requires a numeric zero. No execution observes these contents, because qualification rejects
//! every read that does not follow a definite write, the padding of a masked window is never read or published, and
//! a carried window reloads only the valid elements that the previous step published.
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
//! qualification, so replay executes it as the equivalent `reference_write` or [`MaskedStoreOperation`], which reads
//! nothing. Its trace entry records a write, and its unused result is uninitialized storage that the numerical checks
//! never inspect. A [`WindowMaskOperation`](crate::memory::WindowMaskOperation) returns the validity of the elements
//! that its reference selects without accessing storage, and every element of a window without recorded validity (e.g.,
//! an in-bounds window) is valid. A [`ScratchOperation`](crate::memory::ScratchOperation) allocates fresh
//! uninitialized storage on every binding.
//!
//! An [`AsyncCopyOperation`](crate::memory::AsyncCopyOperation) captures the initialized source elements when it is
//! issued, reserves its source against mutation and its destination against any access, and records a pending copy
//! under a fresh completion token. Conflicting source and destination views of the same root fail with
//! [`KernelInterpretationError::OverlappingCopy`], and any runtime access that conflicts with an active reservation
//! fails with [`KernelInterpretationError::PendingCopyAccess`]. The matching
//! [`WaitOperation`](crate::memory::WaitOperation) removes that pending copy and only then writes its destination. A
//! wait on an unknown or consumed token fails with [`KernelInterpretationError::UnknownCopyToken`], and a grid point
//! that completes with pending copies fails with [`KernelInterpretationError::PendingCopies`] before any of its
//! windows are published. The token of an asynchronous extension operation must be a fresh storage root reference and
//! is pending under the [`KernelExtension::completion_protocol`] of that operation, together with its declared access
//! reservations, until an extension wait of the same protocol consumes it, while the interpretation rules of the
//! extension perform its data movement. A commit or wait that does not follow the protocol of the producer of its
//! token, including a portable wait of an extension token and an extension commit or wait of a portable copy, fails
//! with [`KernelInterpretationError::IncompatibleCompletion`] before it runs, and a failing extension commit or wait
//! leaves its pending token intact, so no deferred write is published. Ordinary reference effects retain their
//! existing semantics. The host traversal chooses one admitted order for parallel atomic updates, and it does not
//! promise bitwise agreement across other valid floating-point orders.
//! [`KernelDefinition::interpret_interleavings`] and [`KernelDefinition::interpret_random_interleavings`] explore the
//! other orders of admitted kernels.
//!
//! Replay binds every operation through a private qualified context. That context records a trace entry when tracing,
//! charges one replay step, applies the optional numerical checks, and handles the kernel memory operations above. It
//! interprets every other operation through its canonical eager rule, and replays the regions that such a rule enters
//! through the same context, so nested operations undergo the same checks and every region entry also consumes a
//! replay step.
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::interpret`] interprets a definition with no step limit, because kernel bodies admit only
//!     bounded loops. Its `maximum_programs` argument bounds the work of qualification, which is grid enumeration and
//!     the first-or-later cases of carried axes. After scalar prefetch specialization, qualification evaluates a
//!     parameter's mapping at every grid point when
//!     [`BlockMapping::tiling_axes`](crate::mappings::BlockMapping::tiling_axes) cannot recognize it or when multiple
//!     block axes use the same grid coordinate (e.g., the diagonal element starts `(i, i)`). A grid larger than
//!     `maximum_programs` is not enumerated for a parameter that is not write-only and whose starts are single-input
//!     affine, as the diagonal ones are, under the conditions of [launch qualification](crate::initialization).
//!     Qualification also analyzes the body once for every combination of a first and a later case of the sequential
//!     grid axes that carry a window, and a launch with more than one such case and more cases than
//!     `maximum_programs` is rejected even when no parameter is enumerated. Ordinary
//!     [`Program::interpret`](ryft_core::Program::interpret) of a `kernel_call` takes the same path with
//!     [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`].
//!   - [`KernelDefinition::interpret_with_limits`] caps both the number of grid points, whether or not qualification
//!     enumerates them, and the number of replay steps (i.e., operation bindings and region entries) across the whole
//!     invocation.
//!   - [`KernelDefinition::interpret_with_options`] applies the caps and numerical checks of a [`KernelDebugOptions`],
//!     which [`KernelDebugOptions::with_maximum_programs`], [`KernelDebugOptions::with_maximum_steps`],
//!     [`KernelDebugOptions::with_nan_checks`], and [`KernelDebugOptions::with_inf_checks`] configure, without
//!     allocating or formatting trace entries.
//!   - [`KernelDefinition::interpret_with_trace`] applies the same [`KernelDebugOptions`] and additionally records a
//!     [`KernelTraceEntry`] for every attempted operation binding (or only at the grid point selected by
//!     [`KernelDebugOptions::with_coordinate_filter`]), with a [`KernelTraceAccess`] for each of its reference
//!     accesses.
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
//! ```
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

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};
use std::rc::Rc;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReference, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, AttachedRegions, Complex, Context, DataType,
    DimensionValue, Domain, EagerContext, EagerInterpretationDriver, InstructionId, InterpretableOperation,
    InterpretationDriver, Operation, ProgramError, Provenance, ProvenanceScope, ProvenanceState, ReferenceAccessMode,
    ReferenceId, ReferenceWriteOperation, RegionArena, RegionDriver, RegionInterpreter, RegionRef, TypeError, Typed,
    TypedProgram, ValueResolution, validated_reference_access_descriptors,
};
use thiserror::Error;

use crate::calls::{KernelCallOperation, KernelDefinition};
use crate::initialization::{KernelInitializationError, validated_kernel_references};
use crate::mappings::BoundaryPolicy;
use crate::memory::{KernelMemoryError, MaskedStoreOperation, WINDOW_MASK_OPERATION_NAME};
use crate::operations::{
    KernelCompletionProtocol, KernelExtension, KernelExtensionMemory, KernelOperation, admits_completion,
};
use crate::validation::{KernelParameterAccess, KernelReferenceOperation, KernelReferenceSummary, KernelSwapLowering};

// TODO(eaplatanios): Review this module.

/// Failure of the host interpreter while it replays a qualified kernel body. The replay fails when an enabled
/// numerical check finds a NaN or infinity, when the asynchronous copy protocol is violated at runtime, or when a
/// debug entry point exhausts its replay step limit. Qualification failures are reported separately as
/// [`KernelInitializationError`]s. The debugging limits and checks never alter the device semantics of the kernel.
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
    Inf {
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

    #[error("kernel interpretation exceeded {maximum_steps} steps at grid point {coordinate:?} in `{operation}`")]
    StepLimit { maximum_steps: usize, coordinate: Vec<usize>, operation: &'static str, provenance: Provenance },
}

/// Default host replay budget of [`KernelDebugOptions`], counting operation bindings and region entries across the
/// entire grid. Counting region entries also bounds loops with constant conditions and empty bodies. Only the debug
/// entry points [`KernelDefinition::interpret_with_limits`], [`KernelDefinition::interpret_with_options`], and
/// [`KernelDefinition::interpret_with_trace`] apply a step limit. [`KernelDefinition::interpret`],
/// [`KernelCall`](crate::authoring::KernelCall) for host arrays, and ordinary program interpretation of a
/// `kernel_call` replay without one, because kernel bodies admit only bounded loops. This limit is excluded from
/// semantic identity.
pub const DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS: usize = 1_000_000;

/// Default qualification budget (refer to [`VerifiedKernel::new`](crate::compilation::VerifiedKernel::new)). Ordinary
/// [`Program::interpret`](ryft_core::Program::interpret) of a `kernel_call` and
/// [`KernelCall`](crate::authoring::KernelCall) for host arrays qualify with it. So does everything that decides a call
/// before it runs (i.e., [`verify_kernel_call`](crate::authoring::verify_kernel_call) when a call is staged or batched
/// and the partial evaluation of a call), and a call whose qualification may exceed it declares an assertion (refer to
/// [`KernelCallOperation`]). [`KernelDebugOptions`] also uses the bound as a hard cap on grid points for
/// [`KernelDefinition::interpret_with_options`] and [`KernelDefinition::interpret_with_trace`].
/// [`KernelDefinition::interpret`] and [`KernelDefinition::interpret_with_limits`] accept an explicit bound instead.
/// This host resource limit has no effect on a kernel's semantic identity or its device launch limits.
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

    /// Maximum operation bindings and region entries across the invocation.
    maximum_steps: usize,

    /// Rejects NaNs in ordinary floating-point or complex operation inputs and outputs and in updated elements of
    /// in-place additive reference accumulations.
    nan_checks: bool,

    /// Rejects infinities in ordinary floating-point or complex operation inputs and outputs and in updated elements
    /// of in-place additive reference accumulations.
    inf_checks: bool,

    /// Optional logical grid coordinate to which trace entry collection is restricted.
    coordinate_filter: Option<Vec<usize>>,
}

impl KernelDebugOptions {
    /// Creates default host debugging options with [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`],
    /// [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`], numerical checks disabled, and no trace coordinate filter.
    #[inline]
    pub const fn new() -> Self {
        Self {
            maximum_programs: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            maximum_steps: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS,
            nan_checks: false,
            inf_checks: false,
            coordinate_filter: None,
        }
    }

    /// Returns these options with `maximum_programs` as the maximum logical grid size admitted before storage is
    /// allocated. A launch with more grid points fails before qualification, even when qualification would not
    /// enumerate them. The default is [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS`].
    #[inline]
    pub const fn with_maximum_programs(mut self, maximum_programs: usize) -> Self {
        self.maximum_programs = maximum_programs;
        self
    }

    /// Returns these options with `maximum_steps` as the maximum number of operation bindings and region entries
    /// across the invocation. Zero permits an empty grid but rejects the first body entry of a non-empty launch. The
    /// default is [`DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS`].
    #[inline]
    pub const fn with_maximum_steps(mut self, maximum_steps: usize) -> Self {
        self.maximum_steps = maximum_steps;
        self
    }

    /// Returns these options with NaN checking enabled when `nan_checks` is `true` and disabled otherwise. While it is
    /// enabled, every operation binding inspects its ordinary floating-point and complex array inputs before the
    /// operation runs and its array outputs and any updated elements of an in-place additive reference accumulation
    /// after it, and the interpretation fails with [`KernelInterpretationError::Nan`] at the first element that is
    /// NaN, or whose real or imaginary component is NaN. Infinities are allowed unless [`Self::with_inf_checks`] is
    /// also enabled. Other reference storage is never read for this check, and the check never changes data types,
    /// rounding, or accumulation. NaN checking is disabled by default.
    #[inline]
    pub const fn with_nan_checks(mut self, nan_checks: bool) -> Self {
        self.nan_checks = nan_checks;
        self
    }

    /// Returns these options with infinity checking enabled when `inf_checks` is `true` and disabled otherwise. While
    /// it is enabled, every operation binding inspects its ordinary floating-point and complex array inputs before the
    /// operation runs and its array outputs and any updated elements of an in-place additive reference accumulation
    /// after it, and the interpretation fails with [`KernelInterpretationError::Inf`] at the first element that is
    /// positive or negative infinity, or whose real or imaginary component is infinite. Other reference storage is
    /// never read for this check, and the check never changes data types, rounding, or accumulation. Infinity checking
    /// is disabled by default.
    #[inline]
    pub const fn with_inf_checks(mut self, inf_checks: bool) -> Self {
        self.inf_checks = inf_checks;
        self
    }

    /// Returns these options restricted to recording [`KernelTraceEntry`] items only at `coordinate` during
    /// [`KernelDefinition::interpret_with_trace`]. Replay step budgets, qualification, and numerical checks still
    /// execute across the complete grid.
    #[inline]
    pub fn with_coordinate_filter(mut self, coordinate: Vec<usize>) -> Self {
        self.coordinate_filter = Some(coordinate);
        self
    }

    /// Returns these options with any trace coordinate filter cleared so that
    /// [`KernelDefinition::interpret_with_trace`] records entries across every grid point.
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

    /// Returns the maximum number of operation bindings and region entries across the invocation.
    #[inline]
    pub const fn maximum_steps(&self) -> usize {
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
    pub const fn inf_checks(&self) -> bool {
        self.inf_checks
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

/// One attempted operation binding during host replay, which [`KernelDefinition::interpret_with_trace`] records.
/// Entries precede effects and the resolution of reference views, so the final entry is retained when its operation
/// fails, with the accesses whose views were resolved before the failure. Reference identities are numbered by first
/// observation within this invocation, independent of the allocation IDs of the process. Budget checks for region
/// entries do not create operation entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelTraceEntry {
    /// Logical program coordinate in the declared grid order.
    coordinate: Vec<usize>,

    /// Canonical operation name.
    operation: &'static str,

    /// Canonical provenance active at this binding.
    provenance: Provenance,

    /// Input reference accesses in the operation's declared effect order.
    accesses: Vec<KernelTraceAccess>,

    /// Identities of the copies pending before this operation starts, numbered within this invocation.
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

    /// Returns the canonical provenance active at this binding.
    #[inline]
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    /// Returns the input reference accesses in the operation's declared effect order.
    #[inline]
    pub fn accesses(&self) -> &[KernelTraceAccess] {
        &self.accesses
    }

    /// Returns the identities of the copies pending before this operation starts, numbered within this invocation
    /// and in ascending order.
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

    /// Exact canonical reference access mode.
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

    /// Returns the exact canonical reference access mode.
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
    /// than `maximum_programs` is not enumerated for a parameter that is not write-only and whose starts are
    /// single-input affine, under the conditions of [launch qualification](crate::initialization). For example, with
    /// unit blocks and diagonal element starts `(i, i)`, both block axes use `i`. A read-only parameter with that
    /// mapping qualifies with any `maximum_programs`, while a write-only one requires enumerating the grid, because
    /// the union of its windows must cover the output. Grid points are not capped when no parameter requires
    /// enumeration, and replay has no step limit because kernel bodies admit only bounded loops. Use
    /// [`Self::interpret_with_limits`] or [`Self::interpret_with_options`] to bound both.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `maximum_programs`: Maximum grid size that qualification enumerates, and maximum number of first-or-later
    ///     cases that it analyzes the body in when sequential grid axes carry a window. Qualification rejects a larger
    ///     grid that it must enumerate, and a launch with more than one such case and more cases than this, before
    ///     allocating reference storage or replaying a body. It accepts a grid of any size that it need not enumerate
    ///     and whose cases fit.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when the inputs do not match the functional signature, when scalar prefetch
    /// specialization or qualification fails (e.g., with a [`KernelInitializationError`] for an uninitialized read, a
    /// dynamic grid extent, a grid larger than `maximum_programs` that must be enumerated, or more first-or-later cases
    /// than `maximum_programs`), or when replay fails.
    /// Replay fails when a canonical operation fails, when an access reads the padding of a masked window (i.e.,
    /// [`KernelMemoryError::UnmaskedWindowAccess`]), or when the asynchronous copy protocol is violated (e.g.,
    /// [`KernelInterpretationError::UnknownCopyToken`], [`KernelInterpretationError::PendingCopyAccess`], or
    /// [`KernelInterpretationError::PendingCopies`]). Errors that this crate defines are wrapped with
    /// [`ProgramError::custom`] and recovered with [`ProgramError::downcast_custom`].
    pub fn interpret(&self, inputs: Vec<Array>, maximum_programs: usize) -> Result<Vec<Array>, ProgramError> {
        self.interpret_recorded(inputs, maximum_programs, None, false, false, None, None)
    }

    /// Interprets this definition with explicit host grid and replay limits. A replay step is an operation binding or
    /// region entry, so empty loop bodies still consume the budget. All grid points share one counter, and nested
    /// region replay preserves the original instruction provenance. Limit failures discard private output storage.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `maximum_programs`: Maximum number of grid points allowed before qualification begins, even when
    ///     qualification would not enumerate them, and also the budget of that qualification.
    ///   - `maximum_steps`: Maximum operation bindings and region entries across the invocation. Zero permits an
    ///     empty grid but rejects the first body entry of a non-empty launch.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::interpret`], a [`KernelInitializationError::QualificationLimit`] when the grid
    /// has more than `maximum_programs` points, and a [`KernelInterpretationError::StepLimit`] when replay exceeds
    /// `maximum_steps`.
    pub fn interpret_with_limits(
        &self,
        inputs: Vec<Array>,
        maximum_programs: usize,
        maximum_steps: usize,
    ) -> Result<Vec<Array>, ProgramError> {
        self.interpret_recorded(inputs, maximum_programs, Some(maximum_steps), false, false, None, None)
    }

    /// Interprets this definition under the grid and step limits and numerical checks of `options` without allocating
    /// or formatting operation trace entries. Any [`KernelDebugOptions::coordinate_filter`] on `options` affects only
    /// trace collection and does not restrict replay or numerical checks.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Arrays in the definition's ordinary input order, followed by any scalar prefetch values.
    ///   - `options`: Host grid and replay limits and optional NaN and infinity checks.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::interpret_with_limits`] for the limits of `options`, a
    /// [`KernelInterpretationError::Nan`] when NaN checks are enabled and an inspected value or in-place additive
    /// reference update contains a NaN, and a [`KernelInterpretationError::Inf`] when infinity checks are enabled and
    /// an inspected value or in-place additive reference update contains positive or negative infinity.
    pub fn interpret_with_options(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
    ) -> Result<Vec<Array>, ProgramError> {
        self.interpret_recorded(
            inputs,
            options.maximum_programs,
            Some(options.maximum_steps),
            options.nan_checks,
            options.inf_checks,
            None,
            None,
        )
    }

    /// Interprets this definition with an operation trace retained on success or failure. Existing entries are cleared
    /// before qualification, so a qualification failure leaves an empty trace. The trace records attempted bindings,
    /// exact reference accesses, pending copy tokens, and original source provenance, restricted to
    /// [`KernelDebugOptions::coordinate_filter`] when set. No array contents are recorded. Host limits and numerical
    /// checks have the same meaning as in [`Self::interpret_with_options`].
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

    /// Shares ordinary replay with the bounded orders that the scheduler selects. Only the scheduler supplies an
    /// explicit order, together with the reference summary of the qualification that it performed once for every
    /// order, and it has already checked that the body is a flat region and generated every instruction occurrence
    /// exactly once. Each order still replays with fresh storage and runtime state.
    pub(super) fn interpret_in_order(
        &self,
        inputs: Vec<Array>,
        options: &KernelDebugOptions,
        order: Option<(&[usize], Rc<KernelReferenceSummary>)>,
        trace: &mut Vec<KernelTraceEntry>,
    ) -> Result<Vec<Array>, ProgramError> {
        trace.clear();
        let state = Rc::new(RefCell::new(KernelTraceState {
            coordinate_filter: options.coordinate_filter.clone(),
            ..Default::default()
        }));
        let result = self.interpret_recorded(
            inputs,
            options.maximum_programs,
            Some(options.maximum_steps),
            options.nan_checks,
            options.inf_checks,
            Some(state.clone()),
            order,
        );
        *trace = std::mem::take(&mut state.borrow_mut().entries);
        result
    }

    /// Runs the ordinary interpreter with optional debug limits, optional numerical checks, and an optional trace
    /// collector local to the invocation.
    fn interpret_recorded(
        &self,
        inputs: Vec<Array>,
        maximum_programs: usize,
        maximum_steps: Option<usize>,
        nan_checks: bool,
        inf_checks: bool,
        trace: Option<Rc<RefCell<KernelTraceState>>>,
        order: Option<(&[usize], Rc<KernelReferenceSummary>)>,
    ) -> Result<Vec<Array>, ProgramError> {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let regions = AttachedRegions::from(vec![self.body().clone()]);
        let driver = EagerInterpretationDriver::new(&regions);
        self.operation()
            .interpret_with_budget(
                &context,
                &driver,
                &inputs.into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>(),
                maximum_programs,
                maximum_steps,
                nan_checks,
                inf_checks,
                trace,
                order,
            )?
            .into_iter()
            .map(|value| match value {
                ArrayIrValue::Array(array) => Ok(array),
                _ => Err(ProgramError::MalformedProgram("kernel interpreter returned a non-array result".to_owned())),
            })
            .collect()
    }
}

impl KernelCallOperation {
    /// Qualifies and executes an attached body without relying on a previously constructed definition's summary.
    /// `maximum_programs` is the qualification budget of [`validated_kernel_references`], which bounds grid enumeration
    /// and the first-or-later cases of carried axes. The debug entry points supply `maximum_steps`, which also caps the
    /// number of grid points before qualification, while ordinary interpretation passes [`None`] and replays without
    /// either limit.
    #[allow(clippy::too_many_arguments)]
    fn interpret_with_budget<Extension, D>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
        maximum_programs: usize,
        maximum_steps: Option<usize>,
        nan_checks: bool,
        inf_checks: bool,
        trace: Option<Rc<RefCell<KernelTraceState>>>,
        order: Option<(&[usize], Rc<KernelReferenceSummary>)>,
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
        let body = driver.region(0)?;
        let output_types = self.infer_output_types(
            &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
            std::slice::from_ref(body.interface()),
        )?;
        if !self.prefetch_types().is_empty() {
            let ordinary_count = inputs.len() - self.prefetch_types().len();
            let prefetched = inputs[ordinary_count..]
                .iter()
                .zip(self.prefetch_types())
                .map(|(value, r#type)| {
                    let ArrayIrValue::Array(array) = value else {
                        unreachable!("the validated prefetch signature contains only arrays");
                    };
                    with_sharding_of(array.clone(), r#type)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let definition = KernelDefinition::new(self.clone(), body.to_program()).map_err(ProgramError::custom)?;
            let specialized = definition.specialize_prefetch(&prefetched).map_err(ProgramError::custom)?;
            let regions = AttachedRegions::from(vec![specialized.body().clone()]);
            let driver = EagerInterpretationDriver::new(&regions);
            // The specialized call types its results from the ordinary inputs alone, so the results take the types
            // inferred from all inputs, which also vary along the manual axes along which only a prefetch varies.
            return specialized
                .operation()
                .interpret_with_budget(
                    context,
                    &driver,
                    &inputs[..ordinary_count],
                    maximum_programs,
                    maximum_steps,
                    nan_checks,
                    inf_checks,
                    trace,
                    order,
                )?
                .into_iter()
                .zip(&output_types)
                .map(|(value, r#type)| {
                    let (ArrayIrValue::Array(array), ArrayIrType::Array(r#type)) = (value, r#type) else {
                        unreachable!("kernel results are arrays");
                    };
                    with_sharding_of(array, r#type).map(ArrayIrValue::Array)
                })
                .collect();
        }
        let extents = self.grid().static_extents().ok_or_else(|| {
            ProgramError::custom(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })
        })?;
        let points = self.grid().points(&extents).map_err(ProgramError::custom)?;
        if maximum_steps.is_some() && points.len() > maximum_programs {
            return Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs: points.len(),
                maximum: maximum_programs,
            }));
        }
        let (order, references) = match order {
            Some((order, references)) => (Some(order), references),
            None => {
                let references =
                    validated_kernel_references(body, self, maximum_programs).map_err(ProgramError::custom)?;
                (None, Rc::new(references))
            }
        };
        // Kernel bodies admit only bounded loops, so ordinary interpretation needs no step limit and replays with a
        // budget that it cannot exhaust.
        let maximum_steps = maximum_steps.unwrap_or(usize::MAX);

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
                Ok(ArrayReference::new(with_sharding_of(array, parameter.r#type().as_ref())?))
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;
        let remaining_steps = Rc::new(Cell::new(maximum_steps));
        let provenance = Rc::new(ProvenanceState::new());
        let mut scheduled = Vec::new();
        for coordinate in points {
            let mut validity = BTreeMap::new();
            let mut publications = Vec::new();
            let mut windows = self
                .parameters()
                .iter()
                .zip(&roots)
                .map(|(parameter, root)| {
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
                        // so every tile loads its valid elements. The root of a write-only parameter starts with the
                        // zero bytes of uninitialized storage, so the load is deterministic, and qualification admits
                        // no read of any other write-only tile before the body writes the elements that it reads.
                        copy_window(&source, &selected)?;
                        let mask_type = tile_type.clone().with_data_type(DataType::Boolean);
                        let addressing = ArrayAddressing::new(mask_type.clone())?;
                        let mut index = vec![0; tile_type.rank()];
                        let mut elements = Vec::with_capacity(addressing.element_count());
                        for _ in 0..addressing.element_count() {
                            elements.push(
                                index.iter().zip(valid_shape.dimensions()).all(|(&index, &extent)| index < extent),
                            );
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
                    let value = ArrayIrValue::Reference(reference);
                    if value.r#type().as_ref() != &parameter.body_type() {
                        return Err(ProgramError::MalformedProgram(
                            "kernel window type differs from its declared canonical body type".to_owned(),
                        ));
                    }
                    Ok(value)
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            windows.extend(
                self.coordinate_types()
                    .iter()
                    .zip(&coordinate)
                    .map(|(r#type, &index)| DimensionValue::new(r#type.clone(), index).map(ArrayIrValue::Dimension))
                    .collect::<Result<Vec<_>, _>>()?,
            );
            let qualified = QualifiedKernelContext {
                eager: *context,
                validity,
                references: references.clone(),
                arena: body.arena(),
                instruction: Rc::new(Cell::new(None)),
                coordinate,
                maximum_steps,
                remaining_steps: remaining_steps.clone(),
                nan_checks,
                inf_checks,
                provenance: provenance.clone(),
                pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
                trace: trace.clone(),
            };
            if order.is_some() {
                scheduled.push(Some(RegionInterpreter::new(qualified, body, windows)?));
                continue;
            }
            qualified.validate_step(self.name())?;
            qualified.replay_region(body, windows)?;
            let pending = qualified.pending_copies.borrow().len();
            if pending != 0 {
                return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                    count: pending,
                    coordinate: qualified.coordinate.clone(),
                }));
            }
            for (source, destination) in publications {
                copy_window(&source, &destination)?;
            }
        }
        if let Some(order) = order {
            let instruction_count = body.instructions().len();
            let mut started = vec![false; scheduled.len()];
            let mut positions = vec![0; scheduled.len()];
            for &program in order {
                let state = scheduled[program].take().unwrap();
                if !started[program] {
                    state.context().validate_step(self.name())?;
                    started[program] = true;
                }
                state.context().instruction.set(Some(InstructionId::new(body.id(), positions[program])));
                positions[program] += 1;
                let state = state.step()?;
                if positions[program] == instruction_count {
                    let pending = state.context().pending_copies.borrow().len();
                    if pending != 0 {
                        return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                            count: pending,
                            coordinate: state.context().coordinate.clone(),
                        }));
                    }
                    state.finish()?;
                } else {
                    scheduled[program] = Some(state);
                }
            }
            for (program, state) in scheduled.into_iter().enumerate() {
                let Some(state) = state else {
                    continue;
                };
                if !started[program] {
                    state.context().validate_step(self.name())?;
                }
                let pending = state.context().pending_copies.borrow().len();
                if pending != 0 {
                    return Err(ProgramError::custom(KernelInterpretationError::PendingCopies {
                        count: pending,
                        coordinate: state.context().coordinate.clone(),
                    }));
                }
                state.finish()?;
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
        // The body of a staged call is replayed in the simplified form that a definition of it holds, so the
        // interpretation of a program does not depend on whether that program was simplified first.
        let regions = AttachedRegions::from(vec![driver.region(0)?.to_program().into_simplified()?]);
        let driver = EagerInterpretationDriver::new(&regions);
        self.interpret_with_budget(
            context,
            &driver,
            inputs,
            DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            None,
            false,
            false,
            None,
            None,
        )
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

/// Private replay authority created only after the entire attached body passes initialization qualification.
/// Portable eager rules remain unchanged, and their child region driver (i.e., [`QualifiedKernelDriver`]) retains
/// this authority across recursion.
#[derive(Clone)]
struct QualifiedKernelContext<Extension: Operation<Type = ArrayIrType>> {
    /// Canonical eager arithmetic and reference semantics.
    eager: EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Valid coordinates of each tile. Private physical padding never counts as readable full array storage.
    validity: BTreeMap<ReferenceId, ArrayReference<Array>>,

    /// Validated summary of the attached body, which classifies every swap as a store or an exchange.
    references: Rc<KernelReferenceSummary>,

    /// Arena of the attached body, whose instruction identities are the only ones that [`Self::references`]
    /// classifies. A region that a rule creates belongs to another arena, whose numerical instruction identities may
    /// coincide with those of the body. The body stays borrowed for the whole invocation, so no other live arena shares
    /// its address.
    arena: *const RegionArena<ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Body instruction whose replay step is in progress. Each operation binding clears it unconditionally before
    /// executing so that nested rule bindings never inherit the enclosing instruction identity.
    instruction: Rc<Cell<Option<InstructionId>>>,

    /// Logical program being replayed for diagnostics.
    coordinate: Vec<usize>,

    /// Host step limit of the whole invocation, retained for exact diagnostics.
    maximum_steps: usize,

    /// Remaining replay steps, shared across every grid point and nested region of this invocation.
    remaining_steps: Rc<Cell<usize>>,

    /// Whether NaN checking is enabled across bound ordinary values and in-place additive reference accumulations.
    nan_checks: bool,

    /// Whether infinity checking is enabled across bound ordinary values and in-place additive reference
    /// accumulations.
    inf_checks: bool,

    /// Canonical provenance composition during ordinary program replay, which restores the enclosing provenance even
    /// when a step fails.
    provenance: Rc<ProvenanceState>,

    /// Source snapshots, active view reservations, and reserved destinations awaiting their canonical completion
    /// tokens.
    pending_copies: Rc<RefCell<BTreeMap<ReferenceId, PendingCopy>>>,

    /// Optional observer shared across all points and attached regions.
    trace: Option<Rc<RefCell<KernelTraceState>>>,
}

impl<Extension: Operation<Type = ArrayIrType>> QualifiedKernelContext<Extension> {
    /// Charges one bounded replay step before any instruction or region entry can perform effects, and fails with a
    /// [`KernelInterpretationError::StepLimit`] when the invocation has no steps left.
    fn validate_step(&self, operation: &'static str) -> Result<(), ProgramError> {
        let remaining = self.remaining_steps.get();
        if remaining == 0 {
            return Err(ProgramError::custom(KernelInterpretationError::StepLimit {
                maximum_steps: self.maximum_steps,
                coordinate: self.coordinate.clone(),
                operation,
                provenance: self.provenance.current(),
            }));
        }
        self.remaining_steps.set(remaining - 1);
        Ok(())
    }

    /// Validates that `values` contain no NaN when [`Self::nan_checks`] is enabled and no infinity when
    /// [`Self::inf_checks`] is enabled, inspecting only elements where `active_mask` is `true` when supplied.
    fn validate_numerical(
        &self,
        operation: &'static str,
        position: &'static str,
        values: &[ArrayIrValue<Array>],
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        if !self.nan_checks && !self.inf_checks {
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
                    if self.nan_checks && scalar.is_nan() {
                        return Err(ProgramError::custom(KernelInterpretationError::Nan {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.coordinate.clone(),
                            provenance: self.provenance.current(),
                        }));
                    }
                    if self.inf_checks && scalar.is_infinite() {
                        return Err(ProgramError::custom(KernelInterpretationError::Inf {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.coordinate.clone(),
                            provenance: self.provenance.current(),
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
                    if self.nan_checks && (scalar.re.is_nan() || scalar.im.is_nan()) {
                        return Err(ProgramError::custom(KernelInterpretationError::Nan {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.coordinate.clone(),
                            provenance: self.provenance.current(),
                        }));
                    }
                    if self.inf_checks && (scalar.re.is_infinite() || scalar.im.is_infinite()) {
                        return Err(ProgramError::custom(KernelInterpretationError::Inf {
                            operation,
                            position,
                            value,
                            element,
                            data_type,
                            coordinate: self.coordinate.clone(),
                            provenance: self.provenance.current(),
                        }));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates that none of the reference accesses of `operation` touch a pending completion token (except at
    /// `completion_input_index`) or conflict with any active source or destination reservation in
    /// [`Self::pending_copies`].
    fn validate_reservations(
        &self,
        operation: &KernelOperation<Extension>,
        selected_references: &BTreeMap<usize, ArrayReference<Array>>,
        completion_input_index: Option<usize>,
        active_mask: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        let pending_copies = self.pending_copies.borrow();
        if pending_copies.is_empty() {
            return Ok(());
        }
        for (input_index, mode) in operation.effects().reference_accesses() {
            if completion_input_index == Some(input_index) {
                continue;
            }
            let Some(reference) = selected_references.get(&input_index) else {
                continue;
            };
            if pending_copies.contains_key(&reference.id()) {
                return Err(ProgramError::custom(KernelInterpretationError::PendingCopyAccess {
                    operation: operation.name(),
                    token: reference.id(),
                }));
            }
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
                            operation: operation.name(),
                            token,
                        }));
                    }
                }
            }
        }
        Ok(())
    }

    /// Projects a tile's validity through the same canonical transforms as the accessed reference. This includes
    /// indexed axes and nested slices. The mask has the same shape but owns independent immutable Boolean storage.
    fn window_validity(&self, reference: &ArrayReference<Array>) -> Result<Option<Array>, ProgramError> {
        let Some(validity) = self.validity.get(&reference.id()) else {
            return Ok(None);
        };
        let mut selected = validity.clone();
        for transform in reference.path().transforms() {
            selected = selected.with_transform(transform.clone())?;
        }
        selected.read().map(Some)
    }

    /// Validates that `token` is a root completion reference in [`Self::pending_copies`] that admits a commit when
    /// `commit` is `true`, or otherwise a wait of `operation` under `protocol` (i.e., [`None`] for the portable wait),
    /// without mutating [`Self::pending_copies`].
    fn validate_completion(
        &self,
        operation: &'static str,
        token: &ArrayReference<Array>,
        protocol: Option<KernelCompletionProtocol>,
        commit: bool,
    ) -> Result<(), ProgramError> {
        if !token.is_storage_root() {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation}` completion token must be a storage root reference",
            )));
        }
        let pending_copies = self.pending_copies.borrow();
        let pending = pending_copies
            .get(&token.id())
            .ok_or_else(|| ProgramError::custom(KernelInterpretationError::UnknownCopyToken { token: token.id() }))?;
        if !admits_completion(pending.protocol, pending.committed, protocol, commit) {
            return Err(ProgramError::custom(KernelInterpretationError::IncompatibleCompletion {
                operation,
                token: token.id(),
            }));
        }
        Ok(())
    }

    /// Applies a commit when `commit` is `true`, or otherwise a wait of `operation` that follows `protocol` (i.e.,
    /// [`None`] for the portable wait), to the pending completion of `token`, after checking that it follows the
    /// protocol of the producer of the token. A commit only records that it observed the token, and a wait removes and
    /// returns the pending completion so that the caller can publish its deferred writes.
    fn complete(
        &self,
        operation: &'static str,
        token: &ArrayReference<Array>,
        protocol: Option<KernelCompletionProtocol>,
        commit: bool,
    ) -> Result<Option<PendingCopy>, ProgramError> {
        self.validate_completion(operation, token, protocol, commit)?;
        let mut pending_copies = self.pending_copies.borrow_mut();
        if commit {
            pending_copies.get_mut(&token.id()).unwrap().committed = true;
            return Ok(None);
        }
        Ok(pending_copies.remove(&token.id()))
    }

    /// Replays `region` one instruction at a time, recording each instruction of the attached body arena so that
    /// [`Context::bind`] can apply its validated swap lowering. The enclosing instruction is restored afterward,
    /// because a nested region runs within the step of the instruction that attaches it.
    fn replay_region(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: Vec<ArrayIrValue<Array>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError>
    where
        Self: Context<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
    {
        let enclosing = self.instruction.get();
        let verified = std::ptr::eq(region.arena(), self.arena);
        let mut interpreter = RegionInterpreter::new(self.clone(), region, inputs)?;
        for index in 0..region.instructions().len() {
            self.instruction.set(verified.then(|| InstructionId::new(region.id(), index)));
            interpreter = interpreter.step()?;
        }
        self.instruction.set(enclosing);
        interpreter.finish()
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
        // Take the active body instruction unconditionally so that nested bindings issued by any operation rule never
        // inherit the enclosing body instruction identity.
        let instruction = self.instruction.take();
        let store = operation.swap_output_index().is_some()
            && instruction.and_then(|instruction| self.references.swap_lowering(instruction))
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
            let (Some(descriptor), Some(ArrayIrValue::Reference(reference))) = (descriptor, inputs.get(input_index))
            else {
                continue;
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
        if let Some(trace) = &self.trace {
            let mut trace = trace.borrow_mut();
            if trace.coordinate_filter.as_deref().is_none_or(|filter| filter == self.coordinate.as_slice()) {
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
                for token in self.pending_copies.borrow().keys() {
                    let next = trace.roots.len();
                    pending_copies.push(*trace.roots.entry(*token).or_insert(next));
                }
                pending_copies.sort_unstable();
                trace.entries.push(KernelTraceEntry {
                    coordinate: self.coordinate.clone(),
                    operation: operation.name(),
                    provenance: self.provenance.current(),
                    accesses,
                    pending_copies,
                });
            }
        }
        self.validate_step(operation.name())?;
        selection?;
        self.validate_numerical(operation.name(), "input", inputs, None)?;
        let execute = |operation: &KernelOperation<Extension>, inputs: &[ArrayIrValue<Array>]| {
            operation.validate_region_interfaces(&regions.region_interfaces())?;
            if let KernelOperation::Scratch(scratch) = operation {
                scratch.infer_output_types(
                    &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                    &[],
                )?;
                let storage = Array::uninitialized(scratch.referent().clone())?;
                return Ok(vec![ArrayIrValue::Reference(ArrayReference::new(storage))]);
            }
            if let KernelOperation::WindowMask(window_mask) = operation {
                // The mask is the recorded validity of the tile that the reference views, restricted to that view,
                // and every element of a reference without recorded validity is valid. No storage is accessed.
                let output_types = window_mask.infer_output_types(
                    &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                    &[],
                )?;
                let (ArrayIrValue::Reference(reference), [ArrayIrType::Array(output_type)]) =
                    (&inputs[0], output_types.as_slice())
                else {
                    unreachable!("`{WINDOW_MASK_OPERATION_NAME}` type inference admits only array references");
                };
                let reference = reference.with_transforms(window_mask.transforms(), &inputs[1..])?;
                let mask = match self.window_validity(&reference)? {
                    Some(validity) => Array::from_logical_bytes(output_type.clone(), &validity.logical_bytes())?,
                    None => {
                        let count = ArrayAddressing::new(output_type.clone())?.element_count();
                        Array::from_elements(output_type.clone(), &vec![true; count])?
                    }
                };
                return Ok(vec![ArrayIrValue::Array(mask)]);
            }
            let mask_index = match operation {
                KernelOperation::MaskedLoad(_) => Some(1),
                KernelOperation::MaskedStore(_)
                | KernelOperation::MaskedSwap(_)
                | KernelOperation::MaskedAtomicAddUpdate(_) => Some(2),
                _ => None,
            };
            if let Some(mask_index) = mask_index {
                operation.infer_output_types(
                    &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                    &regions.region_interfaces(),
                )?;
                let reference = selected_references.get(&0).unwrap();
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
                self.validate_reservations(operation, &selected_references, None, Some(&effective_mask))?;
                let outputs = operation.interpret(
                    &self.eager,
                    &QualifiedKernelDriver { context: self, regions: &regions, operation: operation.name() },
                    adjusted_inputs.as_deref().unwrap_or(inputs),
                )?;
                if matches!(operation, KernelOperation::MaskedAtomicAddUpdate(_))
                    && (self.nan_checks || self.inf_checks)
                    && effective_mask.iter().any(|&active| active)
                {
                    let updated = reference.read()?;
                    self.validate_numerical(
                        operation.name(),
                        "output",
                        &[ArrayIrValue::Array(updated)],
                        Some(&effective_mask),
                    )?;
                }
                return Ok(outputs);
            }
            // Writes may fill private padding because only valid coordinates are published. An unmasked read or
            // read-modify-write must never expose physical padding as initialized full array data.
            for (input_index, mode) in operation.effects().reference_accesses() {
                if mode != ReferenceAccessMode::Write
                    && let Some(reference) = selected_references.get(&input_index)
                    && let Some(validity) = self.window_validity(reference)?
                    && validity.elements::<bool>()?.iter().any(|valid| !valid)
                {
                    return Err(ProgramError::custom(KernelMemoryError::UnmaskedWindowAccess {
                        operation: operation.name(),
                    }));
                }
            }
            match operation {
                KernelOperation::AsyncCopy(_) => {
                    operation.infer_output_types(
                        &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                        &[],
                    )?;
                    self.validate_reservations(operation, &selected_references, None, None)?;
                    let source = selected_references.get(&0).unwrap();
                    let destination = selected_references.get(&1).unwrap();
                    let reservations = vec![
                        (source.id(), source.root_slice_axes().unwrap(), ReferenceAccessMode::Read),
                        (destination.id(), destination.root_slice_axes().unwrap(), ReferenceAccessMode::Write),
                    ];
                    validate_disjoint_reservations(operation.name(), &reservations)?;
                    let source = source.read()?;
                    let token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                    self.pending_copies.borrow_mut().insert(
                        token.id(),
                        PendingCopy {
                            protocol: None,
                            committed: false,
                            reservations,
                            copy: Some((source, destination.clone())),
                        },
                    );
                    Ok(vec![ArrayIrValue::Reference(token)])
                }
                KernelOperation::Wait(_) => {
                    operation.infer_output_types(
                        &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                        &[],
                    )?;
                    self.validate_reservations(operation, &selected_references, Some(0), None)?;
                    let ArrayIrValue::Reference(token) = &inputs[0] else { unreachable!() };
                    let Some(PendingCopy { copy: Some((source, destination)), .. }) =
                        self.complete(operation.name(), token, None, false)?
                    else {
                        unreachable!("a portable wait completes only a portable copy");
                    };
                    let value =
                        Array::from_logical_bytes(destination.r#type().referent().clone(), &source.logical_bytes())?;
                    destination.write(value)?;
                    token.freeze()?;
                    Ok(vec![])
                }
                KernelOperation::Extension(extension) => {
                    let driver =
                        QualifiedKernelDriver { context: self, regions: &regions, operation: operation.name() };
                    let completion = |input_index: usize| match inputs.get(input_index) {
                        Some(ArrayIrValue::Reference(token)) => Ok(token),
                        _ => Err(ProgramError::MalformedProgram(format!(
                            "`{}` has no completion reference input {input_index}",
                            operation.name(),
                        ))),
                    };
                    match extension.memory_semantics()? {
                        KernelExtensionMemory::Asynchronous { completion_output_index } => {
                            operation.infer_output_types(
                                &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                                &regions.region_interfaces(),
                            )?;
                            self.validate_reservations(operation, &selected_references, None, None)?;
                            let reservations = operation
                                .effects()
                                .reference_accesses()
                                .map(|(input_index, mode)| {
                                    let reference = selected_references.get(&input_index).unwrap();
                                    (reference.id(), reference.root_slice_axes().unwrap(), mode)
                                })
                                .collect::<Vec<_>>();
                            validate_disjoint_reservations(operation.name(), &reservations)?;
                            let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                            let Some(ArrayIrValue::Reference(token)) = outputs.get(completion_output_index) else {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "`{}` has no completion reference output {completion_output_index}",
                                    operation.name(),
                                )));
                            };
                            if !token.is_storage_root()
                                || token.r#type().referent() != &ArrayType::scalar(DataType::Token)
                            {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "`{}` completion output {completion_output_index} must be a storage root scalar \
                                     token reference",
                                    operation.name(),
                                )));
                            }
                            if self.pending_copies.borrow().contains_key(&token.id())
                                || inputs.iter().any(|input| {
                                    matches!(input, ArrayIrValue::Reference(existing) if existing.id() == token.id())
                                })
                            {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "`{}` completion output {completion_output_index} must be a fresh token reference",
                                    operation.name(),
                                )));
                            }
                            self.pending_copies.borrow_mut().insert(
                                token.id(),
                                PendingCopy {
                                    protocol: Some(extension.completion_protocol()),
                                    committed: false,
                                    reservations,
                                    copy: None,
                                },
                            );
                            Ok(outputs)
                        }
                        semantics @ (KernelExtensionMemory::Commit { completion_input_index }
                        | KernelExtensionMemory::Wait { completion_input_index }) => {
                            let commit = matches!(semantics, KernelExtensionMemory::Commit { .. });
                            operation.infer_output_types(
                                &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                                &regions.region_interfaces(),
                            )?;
                            let token = completion(completion_input_index)?;
                            self.validate_reservations(
                                operation,
                                &selected_references,
                                Some(completion_input_index),
                                None,
                            )?;
                            self.validate_completion(
                                operation.name(),
                                token,
                                Some(extension.completion_protocol()),
                                commit,
                            )?;
                            let outputs = operation.interpret(&self.eager, &driver, inputs)?;
                            self.complete(operation.name(), token, Some(extension.completion_protocol()), commit)?;
                            Ok(outputs)
                        }
                        _ => {
                            self.validate_reservations(operation, &selected_references, None, None)?;
                            operation.interpret(&self.eager, &driver, inputs)
                        }
                    }
                }
                _ => {
                    self.validate_reservations(operation, &selected_references, None, None)?;
                    let outputs = operation.interpret(
                        &self.eager,
                        &QualifiedKernelDriver { context: self, regions: &regions, operation: operation.name() },
                        inputs,
                    )?;
                    if (self.nan_checks || self.inf_checks)
                        && matches!(
                            operation,
                            KernelOperation::Portable(
                                ArrayIrOperation::ReferenceAddUpdate(_) | ArrayIrOperation::ReferenceAtomicAddUpdate(_),
                            ),
                        )
                    {
                        let updated = selected_references.get(&0).unwrap().read()?;
                        self.validate_numerical(operation.name(), "output", &[ArrayIrValue::Array(updated)], None)?;
                    }
                    Ok(outputs)
                }
            }
        };
        if !store {
            let outputs = execute(&operation, inputs)?;
            self.validate_numerical(operation.name(), "output", &outputs, None)?;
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
                execute(&write.into(), inputs)?;
            }
            KernelOperation::MaskedSwap(swap) => {
                // The store takes the inputs of the swap without its `other` input.
                let store = MaskedStoreOperation::new().with_transforms(swap.transforms().to_vec());
                let inputs = inputs[..3].iter().chain(&inputs[4..]).cloned().collect::<Vec<_>>();
                execute(&store.into(), &inputs)?;
            }
            _ => unreachable!("only swaps have a validated store lowering"),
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
        self.provenance.current()
    }

    fn resolve(&self, value: &Self::Value) -> ValueResolution<Self::Constant> {
        ValueResolution::Constant(value.clone())
    }

    fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, origin: Provenance, function: F) -> R {
        self.provenance.invoke_with_origin(origin, function)
    }

    fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, scope: ProvenanceScope, function: F) -> R {
        self.provenance.invoke_with_scope(scope, function)
    }
}

/// One pending completion token, whose portable copy leaves its destination unchanged until the matching wait succeeds.
struct PendingCopy {
    /// Completion protocol of the producer, which is [`None`] for a portable async copy.
    protocol: Option<KernelCompletionProtocol>,

    /// Whether a commit has observed the token.
    committed: bool,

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
        self.context.replay_region(self.region(index)?, inputs)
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
pub(super) fn with_sharding_of(array: Array, r#type: &ArrayType) -> Result<Array, ProgramError> {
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

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, ArrayOperation, ArrayReferenceTransformIndex, CONDITION_OPERATION_NAME,
        CompareOperation, ComparisonDirection, ConditionOperation, DIMENSION_FROM_SCALAR_OPERATION_NAME, Dimension,
        DimensionAddOperation, DimensionBounds, DimensionError, DimensionMulOperation, DimensionToScalarOperation,
        DimensionType, DotOperation, EffectClass, EffectClasses, Effects, Layout, LogicalMesh, MAX_DIMENSION_EXTENT,
        Memory, MeshAxis, MeshAxisType, NotOperation, Placeholder, ProgramBuilder, REFERENCE_ADD_UPDATE_OPERATION_NAME,
        REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME, REFERENCE_FREEZE_OPERATION_NAME, REFERENCE_READ_OPERATION_NAME,
        REFERENCE_SWAP_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, ReduceOperation, ReductionKind,
        ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceAddUpdateOperation,
        ReferenceAtomicAddUpdateOperation, ReferenceEffect, ReferenceFreezeOperation, ReferenceRead,
        ReferenceReadOperation, ReferenceRoot, ReferenceSwapOperation, ReferenceType, ReferenceWrite, RegionInterface,
        SUB_OPERATION_NAME, ScaledDotOperation, Sharding, StridedLayout, TracingContext, WHILE_OPERATION_NAME,
        WhileOperation,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter, zeros};
    use crate::calls::{KernelError, KernelParameter};
    use crate::grids::{Grid, GridAxis, GridExecution};
    use crate::mappings::BlockMapping;
    use crate::memory::{
        ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
        MASKED_SWAP_OPERATION_NAME, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedSwapOperation,
        ScratchOperation, WAIT_OPERATION_NAME, WaitOperation, WindowMaskOperation,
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

    /// Wraps canonical value operations with qualified kernel input/output references for conformance tests.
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
            KernelInterpretationError::Inf {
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
    fn test_kernel_debug_options_new() {
        let options = KernelDebugOptions::new();
        assert_eq!(
            options,
            KernelDebugOptions {
                maximum_programs: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
                maximum_steps: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS,
                nan_checks: false,
                inf_checks: false,
                coordinate_filter: None,
            },
        );
        assert_eq!(KernelDebugOptions::default(), options);
    }

    #[test]
    fn test_kernel_debug_options_with_maximum_programs() {
        let options = KernelDebugOptions::new().with_maximum_programs(3);
        assert_eq!(options.maximum_programs(), 3);
        assert_eq!(options.maximum_steps(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS);
        assert!(!options.nan_checks());
        assert!(!options.inf_checks());
        assert_eq!(options.coordinate_filter(), None);

        // A grid with more points than the limit fails before qualification.
        let definition = definition(true, false);
        let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let mut trace = Vec::new();
        let error = definition.interpret_with_trace(vec![input.clone()], &options, &mut trace).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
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
        assert_eq!(options.maximum_steps(), 2);
        assert!(!options.nan_checks());
        assert!(!options.inf_checks());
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
            Ok(vec![input]),
        );
    }

    #[test]
    fn test_kernel_debug_options_with_nan_checks() {
        let options = KernelDebugOptions::new().with_nan_checks(true);
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS);
        assert!(options.nan_checks());
        assert!(!options.inf_checks());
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
        let output = definition.interpret_with_trace(inputs, &options.with_nan_checks(false), &mut trace).unwrap();
        assert!(output[0].elements::<f32>().unwrap()[0].is_nan());
    }

    #[test]
    fn test_kernel_debug_options_with_inf_checks() {
        let options = KernelDebugOptions::new().with_inf_checks(true);
        assert_eq!(options.maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(options.maximum_steps(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS);
        assert!(!options.nan_checks());
        assert!(options.inf_checks());
        assert_eq!(options.coordinate_filter(), None);
        assert_eq!(options.clone().with_inf_checks(false), KernelDebugOptions::new());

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
            Some(&KernelInterpretationError::Inf {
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
            definition.interpret_with_trace(inputs, &options.clone().with_inf_checks(false), &mut trace),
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
            Some(&KernelInterpretationError::Inf {
                operation: REFERENCE_READ_OPERATION_NAME,
                position: "output",
                value: 0,
                element: 0,
                data_type: DataType::C128,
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

        // Step limits still count non-filtered grid points.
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

        // Numerical checks still inspect non-filtered grid points.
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
    fn test_kernel_debug_options_maximum_programs() {
        assert_eq!(KernelDebugOptions::new().maximum_programs(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(KernelDebugOptions::new().with_maximum_programs(0).maximum_programs(), 0);
    }

    #[test]
    fn test_kernel_debug_options_maximum_steps() {
        assert_eq!(KernelDebugOptions::new().maximum_steps(), DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS);
        assert_eq!(KernelDebugOptions::new().with_maximum_steps(0).maximum_steps(), 0);
    }

    #[test]
    fn test_kernel_debug_options_nan_checks() {
        assert!(!KernelDebugOptions::new().nan_checks());
        assert!(KernelDebugOptions::new().with_nan_checks(true).nan_checks());
    }

    #[test]
    fn test_kernel_debug_options_inf_checks() {
        assert!(!KernelDebugOptions::new().inf_checks());
        assert!(KernelDebugOptions::new().with_inf_checks(true).inf_checks());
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
                "[2, 3] {REFERENCE_READ_OPERATION_NAME} input[0]=read(root[1]/slice(axes=[0:2])) pending=[4] at layer"
            ),
        );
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
            Array::matrix(1, 4, vec![1f32, 2., 3., 4.]).unwrap(),
            Array::matrix(4, 1, vec![1f32, 1., 1., 1.]).unwrap(),
            Array::matrix(1, 2, vec![2f32, 4.]).unwrap(),
            Array::matrix(2, 1, vec![1f32, 2.]).unwrap(),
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
        let expected = vec![Array::matrix(1, 1, vec![62f32]).unwrap()];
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
            vec![80f32, 70., 60., 50., 240., 214., 188., 162., 400., 358., 316., 274., 560., 502., 444., 386.],
        )
        .unwrap();
        assert_eq!(definition.interpret(vec![left, right], 8), Ok(vec![expected]));

        // With a single step along `k`, its coordinate is always zero.
        let definition = carried_matmul_definition([2, 2, 2], 2, BoundaryPolicy::InBounds);
        let left = Array::matrix(2, 2, vec![1f32, 2., 3., 4.]).unwrap();
        let right = Array::matrix(2, 2, vec![5f32, 6., 7., 8.]).unwrap();
        let expected = Array::matrix(2, 2, vec![19f32, 22., 43., 50.]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_interpret_first_step_initialization_masked_edges() {
        // Every step after the first loads the valid elements that the previous step published into its fresh tile.
        let definition = carried_matmul_definition([3, 4, 3], 2, BoundaryPolicy::Masked);
        let left = Array::matrix(3, 4, (1..=12).map(|value| value as f32).collect()).unwrap();
        let right = Array::matrix(4, 3, (1..=12).map(|value| value as f32).collect()).unwrap();
        let expected = Array::matrix(3, 3, vec![70f32, 80., 90., 158., 184., 210., 246., 288., 330.]).unwrap();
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
        // Copies the diagonal of a 3 by 3 matrix into a 3 by 1 matrix. The read-only source qualifies via single-input
        // affine starts even when `maximum_programs` is zero.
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
        assert_eq!(
            definition.interpret(vec![input.clone()], 0),
            Ok(vec![Array::matrix(3, 1, vec![1i32, 5, 9]).unwrap()]),
        );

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
        let error = definition.interpret_with_limits(vec![input.clone()], 1, 2).unwrap_err();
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
            /// Generates a fixed bounded enumeration including empty arrays, partial tiles, and inactive masks.
            fn generate() -> Vec<Self> {
                let mut cases = Vec::new();
                for extent in 0..=5 {
                    for block in 1..=3 {
                        for bits in 0..(1usize << block) {
                            for pattern in 0..2 {
                                cases.push(Self {
                                    input: (0..extent).map(|index| (index - 2) * (pattern + 1)).collect(),
                                    initial: (0..extent).map(|index| 7 - index * (pattern + 1)).collect(),
                                    mask: (0..block).map(|element| bits & (1 << element) != 0).collect(),
                                });
                            }
                        }
                    }
                }
                cases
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

            /// Constructs the same canonical typed kernel shape for each generated case.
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
    fn test_kernel_definition_interpret_with_limits() {
        let definition = definition(false, false);
        let input = Array::scalar(17i32).unwrap();
        assert_eq!(definition.interpret_with_limits(vec![input.clone()], 1, 3), Ok(vec![input.clone()]));
        let error = definition.interpret_with_limits(vec![input.clone()], 1, 2).unwrap_err();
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
        let error = definition.interpret_with_limits(vec![input.clone()], 0, 3).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 1, maximum: 0 }),
        );
        assert_eq!(input, Array::scalar(17i32).unwrap());
    }

    #[test]
    fn test_kernel_definition_interpret_with_limits_caps_tiled_grids() {
        let error = definition(true, false)
            .interpret_with_limits(
                vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()],
                3,
                DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS,
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
        );
    }

    #[test]
    fn test_kernel_definition_interpret_with_limits_shares_grid_budget() {
        let error = definition(true, false)
            .interpret_with_limits(vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()], 4, 5)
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
    fn test_kernel_definition_interpret_with_limits_preserves_provenance() {
        let operation = definition(false, false).operation().clone();
        let scope = ProvenanceScope::new("copy output");
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _coordinates)| {
            let value = references[0].read()?;
            references[1].context().invoke_with_provenance_scope(scope.clone(), || references[1].write(&value))
        })
        .unwrap();
        let error = definition.interpret_with_limits(vec![Array::scalar(3i32).unwrap()], 1, 2).unwrap_err();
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
    fn test_kernel_definition_interpret_with_limits_counts_empty_loop_regions() {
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
        let error = definition.interpret_with_limits(vec![], 1, 4).unwrap_err();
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
            .with_inf_checks(true)
            .with_coordinate_filter(vec![99]);
        assert_eq!(
            definition.interpret_with_options(finite_inputs.clone(), &strict),
            Ok(vec![Array::scalar(4f32).unwrap()]),
        );

        // Program and step caps apply without trace collection.
        let program_error = definition
            .interpret_with_options(finite_inputs.clone(), &strict.clone().with_maximum_programs(0))
            .unwrap_err();
        assert_eq!(
            program_error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 1, maximum: 0 }),
        );
        let step_error =
            definition.interpret_with_options(finite_inputs, &strict.clone().with_maximum_steps(3)).unwrap_err();
        assert_eq!(
            step_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::StepLimit {
                maximum_steps: 3,
                coordinate: vec![],
                operation: ADD_OPERATION_NAME,
                provenance: Provenance::unknown(),
            }),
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
        let inf_inputs = vec![Array::scalar(f32::MAX).unwrap(), Array::scalar(f32::MAX).unwrap()];
        let inf_error = definition
            .interpret_with_options(inf_inputs, &KernelDebugOptions::new().with_inf_checks(true))
            .unwrap_err();
        assert_eq!(
            inf_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Inf {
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
        let inf_options = KernelDebugOptions::new().with_inf_checks(true);
        for (definition, operation) in [
            (&add_update, REFERENCE_ADD_UPDATE_OPERATION_NAME),
            (&atomic_add_update, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME),
        ] {
            let nan_error = definition
                .interpret_with_options(
                    vec![
                        Array::vector(vec![1f32, f32::INFINITY]).unwrap(),
                        Array::vector(vec![2f32, f32::NEG_INFINITY]).unwrap(),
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

            let inf_error = definition
                .interpret_with_options(
                    vec![Array::vector(vec![1f32, f32::MAX]).unwrap(), Array::vector(vec![2f32, f32::MAX]).unwrap()],
                    &inf_options,
                )
                .unwrap_err();
            assert_eq!(
                inf_error.downcast_custom::<KernelInterpretationError>(),
                Some(&KernelInterpretationError::Inf {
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
                vec![Array::vector(vec![f32::NAN, 1f32]).unwrap(), Array::vector(vec![0f32, 2f32]).unwrap()],
                &KernelDebugOptions::new().with_nan_checks(true).with_inf_checks(true),
            )
            .unwrap();
        assert!(preserved[0].elements::<f32>().unwrap()[0].is_nan());
        assert_eq!(preserved[0].elements::<f32>().unwrap()[1], 3f32);

        let masked_nan_error = masked_atomic
            .interpret_with_options(
                vec![
                    Array::vector(vec![f32::NAN, f32::INFINITY]).unwrap(),
                    Array::vector(vec![0f32, f32::NEG_INFINITY]).unwrap(),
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

        let masked_inf_error = masked_atomic
            .interpret_with_options(
                vec![Array::vector(vec![f32::NAN, f32::MAX]).unwrap(), Array::vector(vec![0f32, f32::MAX]).unwrap()],
                &inf_options,
            )
            .unwrap_err();
        assert_eq!(
            masked_inf_error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Inf {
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
            Array::scalar(Complex::new(0f64, f64::NAN)).unwrap(),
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
                let value = context.lift(ArrayIrValue::Array(Array::vector(vec![3f32])?))?;
                let old = if masked {
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true])?))?;
                    let other = context.lift(ArrayIrValue::Array(Array::vector(vec![0f32])?))?;
                    let inputs = [references[0].clone(), value, mask, other];
                    context.bind(MaskedSwapOperation::new(), vec![], &inputs)?.remove(0)
                } else {
                    context.bind(ReferenceSwapOperation::new(), vec![], &[references[0].clone(), value])?.remove(0)
                };
                if live { references[1].write(&old) } else { Ok(()) }
            })
            .unwrap()
        };
        let input = Array::vector(vec![f32::NAN, 1f32]).unwrap();
        let updated = Array::vector(vec![3f32, 3f32]).unwrap();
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
                vec![f32::NAN.to_bits(), 1f32.to_bits()],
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
            error.downcast_custom::<KernelInitializationError>(),
            Some(&KernelInitializationError::QualificationLimit { programs: 1, maximum: 0 }),
        );
        assert_eq!(error.to_string(), "kernel qualification requires 1 programs, exceeding the limit 0");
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
        let error = definition.interpret_with_limits(inputs, 1, 2).unwrap_err();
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
        let error = definition.interpret_with_limits(vec![Array::scalar(3.0f32).unwrap()], 1, 3).unwrap_err();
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
            fn memory_semantics(&self) -> Result<KernelExtensionMemory, TypeError> {
                Ok(KernelExtensionMemory::Synchronous)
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
                "operation `{REFERENCE_READ_OPERATION_NAME}` declares reference access at input 0 but has only 0 inputs"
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
            fn memory_semantics(&self) -> Result<KernelExtensionMemory, TypeError> {
                Ok(KernelExtensionMemory::Synchronous)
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
            fn memory_semantics(&self) -> Result<KernelExtensionMemory, TypeError> {
                Ok(KernelExtensionMemory::Synchronous)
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
        assert!(output_type.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains("x")));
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

        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(dead_swap_definition.references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(Some(instruction))),
            coordinate: vec![],
            maximum_steps: 10,
            remaining_steps: Rc::new(Cell::new(10)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };
        let target = ArrayReference::new(Array::scalar(99i32).unwrap());
        assert_eq!(
            context.bind(ReferenceReadOperation::new(), vec![], &[ArrayIrValue::Reference(target.clone())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(99i32).unwrap())]),
        );
        assert_eq!(context.instruction.get(), None);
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
    fn test_qualified_kernel_context_bind_async_completion() {
        // Construct the private context directly to verify the runtime defense independently of static rejection.
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 10,
            remaining_steps: Rc::new(Cell::new(10)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };
        let source = ArrayReference::new(Array::vector(vec![11i32, 13]).unwrap());
        let destination = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        let token = context
            .bind(
                AsyncCopyOperation::new(),
                vec![],
                &[ArrayIrValue::Reference(source), ArrayIrValue::Reference(destination.clone())],
            )
            .unwrap()
            .remove(0);
        assert_eq!(destination.read(), Ok(Array::vector(vec![0i32, 0]).unwrap()));
        assert_eq!(context.bind(WaitOperation, vec![], std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::vector(vec![11i32, 13]).unwrap()));
        let ArrayIrValue::Reference(reference) = &token else { unreachable!() };
        let error = context.bind(WaitOperation, vec![], std::slice::from_ref(&token)).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::UnknownCopyToken { token: reference.id() }),
        );
        assert_eq!(error.to_string(), "async copy completion token is unknown or already consumed");
    }

    #[test]
    fn test_qualified_kernel_context_bind_async_completion_transforms() {
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 10,
            remaining_steps: Rc::new(Cell::new(10)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };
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
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 100,
            remaining_steps: Rc::new(Cell::new(100)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };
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
        assert!(context.pending_copies.borrow().is_empty());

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

        // Masked writes whose active bits avoid `[0:4]` are also permitted.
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

        // Completing the copy retires its reservations and publishes the captured source elements.
        assert_eq!(context.bind(WaitOperation, vec![], &[token]), Ok(vec![]));
        assert_eq!(root.read(), Ok(Array::vector(vec![10i32, 20, 10, 20, 90, 100]).unwrap()));
    }

    #[test]
    fn test_qualified_kernel_context_bind_completion_protocols() {
        // Construct the private context directly to verify the runtime defense independently of qualification, which
        // rejects the same pairings before replay. A commit or wait of another protocol leaves its token pending.
        let context = QualifiedKernelContext::<TestExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 100,
            remaining_steps: Rc::new(Cell::new(100)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };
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
        assert_eq!(context.pending_copies.borrow().len(), 1);
        assert_eq!(bind(extension_wait(true), std::slice::from_ref(&token)), Ok(vec![]));
        assert_eq!(context.pending_copies.borrow().len(), 0);
    }

    #[test]
    fn test_qualified_kernel_context_bind_extension_completion_invariants() {
        /// Test extension exercising fresh root token checks and failure-atomic commit and wait transitions.
        #[derive(Clone, Debug)]
        enum InvariantExtension {
            /// Asynchronous producer returning either a fresh token, a viewed token, or its input token.
            Async { viewed: bool, reuse_input: bool },

            /// Strict commit that optionally fails during `interpret`.
            Commit { fail: bool },

            /// Strict wait that optionally fails during `interpret`.
            Wait { fail: bool },
        }

        impl Operation for InvariantExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Async { .. } => "test_invariant_async",
                    Self::Commit { .. } => "test_invariant_commit",
                    Self::Wait { .. } => "test_invariant_wait",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = region_interfaces;
                match self {
                    Self::Async { reuse_input, .. } => {
                        let expected = usize::from(*reuse_input);
                        if input_types.len() != expected {
                            return Err(TypeError::invalid("unexpected async input count"));
                        }
                        Ok(vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))])
                    }
                    Self::Commit { .. } | Self::Wait { .. } => {
                        if input_types.len() != 1 {
                            return Err(TypeError::invalid("completion expects exactly one input"));
                        }
                        Ok(vec![])
                    }
                }
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let effects = match self {
                    Self::Async { .. } => vec![ReferenceEffect::Allocate { output_index: 0 }],
                    Self::Commit { .. } => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                    }
                    Self::Wait { .. } => {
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
                    Self::Async { reuse_input, .. } => usize::from(*reuse_input),
                    Self::Commit { .. } | Self::Wait { .. } => 1,
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                match self {
                    Self::Async { .. } => None,
                    Self::Commit { .. } | Self::Wait { .. } => {
                        (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1))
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
            fn memory_semantics(&self) -> Result<KernelExtensionMemory, TypeError> {
                Ok(match self {
                    Self::Async { .. } => KernelExtensionMemory::Asynchronous { completion_output_index: 0 },
                    Self::Commit { .. } => KernelExtensionMemory::Commit { completion_input_index: 0 },
                    Self::Wait { .. } => KernelExtensionMemory::Wait { completion_input_index: 0 },
                })
            }

            fn completion_protocol(&self) -> KernelCompletionProtocol {
                KernelCompletionProtocol::new("test.invariants").with_required_commit()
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
                let _ = (context, driver);
                match self {
                    Self::Async { viewed, reuse_input } => {
                        if *reuse_input {
                            return Ok(vec![inputs[0].clone()]);
                        }
                        let mut token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                        if *viewed {
                            token = token.with_transform(ArrayReferenceTransform::Slice { axes: vec![] })?;
                        }
                        Ok(vec![ArrayIrValue::Reference(token)])
                    }
                    Self::Commit { fail: true } | Self::Wait { fail: true } => {
                        Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() })
                    }
                    Self::Commit { fail: false } => Ok(vec![]),
                    Self::Wait { fail: false } => {
                        let [ArrayIrValue::Reference(token)] = inputs else { unreachable!() };
                        token.freeze()?;
                        Ok(vec![])
                    }
                }
            }
        }

        let context = QualifiedKernelContext::<InvariantExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::new(),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 100,
            remaining_steps: Rc::new(Cell::new(100)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
        };

        // Returning a reference view instead of a storage root fails without registering a pending token.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Async { viewed: true, reuse_input: false }),
                vec![],
                &[],
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_async` completion output 0 must be a storage root scalar token reference".to_owned(),
            )),
        );
        assert!(context.pending_copies.borrow().is_empty());

        // Allocate a valid pending token and verify reusing an input reference fails with `MalformedProgram`.
        let token = context
            .bind(
                KernelOperation::Extension(InvariantExtension::Async { viewed: false, reuse_input: false }),
                vec![],
                &[],
            )
            .unwrap()
            .remove(0);
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Async { viewed: false, reuse_input: true }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::MalformedProgram(
                "`test_invariant_async` completion output 0 must be a fresh token reference".to_owned(),
            )),
        );
        assert_eq!(context.pending_copies.borrow().len(), 1);

        // Failing `infer_output_types` or `interpret` on `Commit` leaves `committed == false`, so a subsequent valid
        // `Commit` still succeeds under the single-commit protocol.
        let extra = ArrayIrValue::Array(Array::scalar(0i32).unwrap());
        assert!(
            context
                .bind(
                    KernelOperation::Extension(InvariantExtension::Commit { fail: false }),
                    vec![],
                    &[token.clone(), extra],
                )
                .is_err()
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit { fail: true }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Commit { fail: false }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Ok(vec![]),
        );

        // Failing `interpret` on `Wait` leaves the committed token pending in `pending_copies` until a valid `Wait`
        // consumes it.
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait { fail: true }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Err(ProgramError::UnsupportedOperation { message: "injected extension failure".to_owned() }),
        );
        assert_eq!(context.pending_copies.borrow().len(), 1);
        assert_eq!(
            context.bind(
                KernelOperation::Extension(InvariantExtension::Wait { fail: false }),
                vec![],
                std::slice::from_ref(&token),
            ),
            Ok(vec![]),
        );
        assert!(context.pending_copies.borrow().is_empty());
    }

    #[test]
    fn test_qualified_kernel_context_bind_masked_views_project_validity() {
        let reference = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap());
        let validity = ArrayReference::new(Array::matrix(2, 2, vec![false, false, true, false]).unwrap());
        let context = QualifiedKernelContext::<NoKernelExtension> {
            eager: EagerContext::new(),
            validity: BTreeMap::from([(reference.id(), validity)]),
            references: Rc::new(definition(false, false).references().clone()),
            arena: std::ptr::null(),
            instruction: Rc::new(Cell::new(None)),
            coordinate: vec![],
            maximum_steps: 10,
            remaining_steps: Rc::new(Cell::new(10)),
            nan_checks: false,
            inf_checks: false,
            provenance: Rc::new(ProvenanceState::new()),
            pending_copies: Rc::new(RefCell::new(BTreeMap::new())),
            trace: None,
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
}
