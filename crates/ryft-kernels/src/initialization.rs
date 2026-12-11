//! Contains the definite initialization analysis and the static launch qualification of portable kernel bodies.
//!
//! A kernel body may read only elements that are definitely initialized on every path that reaches the read, and it
//! must definitely initialize the window of every write-only parameter. Its launch must give every write-only output
//! windows that cover the full array and give every mutable parameter windows that are disjoint, ordered by the grid,
//! or only accumulated atomically. This module proves these properties statically, before any memory is allocated or
//! any grid point executes, and reports a body or launch that it cannot prove with a [`KernelInitializationError`].
//!
//! # Entry Points
//!
//! [`validate_kernel_initialization`] qualifies an attached body against the exact [`KernelCallOperation`] that
//! launches it. [`VerifiedKernel::new`](crate::compilation::VerifiedKernel::new) calls it before compiler admission,
//! and [`KernelDefinition::interpret_interleavings`](crate::calls::KernelDefinition::interpret_interleavings) calls it
//! before exploring schedules. The host interpreter behind
//! [`KernelDefinition::interpret`](crate::calls::KernelDefinition::interpret) runs the same validation through the
//! `validated_kernel_references` function of this crate, which also returns the [`KernelReferenceSummary`] of the
//! validated body, so that the interpreter replays the body without validating it a second time.
//!
//! # Coverage State
//!
//! The analysis keeps, for every canonical [`ReferenceRoot`] that it has encountered (i.e., a body parameter or an
//! allocation), the [`ArrayAddressing`] of that root and a sorted list of the disjoint ranges of its row-major element
//! offsets that are definitely initialized. Reference inputs of an attached region resolve to the canonical roots of
//! the attaching region through the bindings of that particular attachment, so a region that is attached in several
//! places is analyzed separately for each attachment. Read-only and read-write parameters start complete and
//! write-only parameters start empty, except at the later steps of a carry axis described below. Every access relates
//! to its root through the root slice axes of its canonical transform path, which form its static selection.
//!
//! # Transfer Rules
//!
//! The analysis visits the instructions of a region in execution order and applies one rule to each kind of
//! operation. Kernel operations without a rule fail with [`KernelInitializationError::UnsupportedOperation`].
//!
//!   - **Reads and writes.** A pure write (i.e., a write or a swap whose old value is unused, which lowers to a store)
//!     adds the elements that it selects to the coverage of its root. Every other access reads its selection, so each
//!     element that it selects must be initialized, and otherwise it fails with
//!     [`KernelInitializationError::UninitializedRead`]. Every read of an instruction is checked against the coverage
//!     that enters that instruction, and its writes are added only once all of its accesses are checked, so an
//!     instruction never reads an element that only it writes, whatever the order of its accesses. A
//!     [`ReferenceNewOperation`](ryft_core::ReferenceNewOperation) allocation starts complete, because it is created
//!     from a value. A [`TileLoadOperation`](crate::indexing::TileLoadOperation) reads its whole source view and checks
//!     unmasked window validity across it, whereas a [`TileStoreOperation`](crate::indexing::TileStoreOperation) checks
//!     liveness and pending copy reservations across its destination view without establishing coverage because its
//!     tile position is dynamic.
//!   - **Masked accesses.** A [`MaskedLoadOperation`](crate::memory::MaskedLoadOperation),
//!     [`MaskedStoreOperation`](crate::memory::MaskedStoreOperation),
//!     [`MaskedSwapOperation`](crate::memory::MaskedSwapOperation), or
//!     [`MaskedAtomicAddUpdateOperation`](crate::memory::MaskedAtomicAddUpdateOperation) whose mask is statically known
//!     from boolean constants, [`ZeroOperation`](ryft_core::ZeroOperation),
//!     [`OneOperation`](ryft_core::OneOperation), scalar [`BroadcastOperation`](ryft_core::BroadcastOperation), or
//!     [`NotOperation`](ryft_core::NotOperation), including across forwarded control flow inputs, reads and writes
//!     only the elements that its mask selects. An unknown runtime mask may select any element, so a masked read
//!     requires its whole selection to be initialized and a masked write establishes no coverage. The only exceptions
//!     are two forms of masked pure write (i.e., a [`MaskedStoreOperation`](crate::memory::MaskedStoreOperation) or a
//!     [`MaskedSwapOperation`](crate::memory::MaskedSwapOperation) whose old value is dead) that provably write every
//!     element of their selection, namely a write under the
//!     [`WindowMaskOperation`](crate::memory::WindowMaskOperation) validity mask of the same reference and transforms
//!     that it writes through, and two writes of the same region with the same selection of the same root under a mask
//!     and its logical negation, including when those masks are forwarded from an enclosing region. Taking a window
//!     mask accesses no storage, provided its reference is live.
//!   - **Dynamic selections.** An access whose transform path is dynamic or otherwise unsupported may select any
//!     element of its root, so it counts as an access of the whole root and its mask is ignored. A read through such
//!     a selection requires the whole root to be initialized, and otherwise it fails with
//!     [`KernelInitializationError::UnknownSelection`]. A write through it establishes no coverage.
//!   - **Asynchronous copies.** An [`AsyncCopyOperation`](crate::memory::AsyncCopyOperation) requires its source
//!     selection to be initialized when it starts, rejects source and destination selections that overlap within one
//!     root, and reserves both selections until a [`WaitOperation`](crate::memory::WaitOperation) of the same region
//!     consumes its completion token. While a copy is pending, an access that overlaps its destination or a mutation
//!     that overlaps its source fails with [`KernelInitializationError::PendingCopyAccess`], as does ending (e.g.,
//!     freezing) a root that the copy reserves, even through an empty selection. Every other instruction input naming
//!     its token fails with [`KernelInitializationError::InvalidCopyTokenAccess`], except for the extension commits and
//!     waits at their declared completion inputs described below. The coverage of a static destination selection is
//!     published only at the wait. An instruction with attached regions may run while copies are pending only when none
//!     of its transitive accesses touches a reserved root or a pending token, and every copy that a region starts must
//!     complete in that region.
//!   - **Scratch allocations.** A [`ScratchOperation`](crate::memory::ScratchOperation) allocation starts empty.
//!   - **Extensions.** An extension operation declares its timing through [`KernelExtension::memory_semantics`],
//!     which must agree with its canonical reference effects, and otherwise it fails with
//!     [`KernelInitializationError::InvalidExtension`]. The completion input of a commit or a wait must reference a
//!     scalar token with no reference transforms, and otherwise it fails with
//!     [`KernelInitializationError::InvalidCopyToken`] or [`KernelInitializationError::InvalidExtension`]. Synchronous
//!     reference aliases must pair physical non-token references with matching referent shapes. These checks are
//!     structural, so they run once for every extension of the body, including in regions attached in several places,
//!     for an empty launch, and in branches that no analysis reaches. Synchronous operations access memory like
//!     portable operations, and allocations start empty. Asynchronous operations reserve their accesses like
//!     asynchronous copies until a wait consumes their completion allocation, and commits and waits require a
//!     completion allocation from the current region, failing with [`KernelInitializationError::InvalidCopyToken`]
//!     otherwise. Releases retire a physical non-token allocation of the current region that is neither a pending
//!     completion nor reserved by one. Extensions with attached regions are rejected.
//!   - **Completion protocols.** A portable async copy produces a token for a portable wait. An asynchronous
//!     extension declares the token's protocol in [`KernelExtensionMemorySemantics::Asynchronous`]. A commit or
//!     wait must declare a matching protocol, and a protocol that requires a commit admits exactly one before the
//!     wait. An incompatible completion fails with [`KernelInitializationError::IncompatibleCompletion`] before
//!     any reservation is retired or any deferred write is published.
//!
//! # Control Flow
//!
//! Each branch of a [`ConditionOperation`](ryft_core::ConditionOperation) is analyzed from the state that enters the
//! condition, and the coverage after the condition is the intersection of the coverage of its branches. A predicate
//! that compares a grid coordinate that is known to be zero in the current analysis case with a dimension constant, or
//! that negates or forwards such a predicate, has a known value, so coverage after the condition comes only from the
//! selected branch while untaken branches are still checked with complete entering coverage to validate local scratch
//! initialization and asynchronous copy and completion invariants. A [`WhileOperation`](ryft_core::WhileOperation) loop
//! must have an iteration bound. Its condition region is analyzed from the entering state and its body region once from
//! the state after the condition, while propagating loop-invariant inputs into both regions, and the loop leaves the
//! state after its first condition, so writes that only the body performs are never credited after the loop, which may
//! run no iteration. Entering roots never lose coverage and allocations of the body start anew at each region entry, so
//! the analysis of one iteration covers every later iteration. Other portable operations with attached regions are
//! unsupported.
//!
//! # Carry Axes
//!
//! A write-only parameter whose separable windows repeat only along one sequential grid axis carries its window along
//! that axis, its carry axis (i.e., the only grid axis with an extent greater than 1 that its mapping leaves unused,
//! when that axis is sequential). The grid points that share such a window form a chain ordered by that axis, so the
//! body may initialize the window only at the first step of the chain (e.g., the Pallas form `pl.when(k == 0)`) and
//! accumulate into it at every step. The body is analyzed once for every combination of a first case and a later case
//! of each carry axis. In the first case, the carry coordinate is zero and the parameters carried along that axis start
//! empty. In the later case, they start complete, because the previous step of the chain left the same window
//! complete. The coordinate of a grid axis with extent 1 is zero in every case. Every case must leave every
//! write-only parameter complete, and otherwise it fails with [`KernelInitializationError::IncompleteBody`]. Every
//! carry axis has an extent of at least 2, so a launch with grid points has at most as many cases as grid points.
//! Each case is one body analysis, so a launch with more than one case and more cases than `maximum_programs` fails
//! with [`KernelInitializationError::QualificationLimit`] even when no parameter is enumerated.
//!
//! # Launch Qualification
//!
//! Dynamic full array shapes are already rejected by [`KernelParameter::new`]. A launch with unspecialized scalar
//! prefetch or dynamic grid extents fails with [`KernelInitializationError::UnsupportedLaunch`]. The boundary and the
//! structure of the body are validated before that check, because they depend on neither the prefetched values nor the
//! grid extents. A launch is therefore deferred only for a body that satisfies them, and what remains undecided belongs
//! to the reference accesses of the body and to the windows of the call, which simplification keeps. Qualification
//! skips grid enumeration at every budget for a parameter when [`BlockMapping::tiling_axes`] recognizes its mapping
//! and each grid coordinate is used by at most one block axis. Interpreting the mapping at the maximal grid point
//! checks every window's bounds and the coverage of a write-only output, and its mutable windows may repeat only along
//! one sequential grid axis, which orders the grid points that share a window. Qualification likewise skips grid
//! enumeration at every budget after structural validation for a read-only or read-write parameter whose mapping
//! starts are each affine in at most one input (i.e., built from `Constant`, `Add`, and `Mul` without dead
//! instructions), provided any non-atomic, non-empty mutations have at most one unseparated varying grid axis and that
//! axis is sequential, where a varying grid axis is separated when some block axis advances along it by at least its
//! logical block extent. Parameters whose clipped edge windows appear unordered on full logical extents and all other
//! mappings are interpreted at every grid point when the grid has at most `maximum_programs` points, and otherwise the
//! launch fails with [`KernelInitializationError::QualificationLimit`] before coverage is analyzed. The overlapping
//! mutable windows of an enumerated mapping must belong to grid points that the grid orders, and the union of its
//! windows must cover a write-only output. Mutable windows that are only accumulated atomically may overlap freely.
//! Overlapping windows fail with [`KernelInitializationError::OverlappingWindows`] and uncovered outputs with
//! [`KernelInitializationError::IncompleteOutput`]. Finally, every non-empty reading access without a mask that the
//! body analysis recorded on a masked parameter must stay within the elements that are valid in the window of every
//! grid point, and otherwise it fails with [`KernelMemoryError::UnmaskedWindowAccess`].
//!
//! An empty launch (i.e., a grid with an axis of extent 0) never runs its body. Its body still passes the validation
//! of the call and the structural operation, loop bound, extension, and completion protocol checks of its closure, and
//! every write-only output with an element still fails with [`KernelInitializationError::IncompleteOutput`], because no
//! window covers it. The coverage of the body is not analyzed, so no carry case is enumerated and no read needs to be
//! initialized.

// Initialized element intervals are lists of ranges that often hold one interval, which this lint mistakes for a
// range to collect.
#![allow(clippy::single_range_in_vec_init)]

use std::collections::{BTreeMap, BTreeSet};
use std::mem::take;
use std::ops::Range;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformPath, ArraySliceAxis, ArrayType, Atom, AtomId, ComparisonDirection, DataType, Dimension,
    DimensionOperation, DimensionValue, InstructionId, Operation, ProgramError, ReferenceAccessMode, ReferenceEffect,
    ReferenceRoot, ReferenceType, ReferenceViewOverlap, RegionId, RegionRef, Type, Typed, TypedProgram, ValueId,
};
use thiserror::Error;

use crate::calls::{KernelCallOperation, KernelError, KernelParameter};
use crate::grids::GridExecution;
use crate::mappings::{AffineWindowAxis, BlockMapping, BlockMappingError, BlockWindow, BoundaryPolicy};
use crate::memory::{KernelMemoryError, WAIT_OPERATION_NAME};
use crate::operations::{
    KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics, KernelOperation,
    is_completion_compatible,
};
use crate::validation::{KernelParameterAccess, KernelReferenceSummary, KernelSwapLowering};

// TODO(eaplatanios): Review this module.

/// A body or launch lacks a definite initialization or disjointness proof.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelInitializationError {
    #[error(transparent)]
    Memory(#[from] KernelMemoryError),

    #[error(transparent)]
    Call(#[from] KernelError),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Mapping(#[from] BlockMappingError),

    #[error("reference {} in {} is not a pending async copy token from this region", value.atom(), value.region())]
    InvalidCopyToken { value: ValueId },

    #[error("kernel instruction {instruction} accesses copy token {token} without `{WAIT_OPERATION_NAME}`")]
    InvalidCopyTokenAccess { instruction: InstructionId, token: ReferenceRoot },

    #[error("kernel instruction {instruction} does not follow the completion protocol of pending copy {token}")]
    IncompatibleCompletion { instruction: InstructionId, token: ReferenceRoot },

    #[error("kernel instruction {instruction} conflicts with pending copy {token}")]
    PendingCopyAccess { instruction: InstructionId, token: ReferenceRoot },

    #[error("async copy at {instruction} has overlapping source and destination views")]
    OverlappingCopy { instruction: InstructionId },

    #[error("pending async copies cannot cross the region boundary at {instruction}")]
    CrossRegionCopy { instruction: InstructionId },

    #[error("kernel region exits without waiting for async copy {token}")]
    UnwaitedCopy { token: ReferenceRoot },

    #[error("kernel loop {instruction} requires an iteration bound")]
    UnboundedLoop { instruction: InstructionId },

    #[error("kernel initialization does not support operation `{operation}` at {instruction}")]
    UnsupportedOperation { operation: &'static str, instruction: InstructionId },

    #[error("invalid kernel extension memory contract at {instruction}: {message}")]
    InvalidExtension { instruction: InstructionId, message: String },

    #[error("kernel initialization cannot prove the selection of reference input {input_index} at {instruction}")]
    UnknownSelection {
        instruction: InstructionId,

        /// Position among the instruction's inputs of the reference input with a dynamic or unsupported transform path.
        input_index: usize,
    },

    #[error("kernel instruction {instruction} reads uninitialized elements of {root}")]
    UninitializedRead { instruction: InstructionId, root: ReferenceRoot },

    #[error("kernel body does not definitely initialize write-only parameter {parameter}")]
    IncompleteBody { parameter: usize },

    #[error("kernel initialization cannot statically resolve the {boundary} of the launch")]
    UnsupportedLaunch {
        /// Launch metadata component that is not statically resolved, such as unspecialized scalar prefetch or grid
        /// extents.
        boundary: &'static str,
    },

    #[error("kernel qualification requires {programs} programs, exceeding the limit {maximum}")]
    QualificationLimit { programs: usize, maximum: usize },

    #[error("kernel parameter {parameter} has overlapping mutable windows")]
    OverlappingWindows { parameter: usize },

    #[error("kernel grid does not cover write-only parameter {parameter}")]
    IncompleteOutput { parameter: usize },
}

/// Validates definite body writes and complete, disjoint static output windows before memory allocation or execution.
///
/// The supplied [`RegionRef`] is validated against this exact [`KernelCallOperation`]. Read-only and read-write inputs
/// begin initialized, and write-only outputs begin empty. A write-only output whose separable windows repeat only along
/// one sequential grid axis, its carry axis, begins empty only at the first step along that axis and begins complete
/// at every later step, because the previous step along that axis left the same window complete. The body is validated
/// for every combination of first and later steps across the carry axes. A condition whose predicate is resolved from
/// a grid coordinate that is zero (i.e., a carry coordinate at the first step or the coordinate of an axis with extent
/// `1`) credits coverage only from its selected branch while still checking untaken branches with complete entering
/// coverage for local scratch and completion protocol safety, and every other condition intersects the coverage of its
/// branches. Masked windows preserve fixed logical tile types, with raw reads checked against actual valid elements and
/// output publication clipped to the full array. Unresolved selections never establish writes, and reads through them
/// require their whole root to be initialized. Static separable tiling and separated affine windows evaluate the
/// canonical mapping program at the maximal coordinate without enumerating the grid, and other mappings fall back to
/// bounded enumeration within `maximum_programs` through the same interpreter. Overlapping mutable windows require grid
/// ordering or exclusively atomic accumulation. Conflicts between atomic and other accesses remain races, because
/// deterministic host traversal does not provide ordering that the grid contract lacks. An empty launch without grid
/// points never runs its body, so it skips body coverage analysis while still validating the call, the structural
/// operation, loop bound, extension, and completion protocol invariants of the body closure, and the coverage of
/// write-only outputs, leaving any write-only output with an element uncovered.
///
/// # Parameters
///
///   - `region`: Actual attached body being qualified. It is qualified as given, and the identifiers in the errors
///     are those of `region`. A [`KernelDefinition`](crate::calls::KernelDefinition) holds its body in simplified
///     form, so qualifying the body of a definition never covers dead work.
///   - `call`: Canonical grid, full array types, accesses, and mappings for `region`.
///   - `maximum_programs`: Maximum grid size to enumerate when a parameter lacks a separable tiling or qualified
///     affine window proof, and maximum number of first or later cases of carried axes to analyze when the launch
///     has more than one. Larger launches that require enumeration are rejected after structural validation and
///     before coverage analysis. This resource limit is excluded from kernel semantic identity. Only the debug
///     interpreter entry points (e.g.,
///     [`KernelDefinition::interpret_with_options`](crate::calls::KernelDefinition::interpret_with_options)) also cap
///     grid points when no enumeration is needed here.
///
/// # Errors
///
/// Returns a [`KernelInitializationError`] when the body or its launch lacks a proof, whether because the body fails
/// the type, boundary, or reference validation of `call`, reads an element that is not definitely initialized, leaves a
/// write-only parameter incomplete, misuses a pending asynchronous copy, or has no transfer rule for one of its
/// operations, or because the launch has unspecialized scalar prefetch or dynamic grid extents, needs more than
/// `maximum_programs` grid points to be enumerated or more than `maximum_programs` carry axis cases (i.e., when more
/// than one case exists) to be analyzed, leaves a write-only output uncovered, has overlapping mutable windows that the
/// grid does not order, or reads the padding of a masked window without a mask.
#[inline]
pub fn validate_kernel_initialization<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    call: &KernelCallOperation,
    maximum_programs: usize,
) -> Result<(), KernelInitializationError> {
    validated_kernel_references(region, call, maximum_programs).map(|_| ())
}

/// Validates `region` against `call` exactly like [`validate_kernel_initialization`] and returns the
/// [`KernelReferenceSummary`] of the validated body. The host interpreter replays the body with that summary, so it
/// does not validate the body a second time.
pub(crate) fn validated_kernel_references<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    call: &KernelCallOperation,
    maximum_programs: usize,
) -> Result<KernelReferenceSummary, KernelInitializationError> {
    // The body and its structure are validated before a launch is deferred, because they depend on neither the
    // scalar prefetch values nor the grid extents.
    let references = call.validate_body(region)?;
    let extensions = validate_structure(region, &references)?;
    if !call.prefetch_types().is_empty() {
        return Err(KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" });
    }

    let extents = call
        .grid()
        .static_extents()
        .ok_or(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" })?;
    let points = call.grid().points(&extents).map_err(KernelError::from)?;
    let parameter_addressings = call
        .parameters()
        .iter()
        .map(|declaration| ArrayAddressing::new(declaration.r#type().into_owned()))
        .collect::<Result<Vec<_>, _>>()?;

    let tiling_axes = separable_tiling_axes(call);
    let mut affine_windows = Vec::with_capacity(call.parameters().len());
    for (parameter, declaration) in call.parameters().iter().enumerate() {
        let summary = references.parameter(parameter).unwrap();
        let non_atomic_mutable = summary.is_mutated() && !summary.is_atomic_only();
        let qualified_affine = tiling_axes[parameter].is_none()
            && has_qualified_affine_windows(
                call,
                &extents,
                declaration,
                &parameter_addressings[parameter],
                non_atomic_mutable,
            );
        if points.len() > maximum_programs && tiling_axes[parameter].is_none() && !qualified_affine {
            return Err(KernelInitializationError::QualificationLimit {
                programs: points.len(),
                maximum: maximum_programs,
            });
        }
        affine_windows.push(qualified_affine);
    }

    let carry_axes = carry_axes(call, &extents, &tiling_axes);
    let carried_axes = carry_axes.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();

    // A write-only parameter carries its window along its carry axis, the only sequential grid axis with an extent
    // greater than 1 that its separable mapping leaves unused, when it has no other such axis of either execution.
    // Separable windows of distinct coordinates along the used axes are disjoint, so the grid points that share such a
    // window differ only in the carry coordinate, and no other grid point accesses that window. The sequential axis
    // orders those points into a chain `k = 0, 1, 2, ...`. The body is analyzed once for every assignment of a first
    // or a later case to each carry axis. In the first case, the carry coordinate is zero and every parameter carried
    // along that axis starts empty. In the later case, every parameter carried along that axis starts complete. Every
    // analysis requires every write-only parameter to end complete, and the coverage of an entering root never shrinks
    // during a body, because writes only add coverage and branch joins intersect states that each contain the
    // entering coverage. By induction along each chain, the step at `k = 0` leaves its window complete, and every step
    // at `k > 0` enters with the window that its predecessor left complete, which is the later case. Masked windows
    // reload the valid elements that their predecessor published and keep zero padding, so their tiles are
    // deterministic too. Every combination of cases occurs at some grid point, and because every carry axis has an
    // extent of at least 2, a launch with grid points has at most as many cases as grid points. Each case is one body
    // analysis, so more than one case must fit `maximum_programs` even when no parameter is enumerated, and otherwise
    // the launch fails with `QualificationLimit`. A grid axis with extent 1 always has coordinate zero, which every
    // case knows. An empty launch runs no body, so no case is analyzed, even though its carry axes may be too many to
    // count their cases. The structural extension declarations were already validated above, independently of the
    // cases.
    let cases = if points.len() == 0 {
        0
    } else {
        // The limit reports the cases that would be analyzed rather than the grid points.
        let cases = carry_case_count(carried_axes.len());
        if cases > maximum_programs.max(1) {
            return Err(KernelInitializationError::QualificationLimit { programs: cases, maximum: maximum_programs });
        }
        cases
    };

    let body_addressings = call
        .parameters()
        .iter()
        .map(|declaration| ArrayAddressing::new(declaration.referent_type().clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut bindings = BTreeMap::new();
    for parameter in 0..call.parameters().len() {
        let root = ReferenceRoot::RegionInput { region: region.id(), input_index: parameter };
        bindings.insert(root, root);
    }

    let mut unmasked_accesses = Vec::new();
    for case in 0..cases {
        let later = |axis: usize| {
            carried_axes
                .iter()
                .position(|&carried| carried == axis)
                .is_some_and(|position| (case >> position) & 1 == 1)
        };
        let zero_coordinates = extents
            .iter()
            .enumerate()
            .filter(|&(axis, &extent)| extent == 1 || (carried_axes.contains(&axis) && !later(axis)))
            .map(|(axis, _)| ValueId::new(region.id(), region.input_ids()[call.parameters().len() + axis]))
            .collect();
        let mut states = BTreeMap::new();
        let mut addressings = BTreeMap::new();
        for (parameter, declaration) in call.parameters().iter().enumerate() {
            let root = ReferenceRoot::RegionInput { region: region.id(), input_index: parameter };
            let addressing = body_addressings[parameter].clone();
            let count = addressing.element_count();
            let empty =
                declaration.access() == KernelParameterAccess::WriteOnly && !carry_axes[parameter].is_some_and(later);
            states.insert(root, if empty || count == 0 { vec![] } else { vec![0..count] });
            addressings.insert(root, addressing);
        }

        let mut initialization =
            Initialization::new(&references, &extensions, states, addressings, zero_coordinates, true, true);
        initialization.region(region, &bindings)?;

        for (parameter, declaration) in call.parameters().iter().enumerate() {
            let root = ReferenceRoot::RegionInput { region: region.id(), input_index: parameter };
            let count = initialization.addressings[&root].element_count();
            if declaration.access() == KernelParameterAccess::WriteOnly
                && !contains(&initialization.states[&root], &(0..count))
            {
                return Err(KernelInitializationError::IncompleteBody { parameter });
            }
        }
        unmasked_accesses.extend(initialization.unmasked_accesses);
    }

    let maximal_point = (points.len() != 0).then(|| extents.iter().map(|&extent| extent - 1).collect::<Vec<_>>());
    let mut valid_shapes = BTreeMap::new();
    for (parameter, declaration) in call.parameters().iter().enumerate() {
        let root = ReferenceRoot::RegionInput { region: region.id(), input_index: parameter };
        let mapping = declaration.mapping();
        let summary = references.parameter(parameter).unwrap();
        let mutable = summary.is_mutated();
        let atomic_only = summary.is_atomic_only();
        let addressing = &parameter_addressings[parameter];
        // `KernelParameter::new` guarantees that every parameter has a static full array shape.
        let shape = addressing.r#type().static_shape().unwrap();

        if let Some(axes) = &tiling_axes[parameter] {
            let Some(maximal_point) = &maximal_point else {
                if declaration.access() == KernelParameterAccess::WriteOnly && addressing.element_count() != 0 {
                    return Err(KernelInitializationError::IncompleteOutput { parameter });
                }
                continue;
            };
            // Every recognized start is monotone. Interpreting the maximal coordinate preserves canonical input
            // binding, checked arithmetic, and bounds diagnostics without enumerating the launch.
            let last = evaluate_window(mapping, maximal_point, shape.dimensions())?;
            if mapping.boundary_policy() == BoundaryPolicy::Masked {
                valid_shapes.insert(root, last.valid_shape());
            }
            let empty = addressing.element_count() == 0 || mapping.block_shape().contains(&0);
            if mutable && !atomic_only && !empty {
                let repeated_axes = repeated_axes(&extents, axes);
                // Equal windows differ only on unused axes. A single sequential axis totally orders those points, and
                // two varying sequential axes already contain incomparable opposite moves.
                if repeated_axes.len() > 1
                    || repeated_axes
                        .first()
                        .is_some_and(|&axis| call.grid().axes()[axis].execution() == GridExecution::Parallel)
                {
                    return Err(KernelInitializationError::OverlappingWindows { parameter });
                }
            }
            if declaration.access() == KernelParameterAccess::WriteOnly
                && addressing.element_count() != 0
                && last
                    .valid_axes()
                    .iter()
                    .zip(shape.dimensions())
                    .any(|(axis, &extent)| axis.start() + axis.size() != extent)
            {
                return Err(KernelInitializationError::IncompleteOutput { parameter });
            }
            continue;
        }

        if affine_windows[parameter] {
            // Every affine start is monotonically non-decreasing in the grid coordinates, and valid masked window
            // extents are monotonically non-increasing in the start, so evaluating at the maximal grid point checks
            // bounds and arithmetic for every grid point and yields the smallest valid window along each axis.
            if let Some(maximal_point) = &maximal_point {
                let last = evaluate_window(mapping, maximal_point, shape.dimensions())?;
                if mapping.boundary_policy() == BoundaryPolicy::Masked {
                    valid_shapes.insert(root, last.valid_shape());
                }
            }
            continue;
        }

        let mut valid_shape = mapping.block_shape().to_vec();
        let mut covered = Vec::new();
        let mut previous_windows: Vec<(Vec<usize>, BlockWindow)> = Vec::new();
        for point in points.clone() {
            let window = evaluate_window(mapping, &point, shape.dimensions())?;
            for (valid, &size) in valid_shape.iter_mut().zip(&window.valid_shape()) {
                *valid = (*valid).min(size);
            }
            if mutable {
                if !atomic_only {
                    for (previous_point, previous_window) in &previous_windows {
                        if !call.grid().points_are_ordered(previous_point, &point)
                            && previous_window.overlap(&window) != ReferenceViewOverlap::Disjoint
                        {
                            return Err(KernelInitializationError::OverlappingWindows { parameter });
                        }
                    }
                }
                for range in logical_element_ranges(addressing, window.valid_axes())? {
                    insert(&mut covered, range);
                }
                if !atomic_only {
                    previous_windows.push((point, window));
                }
            }
        }
        if mapping.boundary_policy() == BoundaryPolicy::Masked && points.len() != 0 {
            valid_shapes.insert(root, valid_shape);
        }
        if declaration.access() == KernelParameterAccess::WriteOnly
            && !contains(&covered, &(0..addressing.element_count()))
        {
            return Err(KernelInitializationError::IncompleteOutput { parameter });
        }
    }

    for (root, operation, axes) in &unmasked_accesses {
        if let Some(valid_shape) = valid_shapes.get(root)
            && !axes.iter().any(|axis| axis.size() == 0)
            && axes.iter().zip(valid_shape).any(|(axis, &valid)| axis.start() + axis.size() > valid)
        {
            return Err(KernelMemoryError::UnmaskedWindowAccess { operation }.into());
        }
    }

    Ok(references)
}

/// Returns whether qualifying a launch of `call` at `maximum_programs` can fail with
/// [`KernelInitializationError::QualificationLimit`], judging by the call alone. The answer follows the limits of
/// [`validate_kernel_initialization`] exactly, except that it assumes that the body writes every read-write parameter
/// non-atomically, which only the body can tell. It is `false` for a call with a dynamic grid or scalar prefetch
/// values, which is qualified when it runs.
///
/// A consumer with a larger budget may find an initialization error that qualification at `maximum_programs` cannot
/// reach, so [`KernelCallOperation::effects`] declares an assertion for such a call, which keeps that error observable
/// when the results of the call are unused.
pub(crate) fn may_exceed_qualification_limit(call: &KernelCallOperation, maximum_programs: usize) -> bool {
    let Some(extents) = call.grid().static_extents().filter(|_| call.prefetch_types().is_empty()) else {
        return false;
    };
    let Ok(points) = call.grid().points(&extents) else {
        return false;
    };
    if points.len() == 0 {
        return false;
    }

    let tiling_axes = separable_tiling_axes(call);
    let is_enumerated = |(declaration, tiling_axes): (&KernelParameter, &Option<Vec<Option<usize>>>)| {
        if tiling_axes.is_some() {
            return false;
        }
        // `KernelParameter::new` validates `ArrayAddressing` for every parameter.
        let addressing = ArrayAddressing::new(declaration.r#type().into_owned()).unwrap();
        !has_qualified_affine_windows(
            call,
            &extents,
            declaration,
            &addressing,
            declaration.access() == KernelParameterAccess::ReadWrite,
        )
    };

    let carried_axes = carry_axes(call, &extents, &tiling_axes).into_iter().flatten().collect::<BTreeSet<_>>();
    (points.len() > maximum_programs && call.parameters().iter().zip(&tiling_axes).any(is_enumerated))
        || carry_case_count(carried_axes.len()) > maximum_programs.max(1)
}

/// Returns whether `operation` is an SPMD collective, explicit placement, or unresolved composite or region carrier
/// that kernel initialization and interpretation never admit inside a kernel body.
pub(crate) fn is_unsupported_portable_operation(operation: &ArrayIrOperation<Array>) -> bool {
    matches!(
        operation,
        ArrayIrOperation::Array(
            ArrayOperation::AxisIndex(_)
                | ArrayOperation::ParallelReduce(_)
                | ArrayOperation::ParallelVary(_)
                | ArrayOperation::ParallelCast(_)
                | ArrayOperation::ParallelAllGather(_)
                | ArrayOperation::ParallelSumScatter(_)
                | ArrayOperation::ParallelPermute(_)
                | ArrayOperation::ParallelBroadcast(_)
                | ArrayOperation::ParallelAllToAll(_)
                | ArrayOperation::ParallelRaggedAllToAll(_)
                | ArrayOperation::Place(_)
                | ArrayOperation::Reshard(_)
                | ArrayOperation::ConstrainSharding(_)
                | ArrayOperation::Condition(_)
                | ArrayOperation::While(_)
                | ArrayOperation::Scan(_)
                | ArrayOperation::Rematerialize(_)
                | ArrayOperation::LinearCall(_)
                | ArrayOperation::Composite(_)
                | ArrayOperation::CompositeTranspose(_),
        ) | ArrayIrOperation::ParallelAllGather(_)
            | ArrayIrOperation::ParallelSumScatter(_)
            | ArrayIrOperation::ParallelAllToAll(_)
            | ArrayIrOperation::ParallelRaggedAllToAll(_)
            | ArrayIrOperation::ShardMap(_)
            | ArrayIrOperation::Scan(_)
            | ArrayIrOperation::Rematerialize(_)
            | ArrayIrOperation::LinearCall(_)
            | ArrayIrOperation::Call(_)
            | ArrayIrOperation::Composite(_)
            | ArrayIrOperation::CompositeTranspose(_)
            | ArrayIrOperation::LiftedComposite(_)
            | ArrayIrOperation::LiftedCompositeTranspose(_),
    )
}

/// Ordered coverage state, keyed by canonical roots after substituting the inputs of each particular attachment.
struct Initialization<'o> {
    /// Canonical access and view analysis of the whole closure of the body.
    references: &'o KernelReferenceSummary,

    /// Prevalidated structural declarations for every extension instruction in the body closure.
    extensions: &'o BTreeMap<InstructionId, (KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>)>,

    /// Definitely initialized logical intervals for every encountered root.
    states: BTreeMap<ReferenceRoot, Vec<Range<usize>>>,

    /// Checked static storage addressings used to interpret canonical selections for every encountered root.
    addressings: BTreeMap<ReferenceRoot, ArrayAddressing>,

    /// Ordinary reads and read-write accesses checked against actual launch validity after body initialization. Swaps
    /// lowered to stores never read, so they are not recorded.
    unmasked_accesses: Vec<(ReferenceRoot, &'static str, Vec<ArraySliceAxis>)>,

    /// Outstanding asynchronous access reservations keyed by their canonical completion allocation.
    pending_copies: BTreeMap<ReferenceRoot, PendingCopy>,

    /// Grid coordinate inputs of the body's entry region that are zero in this analysis case.
    zero_coordinates: BTreeSet<ValueId>,

    /// Ancestor value origins for region inputs forwarded unchanged across enclosing conditions and loops.
    value_bindings: BTreeMap<ValueId, ValueId>,

    /// Untaken condition attachments already checked with complete entering coverage in this analysis case.
    checked_untaken: BTreeSet<(RegionId, BTreeMap<ReferenceRoot, ReferenceRoot>, BTreeMap<ValueId, ValueId>)>,

    /// Whether reads require definite initialization and record unmasked parameter window accesses.
    check_reads: bool,

    /// Whether attached control flow regions are traversed recursively from this region pass.
    visit_nested: bool,
}

impl<'o> Initialization<'o> {
    /// Creates an initialization pass over `references` and `extensions` starting from `states` and `addressings`.
    #[inline]
    fn new(
        references: &'o KernelReferenceSummary,
        extensions: &'o BTreeMap<InstructionId, (KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>)>,
        states: BTreeMap<ReferenceRoot, Vec<Range<usize>>>,
        addressings: BTreeMap<ReferenceRoot, ArrayAddressing>,
        zero_coordinates: BTreeSet<ValueId>,
        check_reads: bool,
        visit_nested: bool,
    ) -> Self {
        Self {
            references,
            extensions,
            states,
            addressings,
            unmasked_accesses: Vec::new(),
            pending_copies: BTreeMap::new(),
            zero_coordinates,
            value_bindings: BTreeMap::new(),
            checked_untaken: BTreeSet::new(),
            check_reads,
            visit_nested,
        }
    }

    /// Visits instructions in execution order, in which releases retire allocations and joins retain definite
    /// coverage. Copies that are pending when the region is entered stay pending throughout it, and every copy that the
    /// region starts must complete in it, so the pending copies on exit are exactly those on entry.
    fn region<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        bindings: &BTreeMap<ReferenceRoot, ReferenceRoot>,
    ) -> Result<(), KernelInitializationError> {
        let entering_copies = self.pending_copies.keys().copied().collect::<BTreeSet<_>>();
        for (index, instruction) in region.instructions().iter().enumerate() {
            let instruction_id = InstructionId::new(region.id(), index);

            // Attached regions may run while copies are pending, as long as no access anywhere in them touches a root
            // that a pending copy reserves, including its completion token. This is sound because the attached regions
            // then neither observe nor modify reserved storage, and they cannot complete a copy started outside them,
            // since waits and commits only accept tokens of their own region and the token root is untouched. The
            // check is at root granularity because the transitive accesses of an instruction carry no selections.
            if !instruction.regions().is_empty()
                && !self.pending_copies.is_empty()
                && let Some(access) = self.references.analysis().analysis().transitive_access(instruction_id)
                && access.roots().any(|root| {
                    let root = bindings.get(&root).copied().unwrap_or(root);
                    self.pending_copies.iter().any(|(&token, copy)| {
                        token == root || copy.accesses.iter().any(|(reserved, _, _)| *reserved == root)
                    })
                })
            {
                return Err(KernelInitializationError::CrossRegionCopy { instruction: instruction_id });
            }

            let completion_input = match instruction.operation() {
                KernelOperation::Wait(_) => Some(0),
                KernelOperation::Extension(_) => {
                    match self.extensions.get(&instruction_id).map(|(semantics, _)| *semantics) {
                        Some(
                            KernelExtensionMemorySemantics::Commit { completion_input_index, .. }
                            | KernelExtensionMemorySemantics::Wait { completion_input_index, .. },
                        ) => Some(completion_input_index),
                        _ => None,
                    }
                }
                _ => None,
            };
            if !self.pending_copies.is_empty() {
                for (input_index, &input) in instruction.inputs().iter().enumerate() {
                    if completion_input != Some(input_index)
                        && region.atoms()[input.index()].r#type().is_reference()
                        && let Some(original) =
                            self.references.analysis().analysis().root_of(ValueId::new(region.id(), input))
                    {
                        let root = bindings.get(&original).copied().unwrap_or(original);
                        if self.pending_copies.contains_key(&root) {
                            return Err(KernelInitializationError::InvalidCopyTokenAccess {
                                instruction: instruction_id,
                                token: root,
                            });
                        }
                    }
                }
            }

            match instruction.operation() {
                KernelOperation::Portable(operation) => {
                    if !instruction.regions().is_empty() {
                        match operation {
                            ArrayIrOperation::Condition(_) => {
                                if !self.visit_nested {
                                    continue;
                                }
                                // Every branch leaves the pending copies exactly as it found them, so only coverage is
                                // joined. A predicate that is known in this analysis case credits only its taken
                                // branch, while untaken branches are still checked with complete entering coverage so
                                // local scratch and protocol bugs cannot hide behind `extent == 1` or first step
                                // specialization. The true branch is attached first.
                                let taken = self
                                    .known_predicate(region, instruction.inputs()[0])
                                    .map(|known| usize::from(!known));
                                let entering = self.states.clone();
                                let saved_value_bindings = self.value_bindings.clone();
                                let mut joined = None;

                                for (position, &nested) in instruction.regions().iter().enumerate() {
                                    let nested_region = region.with_id(nested).unwrap();
                                    let nested_bindings = self.bindings(instruction_id, position, bindings);
                                    self.value_bindings = saved_value_bindings.clone();
                                    for (input_index, &nested_input) in nested_region.input_ids().iter().enumerate() {
                                        if let Some(&caller_input) = instruction.inputs().get(1 + input_index) {
                                            let origin = self.resolve_value(ValueId::new(region.id(), caller_input));
                                            self.value_bindings.insert(ValueId::new(nested, nested_input), origin);
                                        }
                                    }

                                    if taken.is_some_and(|taken| taken != position) {
                                        if self.checked_untaken.insert((
                                            nested,
                                            nested_bindings.clone(),
                                            self.value_bindings.clone(),
                                        )) {
                                            let saved_states = self.states.clone();
                                            let saved_zero_coordinates = take(&mut self.zero_coordinates);
                                            let saved_unmasked_count = self.unmasked_accesses.len();
                                            for (&root, ranges) in &mut self.states {
                                                let count = self.addressings[&root].element_count();
                                                *ranges = if count == 0 { vec![] } else { vec![0..count] };
                                            }
                                            let result = self.region(nested_region, &nested_bindings);
                                            self.states = saved_states;
                                            self.zero_coordinates = saved_zero_coordinates;
                                            self.unmasked_accesses.truncate(saved_unmasked_count);
                                            self.value_bindings = saved_value_bindings.clone();
                                            result?;
                                        }
                                        continue;
                                    }

                                    self.states = entering.clone();
                                    let result = self.region(nested_region, &nested_bindings);
                                    self.value_bindings = saved_value_bindings.clone();
                                    result?;
                                    joined = Some(match joined {
                                        None => self.states.clone(),
                                        Some(previous) => intersect_states(previous, &self.states),
                                    });
                                }

                                self.value_bindings = saved_value_bindings;
                                self.states = joined.unwrap_or(entering);
                            }
                            ArrayIrOperation::While(_) => {
                                if !self.visit_nested {
                                    continue;
                                }
                                // The first condition always executes, including on the path that runs no body.
                                // Existing lifetime validation forbids consuming entering roots, and stores only add
                                // coverage, so validating the first body from this state suffices for the
                                // initialization safety of subsequent iterations. This is the monotone fixed point
                                // subset, because local allocations reset at each region entry, entering roots never
                                // lose initialized elements, and reads are checked before each write. The path that
                                // runs no iteration prevents crediting writes that only the body performs after the
                                // loop.
                                let condition_region = region.with_id(instruction.regions()[0]).unwrap();
                                let body_region = region.with_id(instruction.regions()[1]).unwrap();
                                let saved_value_bindings = self.value_bindings.clone();
                                for (input_index, &caller_input) in instruction.inputs().iter().enumerate() {
                                    let body_input = body_region.input_ids()[input_index];
                                    let body_output = body_region.output_ids()[input_index];
                                    let is_invariant = is_passthrough_atom(body_region, body_output, body_input)
                                        || matches!(
                                            body_region.atoms()[body_input.index()].r#type().as_ref(),
                                            ArrayIrType::Dimension(r#type) if r#type.extent().is_some(),
                                        )
                                        || body_region.atoms()[body_input.index()].r#type().is_reference();
                                    if is_invariant {
                                        let origin = self.resolve_value(ValueId::new(region.id(), caller_input));
                                        let condition_input = condition_region.input_ids()[input_index];
                                        self.value_bindings
                                            .insert(ValueId::new(condition_region.id(), condition_input), origin);
                                        self.value_bindings.insert(ValueId::new(body_region.id(), body_input), origin);
                                    }
                                }

                                let condition_bindings = self.bindings(instruction_id, 0, bindings);
                                if let Err(error) = self.region(condition_region, &condition_bindings) {
                                    self.value_bindings = saved_value_bindings;
                                    return Err(error);
                                }
                                let condition_state = self.states.clone();
                                let body_bindings = self.bindings(instruction_id, 1, bindings);
                                let body_result = self.region(body_region, &body_bindings);
                                self.value_bindings = saved_value_bindings;
                                body_result?;
                                self.states = condition_state;
                            }
                            _ => unreachable!("validated by validate_structure"),
                        }
                        continue;
                    }

                    if matches!(operation, ArrayIrOperation::ReferenceNew(_)) {
                        let root = ReferenceRoot::Allocation { instruction: instruction_id, output_index: 0 };
                        let r#type = region.atoms()[instruction.outputs()[0].index()].r#type();
                        let ArrayIrType::Reference(r#type) = r#type.as_ref() else { unreachable!() };
                        let addressing = ArrayAddressing::new(r#type.referent().clone())?;
                        let count = addressing.element_count();
                        self.states.insert(root, if count == 0 { vec![] } else { vec![0..count] });
                        self.addressings.insert(root, addressing);
                    }
                    self.accesses(region, instruction_id, bindings, None, false)?;
                }
                KernelOperation::Call(_) => unreachable!("validated by validate_structure"),
                KernelOperation::Scratch(operation) => {
                    let root = ReferenceRoot::Allocation { instruction: instruction_id, output_index: 0 };
                    self.states.insert(root, Vec::new());
                    self.addressings.insert(root, ArrayAddressing::new(operation.referent().clone())?);
                }
                KernelOperation::TileLoad(_) => {
                    self.accesses(region, instruction_id, bindings, None, false)?;
                }
                KernelOperation::TileStore(_) => {
                    // Dynamically positioned tile stores may write any window within their destination view, so they
                    // check liveness and pending copy reservations across that view without establishing coverage for
                    // the whole view.
                    self.accesses(region, instruction_id, bindings, None, true)?;
                }
                KernelOperation::AsyncCopy(_) => {
                    let (source, source_axes) =
                        self.selection(instruction_id, 0, ValueId::new(region.id(), instruction.inputs()[0]), bindings);
                    let (destination, destination_axes) =
                        self.selection(instruction_id, 1, ValueId::new(region.id(), instruction.inputs()[1]), bindings);
                    let reservations = vec![
                        (source, source_axes, ReferenceAccessMode::Read),
                        (destination, destination_axes, ReferenceAccessMode::Write),
                    ];
                    self.validate_disjoint_reservations(instruction_id, &reservations)?;
                    self.accesses(region, instruction_id, bindings, None, true)?;
                    let token = ReferenceRoot::Allocation { instruction: instruction_id, output_index: 0 };
                    self.pending_copies
                        .insert(token, PendingCopy { accesses: reservations, protocol: None, committed: false });
                    self.addressings.insert(token, ArrayAddressing::new(ArrayType::scalar(DataType::Token))?);
                    self.states.insert(token, vec![0..1]);
                }
                KernelOperation::Wait(_) => {
                    let value = ValueId::new(region.id(), instruction.inputs()[0]);
                    let original = self.references.analysis().analysis().root_of(value).unwrap();
                    let token = bindings.get(&original).copied().unwrap_or(original);
                    self.complete(instruction_id, value, token, None, false)?;
                }
                KernelOperation::MaskedLoad(_) => {
                    self.accesses(region, instruction_id, bindings, Some(instruction.inputs()[1]), false)?;
                }
                KernelOperation::MaskedStore(_)
                | KernelOperation::MaskedSwap(_)
                | KernelOperation::MaskedAtomicAddUpdate(_) => {
                    self.accesses(region, instruction_id, bindings, Some(instruction.inputs()[2]), false)?;
                }
                KernelOperation::WindowMask(_) => {
                    // Window validity accesses no storage, so it reads no uninitialized element, never conflicts with a
                    // pending copy, and is not an unmasked access of a padded window.
                    let value = ValueId::new(region.id(), instruction.inputs()[0]);
                    let original = self.references.analysis().analysis().root_of(value).unwrap();
                    let root = bindings.get(&original).copied().unwrap_or(original);
                    self.states.get(&root).unwrap();
                }
                KernelOperation::Extension(_) => {
                    self.extension(region, instruction_id, bindings)?;
                }
            }
        }

        // Copies pending on entry cannot complete in this region, so only copies that it started can be reported.
        if let Some(&token) = self.pending_copies.keys().find(|token| !entering_copies.contains(token)) {
            return Err(KernelInitializationError::UnwaitedCopy { token });
        }

        Ok(())
    }

    /// Resolves `value` through any enclosing condition or loop-invariant input bindings to its origin [`ValueId`].
    #[inline]
    fn resolve_value(&self, value: ValueId) -> ValueId {
        self.value_bindings.get(&value).copied().unwrap_or(value)
    }

    /// Resolves only this particular region attachment, keeping shared regions' callers independent.
    fn bindings(
        &self,
        instruction_id: InstructionId,
        region_index: usize,
        parent: &BTreeMap<ReferenceRoot, ReferenceRoot>,
    ) -> BTreeMap<ReferenceRoot, ReferenceRoot> {
        self.references
            .analysis()
            .analysis()
            .region_input_bindings()
            .iter()
            .filter(|binding| binding.instruction() == instruction_id && binding.region_index() == region_index)
            .map(|binding| {
                let local = self.references.analysis().analysis().root_of(binding.input()).unwrap();
                (local, parent.get(&binding.root()).copied().unwrap_or(binding.root()))
            })
            .collect()
    }

    /// Resolves a reference input to its canonical allocation and the root coordinate slice axes that its path selects,
    /// which are [`None`] when the path has a dynamic or otherwise unsupported transform. Such a selection may select
    /// any element of its root.
    fn selection(
        &self,
        instruction_id: InstructionId,
        input_index: usize,
        value: ValueId,
        bindings: &BTreeMap<ReferenceRoot, ReferenceRoot>,
    ) -> (ReferenceRoot, Option<Vec<ArraySliceAxis>>) {
        let original = self.references.analysis().analysis().root_of(value).unwrap();
        let root = bindings.get(&original).copied().unwrap_or(original);
        self.states.get(&root).unwrap();
        let axes = self
            .references
            .path(instruction_id, input_index)
            .unwrap()
            .root_slice_axes(self.addressings[&root].r#type());
        (root, axes)
    }

    /// Returns the root coordinate slice axes that select every element of `root`, which stand in for a selection that
    /// is not statically known.
    fn whole(&self, root: ReferenceRoot) -> Vec<ArraySliceAxis> {
        // Every recorded root type is addressable, so its shape is static.
        self.addressings[&root]
            .r#type()
            .static_shape()
            .unwrap()
            .dimensions()
            .iter()
            .map(|&extent| ArraySliceAxis::new(0, extent, 1))
            .collect()
    }

    /// Rejects asynchronous reservations of one instruction whose views of the same root overlap unless both are reads.
    fn validate_disjoint_reservations(
        &self,
        instruction_id: InstructionId,
        reservations: &[(ReferenceRoot, Option<Vec<ArraySliceAxis>>, ReferenceAccessMode)],
    ) -> Result<(), KernelInitializationError> {
        for (first_index, (first_root, first_axes, first_mode)) in reservations.iter().enumerate() {
            for (second_root, second_axes, second_mode) in &reservations[first_index + 1..] {
                if first_root != second_root
                    || (*first_mode == ReferenceAccessMode::Read && *second_mode == ReferenceAccessMode::Read)
                {
                    continue;
                }
                // A selection that is not statically known may select any element, so it overlaps every non-empty
                // selection of the same root.
                let first_path =
                    ArrayReferenceTransformPath::<ValueId>::root().with_transform(ArrayReferenceTransform::Slice {
                        axes: first_axes.clone().unwrap_or_else(|| self.whole(*first_root)),
                    });
                let second_path =
                    ArrayReferenceTransformPath::<ValueId>::root().with_transform(ArrayReferenceTransform::Slice {
                        axes: second_axes.clone().unwrap_or_else(|| self.whole(*second_root)),
                    });
                let r#type = ArrayIrType::Reference(ReferenceType::new(self.addressings[first_root].r#type().clone()));
                if first_path.overlap(&second_path, &r#type) != ReferenceViewOverlap::Disjoint {
                    return Err(KernelInitializationError::OverlappingCopy { instruction: instruction_id });
                }
            }
        }
        Ok(())
    }

    /// Rejects ending `root` while a pending copy reserves any view of it, including an empty one, because the wait of
    /// that copy publishes its writes into the root.
    fn validate_unreserved(
        &self,
        root: ReferenceRoot,
        instruction_id: InstructionId,
    ) -> Result<(), KernelInitializationError> {
        if let Some((&token, _)) = self
            .pending_copies
            .iter()
            .find(|(_, pending)| pending.accesses.iter().any(|(reserved, _, _)| *reserved == root))
        {
            return Err(KernelInitializationError::PendingCopyAccess { instruction: instruction_id, token });
        }
        Ok(())
    }

    /// Rejects accesses to pending destinations and mutations of pending sources, including through masked views. A
    /// reservation whose selection is not statically known reserves its whole root.
    fn validate_reservations(
        &self,
        root: ReferenceRoot,
        range: &Range<usize>,
        mode: ReferenceAccessMode,
        instruction_id: InstructionId,
    ) -> Result<(), KernelInitializationError> {
        let addressing = &self.addressings[&root];
        for (&token, copy) in &self.pending_copies {
            for (reserved_root, axes, reserved_mode) in &copy.accesses {
                let conflicts = *reserved_mode != ReferenceAccessMode::Read || mode != ReferenceAccessMode::Read;
                if *reserved_root == root && conflicts {
                    let axes = axes.clone().unwrap_or_else(|| self.whole(root));
                    if logical_element_ranges(addressing, &axes)?
                        .any(|reserved| range.start < reserved.end && reserved.start < range.end)
                    {
                        return Err(KernelInitializationError::PendingCopyAccess {
                            instruction: instruction_id,
                            token,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Resolves `mask` in `region`, including values forwarded across enclosing conditions and loop-invariant carries,
    /// to its logical boolean representation when it is statically constructed from boolean constants, `zero`, `one`,
    /// scalar `broadcast`, and logical `not` operations.
    fn known_boolean_mask<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        mask: AtomId,
    ) -> Result<Option<KnownBooleanMask>, KernelInitializationError> {
        let resolved = self.resolve_value(ValueId::new(region.id(), mask));
        let target_region = region.with_id(resolved.region()).unwrap();
        let atom = resolved.atom();
        if let Atom::Constant(ArrayIrValue::Array(array)) = &target_region.atoms()[atom.index()] {
            return if array.r#type().data_type() == DataType::Boolean {
                Ok(Some(KnownBooleanMask::Elements(array.elements::<bool>()?)))
            } else {
                Ok(None)
            };
        }

        let Some(instruction) = target_region.instructions().iter().find(|instruction| instruction.outputs() == [atom])
        else {
            return Ok(None);
        };
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
            return Ok(None);
        };
        match operation {
            ArrayOperation::Zero(zero) if zero.r#type().data_type() == DataType::Boolean => {
                ArrayAddressing::new(zero.r#type().clone())?;
                Ok(Some(KnownBooleanMask::Uniform(false)))
            }
            ArrayOperation::One(one) if one.r#type().data_type() == DataType::Boolean => {
                ArrayAddressing::new(one.r#type().clone())?;
                Ok(Some(KnownBooleanMask::Uniform(true)))
            }
            ArrayOperation::Constant(constant) if constant.value().r#type().data_type() == DataType::Boolean => {
                Ok(Some(KnownBooleanMask::Elements(constant.value().elements::<bool>()?)))
            }
            ArrayOperation::Not(_) => {
                let [input] = *instruction.inputs() else {
                    return Ok(None);
                };
                Ok(self.known_boolean_mask(target_region, input)?.map(|mask| match mask {
                    KnownBooleanMask::Uniform(value) => KnownBooleanMask::Uniform(!value),
                    KnownBooleanMask::Elements(elements) => {
                        KnownBooleanMask::Elements(elements.into_iter().map(|value| !value).collect())
                    }
                }))
            }
            ArrayOperation::Broadcast(broadcast) if broadcast.output_type().data_type() == DataType::Boolean => {
                let [input] = *instruction.inputs() else {
                    return Ok(None);
                };
                let is_scalar = matches!(
                    target_region.atoms()[input.index()].r#type().as_ref(),
                    ArrayIrType::Array(r#type) if r#type.rank() == 0 && r#type.data_type() == DataType::Boolean,
                );
                if !is_scalar {
                    return Ok(None);
                }
                let Some(mask) = self.known_boolean_mask(target_region, input)? else {
                    return Ok(None);
                };
                let scalar = match mask {
                    KnownBooleanMask::Uniform(scalar) => scalar,
                    KnownBooleanMask::Elements(elements) => {
                        let [scalar] = elements.as_slice() else {
                            return Ok(None);
                        };
                        *scalar
                    }
                };
                ArrayAddressing::new(broadcast.output_type().clone())?;
                Ok(Some(KnownBooleanMask::Uniform(scalar)))
            }
            _ => Ok(None),
        }
    }

    /// Returns the value of `predicate` when it resolves, including through forwarded region inputs and logical `not`,
    /// to a dimension comparison between a grid coordinate that is zero in this analysis case and a dimension constant,
    /// and [`None`] for every other predicate.
    fn known_predicate<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        predicate: AtomId,
    ) -> Option<bool> {
        let resolved = self.resolve_value(ValueId::new(region.id(), predicate));
        let target_region = region.with_id(resolved.region()).unwrap();
        let instruction =
            target_region.instructions().iter().find(|instruction| instruction.outputs() == [resolved.atom()])?;

        match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Not(_))) => {
                let [input] = *instruction.inputs() else {
                    return None;
                };
                self.known_predicate(target_region, input).map(|value| !value)
            }
            KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                let [left, right] = *instruction.inputs() else {
                    return None;
                };
                let zero = |atom: AtomId| {
                    self.zero_coordinates.contains(&self.resolve_value(ValueId::new(target_region.id(), atom)))
                };
                let constant = |atom: AtomId| {
                    let resolved = self.resolve_value(ValueId::new(target_region.id(), atom));
                    let constant_region = region.with_id(resolved.region()).unwrap();
                    if let Atom::Constant(ArrayIrValue::Dimension(value)) =
                        &constant_region.atoms()[resolved.atom().index()]
                    {
                        return Some(value.extent());
                    }
                    let producer = constant_region
                        .instructions()
                        .iter()
                        .find(|instruction| instruction.outputs() == [resolved.atom()])?;
                    match producer.operation() {
                        KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Constant(
                            constant,
                        ))) => Some(constant.value().extent()),
                        _ => None,
                    }
                };
                let (left, right) = if zero(left) {
                    (0, constant(right)?)
                } else if zero(right) {
                    (constant(left)?, 0)
                } else {
                    return None;
                };
                Some(match operation.direction() {
                    ComparisonDirection::Equal => left == right,
                    ComparisonDirection::NotEqual => left != right,
                    ComparisonDirection::LessThan => left < right,
                    ComparisonDirection::LessThanOrEqual => left <= right,
                    ComparisonDirection::GreaterThan => left > right,
                    ComparisonDirection::GreaterThanOrEqual => left >= right,
                })
            }
            _ => None,
        }
    }

    /// Returns whether the instruction at `instruction_id` is a
    /// [`MaskedStoreOperation`](crate::memory::MaskedStoreOperation) or a dead
    /// [`MaskedSwapOperation`](crate::memory::MaskedSwapOperation) lowered to a store whose runtime `mask` provably
    /// selects every element of its statically known selection `axes` of `root`, except for padding elements that are
    /// never published. Only two forms qualify.
    ///
    ///   - The mask resolves to the output of a [`WindowMaskOperation`](crate::memory::WindowMaskOperation) applied
    ///     earlier in the same or an enclosing region to the very reference value and transforms that the store writes
    ///     through.
    ///   - An earlier masked pure write of the same region writes the same selection of the same root under the
    ///     complement of the mask (i.e., one of the two masks resolves to the output of a logical `not` whose input
    ///     resolves to the other mask).
    ///
    /// Masks that merely derive from these forms through other operations, the validity of another reference or view,
    /// and halves in different regions never qualify.
    fn writes_whole_selection<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_id: InstructionId,
        mask: AtomId,
        root: ReferenceRoot,
        axes: &[ArraySliceAxis],
        bindings: &BTreeMap<ReferenceRoot, ReferenceRoot>,
    ) -> bool {
        let store = &region.instructions()[instruction_id.index()];
        let (store_transforms, store_bindings) = match store.operation() {
            KernelOperation::MaskedStore(operation) => (operation.transforms(), &store.inputs()[3..]),
            KernelOperation::MaskedSwap(operation)
                if self.references.swap_lowering(instruction_id) == Some(KernelSwapLowering::Store) =>
            {
                (operation.transforms(), &store.inputs()[4..])
            }
            _ => return false,
        };

        let producer_of = |value: ValueId| {
            let value_region = region.with_id(value.region()).unwrap();
            let instructions = if value.region() == region.id() {
                &value_region.instructions()[..instruction_id.index()]
            } else {
                value_region.instructions()
            };
            instructions
                .iter()
                .find(|instruction| instruction.outputs().contains(&value.atom()))
                .map(|instruction| (value_region, instruction))
        };

        // A store under the validity mask of the reference view that it writes through writes every valid element of
        // that selection, and the elements that it leaves unwritten are padding of a masked parameter window, which is
        // never published. A later unmasked read of that padding is still rejected by the launch check of unmasked
        // accesses, and a later masked read has its mask intersected with the window validity by the interpreter and by
        // every compiler adapter, so crediting the whole selection never lets a body observe an unwritten element.
        let resolved_mask = self.resolve_value(ValueId::new(region.id(), mask));
        let resolved_store_reference = self.resolve_value(ValueId::new(region.id(), store.inputs()[0]));
        if producer_of(resolved_mask).is_some_and(|(mask_region, instruction)| {
            matches!(
                instruction.operation(),
                KernelOperation::WindowMask(window_mask) if window_mask.transforms() == store_transforms,
            ) && self.resolve_value(ValueId::new(mask_region.id(), instruction.inputs()[0])) == resolved_store_reference
                && instruction.inputs()[1..].len() == store_bindings.len()
                && instruction.inputs()[1..].iter().zip(store_bindings).all(|(&left, &right)| {
                    self.resolve_value(ValueId::new(mask_region.id(), left))
                        == self.resolve_value(ValueId::new(region.id(), right))
                })
        }) {
            return true;
        }

        // Two stores under the masks `m` and `not(m)` together write every element of their common selection, because
        // the masked operations require both masks to have exactly the selected referent shape, `m` is one immutable
        // value, and every element is selected by exactly one of the two masks. Equal root slice axes select the same
        // elements in the same row-major order, since the masks force equal view shapes and the canonical transforms
        // only select ranges and remove unit axes. Both halves are instructions of this region, so both execute in
        // every invocation of it before the later one is credited, and no half can pair with a half in a nested or
        // enclosing region. The pairing is recomputed from the instruction list and bindings of the current
        // invocation, so a region that is analyzed more than once (e.g., a shared branch) carries no pending half from
        // one analysis into another.
        let negates = |negation: ValueId, value: ValueId| {
            producer_of(negation).is_some_and(|(producer_region, instruction)| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Not(_))),
                ) && self.resolve_value(ValueId::new(producer_region.id(), instruction.inputs()[0])) == value
            })
        };

        let earlier = &region.instructions()[..instruction_id.index()];
        earlier.iter().enumerate().any(|(index, instruction)| {
            let earlier_id = InstructionId::new(region.id(), index);
            let is_masked_write = matches!(instruction.operation(), KernelOperation::MaskedStore(_))
                || (matches!(instruction.operation(), KernelOperation::MaskedSwap(_))
                    && self.references.swap_lowering(earlier_id) == Some(KernelSwapLowering::Store));
            if !is_masked_write {
                return false;
            }
            let other = self.resolve_value(ValueId::new(region.id(), instruction.inputs()[2]));
            if !negates(resolved_mask, other) && !negates(other, resolved_mask) {
                return false;
            }
            let value = ValueId::new(region.id(), instruction.inputs()[0]);
            let original = self.references.analysis().analysis().root_of(value).unwrap();
            bindings.get(&original).copied().unwrap_or(original) == root
                && self
                    .references
                    .path(earlier_id, 0)
                    .and_then(|path| path.root_slice_axes(self.addressings[&root].r#type()))
                    .is_some_and(|other_axes| other_axes == axes)
        })
    }

    /// Applies extension timing to canonical reference effects without redefining access windows. The structural
    /// declarations of the extension were validated once by [`validate_structure`] before any analysis case.
    fn extension<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_id: InstructionId,
        bindings: &BTreeMap<ReferenceRoot, ReferenceRoot>,
    ) -> Result<(), KernelInitializationError> {
        let instruction = &region.instructions()[instruction_id.index()];
        let (semantics, accesses) = &self.extensions[&instruction_id];
        match *semantics {
            KernelExtensionMemorySemantics::Synchronous => {
                self.accesses(region, instruction_id, bindings, None, false)?;
            }
            KernelExtensionMemorySemantics::Allocation { output_index }
            | KernelExtensionMemorySemantics::Asynchronous { completion_output_index: output_index, .. } => {
                let r#type = region.atoms()[instruction.outputs()[output_index].index()].r#type();
                let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };
                let root = ReferenceRoot::Allocation { instruction: instruction_id, output_index };
                if let KernelExtensionMemorySemantics::Asynchronous { protocol, .. } = *semantics {
                    let reservations = accesses
                        .iter()
                        .map(|(input, mode)| {
                            let (root, axes) = self.selection(
                                instruction_id,
                                *input,
                                ValueId::new(region.id(), instruction.inputs()[*input]),
                                bindings,
                            );
                            (root, axes, *mode)
                        })
                        .collect::<Vec<_>>();
                    self.validate_disjoint_reservations(instruction_id, &reservations)?;
                    self.accesses(region, instruction_id, bindings, None, true)?;
                    self.pending_copies.insert(
                        root,
                        PendingCopy { accesses: reservations, protocol: Some(protocol), committed: false },
                    );
                }
                self.addressings.insert(root, ArrayAddressing::new(reference.referent().clone())?);
                self.states.insert(root, Vec::new());
            }
            KernelExtensionMemorySemantics::Commit { completion_input_index: input_index, protocol }
            | KernelExtensionMemorySemantics::Wait { completion_input_index: input_index, protocol } => {
                let commit = matches!(semantics, KernelExtensionMemorySemantics::Commit { .. });
                let value = ValueId::new(region.id(), instruction.inputs()[input_index]);
                let (root, _) = self.selection(instruction_id, input_index, value, bindings);
                self.complete(instruction_id, value, root, Some(protocol), commit)?;
            }
            KernelExtensionMemorySemantics::Release { input_index } => {
                let value = ValueId::new(region.id(), instruction.inputs()[input_index]);
                let (root, _) = self.selection(instruction_id, input_index, value, bindings);
                if matches!(self.addressings[&root].r#type().data_type(), DataType::Token | DataType::Zero) {
                    return Err(KernelInitializationError::InvalidExtension {
                        instruction: instruction_id,
                        message: "release requires a physical non-token allocation".to_owned(),
                    });
                }
                self.validate_unreserved(root, instruction_id)?;
                self.states.remove(&root);
            }
        }
        Ok(())
    }

    /// Applies a commit when `commit` is set, or otherwise a wait that follows `protocol` (i.e., [`None`] for the
    /// portable wait), to the pending copy of `token` named by the completion input `value` of instruction
    /// `instruction_id`. Both must follow the protocol of the producer, which is checked before anything changes. A
    /// commit only records that it observed the token. A wait retires the token and its reservations and publishes the
    /// deferred writes of the copy, where a write whose selection is not statically known may select any element, so
    /// it establishes no coverage.
    fn complete(
        &mut self,
        instruction_id: InstructionId,
        value: ValueId,
        token: ReferenceRoot,
        protocol: Option<KernelExtensionCompletionProtocol>,
        commit: bool,
    ) -> Result<(), KernelInitializationError> {
        let pending =
            self.pending_copies.get_mut(&token).ok_or(KernelInitializationError::InvalidCopyToken { value })?;
        if !is_completion_compatible(pending.protocol, pending.committed, protocol, commit) {
            return Err(KernelInitializationError::IncompatibleCompletion { instruction: instruction_id, token });
        }
        if commit {
            pending.committed = true;
            return Ok(());
        }

        let pending = self.pending_copies.remove(&token).unwrap();
        self.states.remove(&token);
        for (root, axes, mode) in pending.accesses {
            if mode == ReferenceAccessMode::Read {
                continue;
            }
            let Some(axes) = axes else {
                continue;
            };
            let addressing = &self.addressings[&root];
            // Consuming a reserved root is rejected while the copy is pending, so the root is still available here.
            let state = self.states.get_mut(&root).unwrap();
            for range in logical_element_ranges(addressing, &axes)? {
                insert(state, range);
            }
        }

        Ok(())
    }

    /// Checks selected reads and records definite writes using the operation's optional mask input. Unknown
    /// masks require the complete selected view for reads and establish no definite write coverage, except for the two
    /// provably complete masked stores that [`Self::writes_whole_selection`] recognizes. Selections that are not
    /// statically known require the complete root for reads and establish no write coverage.
    ///
    /// Every read of the instruction is checked against the coverage that enters it, and its definite writes are
    /// published together only after all of its accesses are checked. An instruction may perform its accesses in any
    /// order (e.g., an extension that copies a reference into itself may write its destination before it reads its
    /// source), so a write of one access never initializes an element for another access of the same instruction.
    fn accesses<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_id: InstructionId,
        bindings: &BTreeMap<ReferenceRoot, ReferenceRoot>,
        mask: Option<AtomId>,
        deferred: bool,
    ) -> Result<(), KernelInitializationError> {
        let known_mask = mask.map(|mask| self.known_boolean_mask(region, mask)).transpose()?.flatten();
        let instruction = &region.instructions()[instruction_id.index()];
        let mut writes = Vec::new();
        let mut consumed_roots = Vec::new();

        for access in self
            .references
            .analysis()
            .analysis()
            .access_modes()
            .iter()
            .filter(|access| access.instruction() == instruction_id)
        {
            let value = ValueId::new(region.id(), instruction.inputs()[access.input_index()]);
            let (root, selection) = self.selection(instruction_id, access.input_index(), value, bindings);
            if access.mode().is_consuming() {
                self.validate_unreserved(root, instruction_id)?;
                consumed_roots.push(root);
            }

            let writes_only = access.mode() == ReferenceAccessMode::Write
                || (access.input_index() == 0
                    && self.references.swap_lowering(instruction_id) == Some(KernelSwapLowering::Store));
            let Some(axes) = selection else {
                // The selection is not statically known, so the access may select any element of its root, and a
                // mask cannot be related to root elements. Treating the access as one of the whole root is sound
                // because a read is admitted only when every element of the root is initialized, a write establishes
                // no coverage, and both the pending copy reservations and the masked window check of the launch see
                // the whole root.
                if self.check_reads && mask.is_none() && !writes_only {
                    let whole = self.whole(root);
                    self.unmasked_accesses.push((root, instruction.operation().name(), whole));
                }
                let count = self.addressings[&root].element_count();
                if count != 0 {
                    self.validate_reservations(root, &(0..count), access.mode(), instruction_id)?;
                }
                if self.check_reads && !writes_only && !contains(&self.states[&root], &(0..count)) {
                    return Err(KernelInitializationError::UnknownSelection {
                        instruction: instruction_id,
                        input_index: access.input_index(),
                    });
                }
                continue;
            };
            if self.check_reads && mask.is_none() && !writes_only {
                self.unmasked_accesses.push((root, instruction.operation().name(), axes.clone()));
            }

            let complete = mask.is_some_and(|mask| {
                known_mask.is_none() && self.writes_whole_selection(region, instruction_id, mask, root, &axes, bindings)
            });
            let establishes_write = writes_only && (mask.is_none() || known_mask.is_some() || complete) && !deferred;
            let addressing = &self.addressings[&root];
            let mut mask_offset = 0;
            for range in logical_element_ranges(addressing, &axes)? {
                let selected = match &known_mask {
                    None | Some(KnownBooleanMask::Uniform(true)) => vec![range],
                    Some(KnownBooleanMask::Uniform(false)) => Vec::new(),
                    Some(KnownBooleanMask::Elements(mask)) => {
                        let end = mask_offset + range.len();
                        let selected = masked_ranges(range, &mask[mask_offset..end]);
                        mask_offset = end;
                        selected
                    }
                };
                for range in selected {
                    self.validate_reservations(root, &range, access.mode(), instruction_id)?;
                    if self.check_reads && !writes_only && !contains(&self.states[&root], &range) {
                        return Err(KernelInitializationError::UninitializedRead { instruction: instruction_id, root });
                    }
                    if establishes_write {
                        writes.push((root, range));
                    }
                }
            }
        }

        for (root, range) in writes {
            insert(self.states.get_mut(&root).unwrap(), range);
        }
        for root in consumed_roots {
            self.states.remove(&root);
        }

        Ok(())
    }
}

/// Statically known boolean mask values, keeping uniform masks compact without materializing one boolean per element.
enum KnownBooleanMask {
    /// Every element of the mask has the same boolean value.
    Uniform(bool),

    /// Explicit per-element boolean values in logical row-major order.
    Elements(Vec<bool>),
}

/// Canonical accesses reserved until a completion token is consumed.
struct PendingCopy {
    /// Root, root coordinate slice axes, and declared access mode for each outstanding access. Slice axes are [`None`]
    /// for a selection that is not statically known, which reserves its whole root.
    accesses: Vec<(ReferenceRoot, Option<Vec<ArraySliceAxis>>, ReferenceAccessMode)>,

    /// Completion protocol of the producer, which is [`None`] for a portable async copy.
    protocol: Option<KernelExtensionCompletionProtocol>,

    /// Whether a commit has observed the token.
    committed: bool,
}

/// [`Iterator`] over the maximal contiguous flat row-major element index ranges selected by one array slice,
/// independent of the array's physical storage [`Layout`](ryft_core::Layout).
struct LogicalElementRanges<'o> {
    /// Outer slice axes whose selected coordinates are enumerated in row-major order.
    axes: &'o [ArraySliceAxis],

    /// Flat row-major element strides of the underlying array for each axis in `axes`.
    outer_strides: Vec<usize>,

    /// Current coordinate index within `0..axes[axis].size()` for each outer axis.
    coordinates: Vec<usize>,

    /// Flat logical element offset of the coalesced inner suffix relative to each outer coordinate offset.
    inner_base: usize,

    /// Number of contiguous flat logical elements in the coalesced inner suffix for each outer coordinate.
    contiguous_count: usize,

    /// First non-coalesced range already computed while coalescing the previous output range.
    pending: Option<Range<usize>>,

    /// Whether every outer multi-index coordinate has already been visited by [`Self::next_block`].
    exhausted: bool,
}

impl LogicalElementRanges<'_> {
    /// Advances the outer multi-index by one step in row-major order and returns its contiguous inner element range.
    fn next_block(&mut self) -> Option<Range<usize>> {
        if self.exhausted {
            return None;
        }
        let mut outer_offset = 0;
        for ((axis, &stride), &position) in self.axes.iter().zip(&self.outer_strides).zip(&self.coordinates) {
            outer_offset += (axis.start() + position * axis.stride()) * stride;
        }
        let start = outer_offset + self.inner_base;
        let range = start..start + self.contiguous_count;

        for axis in (0..self.axes.len()).rev() {
            self.coordinates[axis] += 1;
            if self.coordinates[axis] < self.axes[axis].size() {
                return Some(range);
            }
            self.coordinates[axis] = 0;
        }
        self.exhausted = true;
        Some(range)
    }
}

impl Iterator for LogicalElementRanges<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut range = self.pending.take().or_else(|| self.next_block())?;
        while let Some(next) = self.next_block() {
            if next.start == range.end {
                range.end = next.end;
            } else {
                self.pending = Some(next);
                break;
            }
        }
        Some(range)
    }
}

/// Validates the structural operation, loop bound, extension, and completion protocol invariants within each unique
/// region in `region` and its attached regions. These invariants do not depend on the grid point or on which
/// instructions an analysis case reaches, so they are validated once, including for an empty launch and inside a branch
/// that no analysis case takes. A region that is attached in several places is also validated once.
fn validate_structure<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    references: &KernelReferenceSummary,
) -> Result<
    BTreeMap<InstructionId, (KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>)>,
    KernelInitializationError,
> {
    /// Collects reachable regions in pre-order and validates supported operations, loop bounds, and extension
    /// declarations once per instruction before entering attached regions.
    fn visit<Extension: KernelExtension>(
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        visited: &mut BTreeSet<RegionId>,
        ordered_regions: &mut Vec<RegionId>,
        extensions: &mut BTreeMap<InstructionId, (KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>)>,
    ) -> Result<(), KernelInitializationError> {
        ordered_regions.push(region.id());
        for (index, instruction) in region.instructions().iter().enumerate() {
            let instruction_id = InstructionId::new(region.id(), index);
            match instruction.operation() {
                KernelOperation::Portable(portable)
                    if is_unsupported_portable_operation(portable)
                        || (!instruction.regions().is_empty()
                            && !matches!(portable, ArrayIrOperation::Condition(_) | ArrayIrOperation::While(_))) =>
                {
                    return Err(KernelInitializationError::UnsupportedOperation {
                        operation: instruction.operation().name(),
                        instruction: instruction_id,
                    });
                }
                KernelOperation::Portable(ArrayIrOperation::While(operation))
                    if operation.iteration_bound().is_none() =>
                {
                    return Err(KernelInitializationError::UnboundedLoop { instruction: instruction_id });
                }
                KernelOperation::Call(_) => {
                    return Err(KernelInitializationError::UnsupportedOperation {
                        operation: instruction.operation().name(),
                        instruction: instruction_id,
                    });
                }
                KernelOperation::Extension(operation) => {
                    let declaration = validate_extension_declarations(region, instruction_id, operation)?;
                    extensions.insert(instruction_id, declaration);
                }
                _ => {}
            }
            for &nested in instruction.regions() {
                if visited.insert(nested) {
                    visit(region.with_id(nested).unwrap(), visited, ordered_regions, extensions)?;
                }
            }
        }
        Ok(())
    }

    let mut ordered_regions = Vec::new();
    let mut extensions = BTreeMap::new();
    visit(region, &mut BTreeSet::from([region.id()]), &mut ordered_regions, &mut extensions)?;

    for region_id in ordered_regions {
        let current = region.with_id(region_id).unwrap();
        let mut states = BTreeMap::new();
        let mut addressings = BTreeMap::new();
        let mut bindings = BTreeMap::new();
        for (input_index, &input) in current.input_ids().iter().enumerate() {
            let r#type = current.atoms()[input.index()].r#type();
            if let ArrayIrType::Reference(reference) = r#type.as_ref() {
                let root = ReferenceRoot::RegionInput { region: region_id, input_index };
                let addressing = ArrayAddressing::new(reference.referent().clone())?;
                let count = addressing.element_count();
                states.insert(root, if count == 0 { vec![] } else { vec![0..count] });
                addressings.insert(root, addressing);
                bindings.insert(root, root);
            }
        }

        let mut initialization =
            Initialization::new(references, &extensions, states, addressings, BTreeSet::new(), false, false);
        initialization.region(current, &bindings)?;
    }

    Ok(extensions)
}

/// Validates that the extension `operation` at instruction `instruction_id` of `region` has no attached regions, that
/// its [`KernelExtension::memory_semantics`] agree with its canonical reference effects, its reference output aliases,
/// and the types of its declared allocation, and that the completion input of a commit or a wait references a scalar
/// token with no transforms, failing with [`KernelInitializationError::InvalidCopyToken`] or
/// [`KernelInitializationError::InvalidExtension`] otherwise. Returns those semantics together with the operation's
/// declared accesses in declaration order.
fn validate_extension_declarations<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    instruction_id: InstructionId,
    operation: &Extension,
) -> Result<(KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>), KernelInitializationError> {
    let instruction = &region.instructions()[instruction_id.index()];
    let invalid = |message: &str| KernelInitializationError::InvalidExtension {
        instruction: instruction_id,
        message: message.to_owned(),
    };
    if !instruction.regions().is_empty() {
        return Err(invalid("nested extension regions are unsupported"));
    }

    let semantics = operation.memory_semantics().map_err(|error| invalid(&error.to_string()))?;
    let effects = operation.effects();
    let declarations = effects.reference_effects();
    let allocations = declarations
        .iter()
        .filter_map(|effect| match effect {
            ReferenceEffect::Allocate { output_index } => Some(*output_index),
            _ => None,
        })
        .collect::<Vec<_>>();
    let accesses = declarations
        .iter()
        .filter_map(|effect| match effect {
            ReferenceEffect::Access { input_index, mode } => Some((*input_index, *mode)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let aliases = (0..instruction.outputs().len())
        .any(|output_index| operation.reference_output_identity_input(output_index).is_some());

    let validate_completion_input = |input: AtomId| {
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        if region.atoms()[input.index()].r#type().as_ref() == &token {
            Ok(())
        } else {
            Err(KernelInitializationError::InvalidCopyToken { value: ValueId::new(region.id(), input) })
        }
    };

    match semantics {
        KernelExtensionMemorySemantics::Synchronous => {
            if !allocations.is_empty() || accesses.iter().any(|(_, mode)| *mode == ReferenceAccessMode::Consume) {
                return Err(invalid("synchronous operations cannot allocate or consume references"));
            }
            for (output_index, &output) in instruction.outputs().iter().enumerate() {
                let Some(input_index) = operation.reference_output_identity_input(output_index) else {
                    continue;
                };
                let Some(&input) = instruction.inputs().get(input_index) else {
                    return Err(invalid("synchronous reference aliases must pair reference inputs and outputs"));
                };
                let output_type = region.atoms()[output.index()].r#type();
                let input_type = region.atoms()[input.index()].r#type();
                let (ArrayIrType::Reference(output_reference), ArrayIrType::Reference(input_reference)) =
                    (output_type.as_ref(), input_type.as_ref())
                else {
                    return Err(invalid("synchronous reference aliases must pair reference inputs and outputs"));
                };
                if output_reference.referent().data_type() == DataType::Token
                    || input_reference.referent().data_type() == DataType::Token
                {
                    return Err(invalid("synchronous operations cannot alias token references"));
                }
                if output_reference.referent().data_type() == DataType::Zero
                    || input_reference.referent().data_type() == DataType::Zero
                {
                    return Err(invalid("synchronous extensions require physical non-token reference aliases"));
                }
                if output_reference.referent().shape() != input_reference.referent().shape() {
                    return Err(invalid("synchronous reference aliases must preserve the referent shape"));
                }
            }
        }
        KernelExtensionMemorySemantics::Allocation { output_index }
        | KernelExtensionMemorySemantics::Asynchronous { completion_output_index: output_index, .. } => {
            if allocations != [output_index] || aliases {
                return Err(invalid("classification requires exactly its declared allocation and no aliases"));
            }
            let asynchronous = matches!(semantics, KernelExtensionMemorySemantics::Asynchronous { .. });
            if (!asynchronous && !accesses.is_empty())
                || accesses.iter().any(|(_, mode)| *mode == ReferenceAccessMode::Consume)
            {
                return Err(invalid("allocation accesses do not match its initialization contract"));
            }
            let output = instruction.outputs()[output_index];
            let r#type = region.atoms()[output.index()].r#type();
            let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };
            let referent = reference.referent().clone();
            if asynchronous && referent != ArrayType::scalar(DataType::Token) {
                return Err(invalid("completion allocation must reference a scalar token"));
            }
            if !asynchronous && matches!(referent.data_type(), DataType::Token | DataType::Zero) {
                return Err(invalid("ordinary extension allocations require a physical non-token referent"));
            }
            ArrayAddressing::new(referent)?;
        }
        KernelExtensionMemorySemantics::Commit { completion_input_index: input_index, .. } => {
            if !allocations.is_empty() || accesses != [(input_index, ReferenceAccessMode::Read)] || aliases {
                return Err(invalid("commit must read exactly its declared completion reference"));
            }
            if operation
                .reference_access_descriptor(input_index)
                .is_none_or(|descriptor| !descriptor.transforms().is_empty())
            {
                return Err(invalid("commit completion access cannot apply reference transforms"));
            }
            validate_completion_input(instruction.inputs()[input_index])?;
        }
        KernelExtensionMemorySemantics::Wait { completion_input_index: input_index, .. }
        | KernelExtensionMemorySemantics::Release { input_index } => {
            if !allocations.is_empty() || accesses != [(input_index, ReferenceAccessMode::Consume)] || aliases {
                return Err(invalid("wait or release must consume exactly its declared reference"));
            }
            if matches!(semantics, KernelExtensionMemorySemantics::Wait { .. }) {
                validate_completion_input(instruction.inputs()[input_index])?;
            }
        }
    }

    Ok((semantics, accesses))
}

/// Returns whether `atom` in `region` always evaluates to `input` across every control flow path.
fn is_passthrough_atom<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    input: AtomId,
) -> bool {
    if atom == input {
        return true;
    }
    let Some(instruction) = region.instructions().iter().find(|instruction| instruction.outputs().contains(&atom))
    else {
        return false;
    };
    let output_index = instruction.outputs().iter().position(|&output| output == atom).unwrap();
    match instruction.operation() {
        KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
            // Every branch asks whether the same operands evaluate to `input`, so each answer is computed once. A chain
            // of conditions that forward a value would otherwise repeat the proof of each condition in every branch of
            // the next one, which takes time exponential in the length of the chain.
            let mut operands = vec![None; instruction.inputs().len() - 1];
            instruction.regions().iter().all(|&branch_id| {
                let branch = region.with_id(branch_id).unwrap();
                let branch_output = branch.output_ids()[output_index];
                branch.input_ids().iter().enumerate().any(|(branch_input_index, &branch_input)| {
                    is_passthrough_atom(branch, branch_output, branch_input)
                        && *operands[branch_input_index].get_or_insert_with(|| {
                            is_passthrough_atom(region, instruction.inputs()[1 + branch_input_index], input)
                        })
                })
            })
        }
        KernelOperation::Portable(ArrayIrOperation::While(_)) => {
            let body = region.with_id(instruction.regions()[1]).unwrap();
            is_passthrough_atom(region, instruction.inputs()[output_index], input)
                && is_passthrough_atom(body, body.output_ids()[output_index], body.input_ids()[output_index])
        }
        _ => false,
    }
}

/// Returns an [`Iterator`] over the maximal contiguous flat row-major element index ranges selected by `axes` in
/// `addressing`, independent of its physical storage [`Layout`](ryft_core::Layout).
fn logical_element_ranges<'o>(
    addressing: &ArrayAddressing,
    axes: &'o [ArraySliceAxis],
) -> Result<LogicalElementRanges<'o>, ProgramError> {
    if addressing.ranges(axes)?.element_count() == 0 {
        return Ok(LogicalElementRanges {
            axes: &[],
            outer_strides: Vec::new(),
            coordinates: Vec::new(),
            inner_base: 0,
            contiguous_count: 0,
            pending: None,
            exhausted: true,
        });
    }

    // `ArrayAddressing::new` guarantees that every dimension of `addressing` has a static extent and that the total
    // logical element count fits in `usize`.
    let dimensions = addressing.r#type().shape().dimensions();
    let mut split = axes.len();
    let mut row_stride = 1;
    let mut contiguous_count = 1;
    let mut inner_base = 0;

    while split > 0 {
        let Dimension::Static(extent) = dimensions[split - 1] else { unreachable!() };
        let axis = axes[split - 1];
        if axis.start() == 0 && axis.size() == extent && (extent == 1 || axis.stride() == 1) {
            split -= 1;
            row_stride *= extent;
            contiguous_count = row_stride;
        } else {
            break;
        }
    }

    if split > 0 && (axes[split - 1].size() == 1 || axes[split - 1].stride() == 1) {
        let Dimension::Static(extent) = dimensions[split - 1] else { unreachable!() };
        split -= 1;
        inner_base = axes[split].start() * row_stride;
        contiguous_count *= axes[split].size();
        row_stride *= extent;
    }

    while split > 0 && axes[split - 1].size() == 1 {
        let Dimension::Static(extent) = dimensions[split - 1] else { unreachable!() };
        split -= 1;
        inner_base += axes[split].start() * row_stride;
        row_stride *= extent;
    }

    let mut outer_strides = vec![0; split];
    for axis in (0..split).rev() {
        outer_strides[axis] = row_stride;
        let Dimension::Static(extent) = dimensions[axis] else { unreachable!() };
        row_stride *= extent;
    }

    Ok(LogicalElementRanges {
        axes: &axes[..split],
        outer_strides,
        coordinates: vec![0; split],
        inner_base,
        contiguous_count,
        pending: None,
        exhausted: false,
    })
}

/// Returns whether sorted, merged intervals contain every element of `selection`.
fn contains(intervals: &[Range<usize>], selection: &Range<usize>) -> bool {
    selection.is_empty() || intervals.iter().any(|range| range.start <= selection.start && range.end >= selection.end)
}

/// Adds one interval to sorted intervals that are separated by gaps and coalesces the intervals that it touches,
/// without storing one bit per element.
fn insert(intervals: &mut Vec<Range<usize>>, selection: Range<usize>) {
    if selection.is_empty() {
        return;
    }
    // The intervals are sorted and separated by gaps, so the ones that touch `selection` are contiguous.
    let first = intervals.partition_point(|range| range.end < selection.start);
    let last = intervals.partition_point(|range| range.start <= selection.end);
    if first == last {
        intervals.insert(first, selection);
    } else {
        let start = intervals[first].start.min(selection.start);
        let end = intervals[last - 1].end.max(selection.end);
        intervals.splice(first..last, [start..end]);
    }
}

/// Selects contiguous active runs from an interval of root elements using its corresponding logical mask entries.
fn masked_ranges(range: Range<usize>, mask: &[bool]) -> Vec<Range<usize>> {
    let mut selected = Vec::new();
    let mut start = None;
    for (index, &active) in mask.iter().enumerate() {
        if active {
            start.get_or_insert(range.start + index);
        } else if let Some(start) = start.take() {
            selected.push(start..range.start + index);
        }
    }
    if let Some(start) = start {
        selected.push(start..range.end);
    }
    selected
}

/// Retains only coverage proven by both branch states.
fn intersect_states(
    left: BTreeMap<ReferenceRoot, Vec<Range<usize>>>,
    right: &BTreeMap<ReferenceRoot, Vec<Range<usize>>>,
) -> BTreeMap<ReferenceRoot, Vec<Range<usize>>> {
    left.into_iter()
        .map(|(root, ranges)| {
            let mut intersection = Vec::new();
            for left in ranges {
                for right in right.get(&root).into_iter().flatten() {
                    insert(&mut intersection, left.start.max(right.start)..left.end.min(right.end));
                }
            }
            (root, intersection)
        })
        .collect()
}

/// Evaluates `mapping` against `array_shape` at the concrete grid `coordinates`.
fn evaluate_window(
    mapping: &BlockMapping,
    coordinates: &[usize],
    array_shape: &[usize],
) -> Result<BlockWindow, KernelInitializationError> {
    let inputs = mapping
        .program()
        .input_types()
        .into_owned()
        .into_iter()
        .zip(coordinates)
        .map(|(r#type, &coordinate)| {
            let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
            DimensionValue::new(r#type, coordinate).map_err(ProgramError::from)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(mapping.evaluate(&inputs, array_shape)?)
}

/// Returns the separable tiling axes of each parameter of `call` whose mapping is a separable tiling that uses every
/// grid axis at most once, and [`None`] for every other parameter.
fn separable_tiling_axes(call: &KernelCallOperation) -> Vec<Option<Vec<Option<usize>>>> {
    call.parameters()
        .iter()
        .map(|parameter| {
            let axes = parameter.mapping().tiling_axes()?;
            let mut used = BTreeSet::new();
            axes.iter().flatten().all(|axis| used.insert(*axis)).then_some(axes)
        })
        .collect()
}

/// Returns whether the windows of `declaration` are affine and can be qualified at the maximal grid point without
/// enumerating `call` over `extents`, given its full array `addressing` and whether the body performs non-atomic
/// mutations on `declaration`.
fn has_qualified_affine_windows(
    call: &KernelCallOperation,
    extents: &[usize],
    declaration: &KernelParameter,
    addressing: &ArrayAddressing,
    non_atomic_mutable: bool,
) -> bool {
    if declaration.access() == KernelParameterAccess::WriteOnly {
        return false;
    }
    let mapping = declaration.mapping();
    let Some(axes) = mapping.affine_axes() else {
        return false;
    };
    let empty = addressing.element_count() == 0 || mapping.block_shape().contains(&0);
    !non_atomic_mutable || empty || !has_unordered_windows(call, extents, &axes, mapping.block_shape())
}

/// Returns the carry axis of each parameter of `call` over a grid with the provided `extents`, given the
/// [`separable_tiling_axes`] of its parameters. A write-only parameter has one when exactly one grid axis with an
/// extent greater than 1 is unused by its separable tiling and that axis is sequential.
fn carry_axes(
    call: &KernelCallOperation,
    extents: &[usize],
    tiling_axes: &[Option<Vec<Option<usize>>>],
) -> Vec<Option<usize>> {
    call.parameters()
        .iter()
        .zip(tiling_axes)
        .map(|(declaration, axes)| {
            let axes = axes.as_ref().filter(|_| declaration.access() == KernelParameterAccess::WriteOnly)?;
            let [axis] = repeated_axes(extents, axes)[..] else {
                return None;
            };
            (call.grid().axes()[axis].execution() == GridExecution::Sequential).then_some(axis)
        })
        .collect()
}

/// Returns the number of first or later cases of a launch with `carried_axes` distinct carry axes, saturating when the
/// carry axes are too many to count their cases.
fn carry_case_count(carried_axes: usize) -> usize {
    u32::try_from(carried_axes).ok().and_then(|count| 1usize.checked_shl(count)).unwrap_or(usize::MAX)
}

/// Returns, in increasing order, the grid axes with an extent greater than 1 that the separable tiling `axes` of a
/// mapping leaves unused. Grid points that differ only along these axes select the same window.
fn repeated_axes(extents: &[usize], axes: &[Option<usize>]) -> Vec<usize> {
    extents
        .iter()
        .enumerate()
        .filter(|(axis, extent)| **extent > 1 && !axes.contains(&Some(*axis)))
        .map(|(axis, _)| axis)
        .collect()
}

/// Returns whether the affine windows of a mapping with the provided `axes` and `block_shape` may overlap across grid
/// points of `call` that run in no fixed order. That is the case when more than one grid axis is unseparated, or when
/// the only unseparated grid axis is parallel.
fn has_unordered_windows(
    call: &KernelCallOperation,
    extents: &[usize],
    axes: &[AffineWindowAxis],
    block_shape: &[usize],
) -> bool {
    let unseparated = unseparated_axes(extents, axes, block_shape);
    unseparated.len() > 1
        || unseparated
            .first()
            .is_some_and(|&axis| call.grid().axes()[axis].execution() == GridExecution::Parallel)
}

/// Returns, in increasing order, the grid axes with an extent greater than 1 that no block axis of `axes` separates by
/// advancing at least its logical block extent in `block_shape`.
fn unseparated_axes(extents: &[usize], axes: &[AffineWindowAxis], block_shape: &[usize]) -> Vec<usize> {
    extents
        .iter()
        .enumerate()
        .filter(|&(grid_axis, &extent)| {
            extent > 1
                && !axes
                    .iter()
                    .zip(block_shape)
                    .any(|(axis, &block_extent)| axis.input() == Some(grid_axis) && axis.stride() >= block_extent)
        })
        .map(|(grid_axis, _)| grid_axis)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::iter::once;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AXIS_INDEX_OPERATION_NAME, AddOperation, ArrayReferenceTransformIndex, AxisIndexOperation, BroadcastOperation,
        COMPOSITE_OPERATION_NAME, COMPOSITE_TRANSPOSE_OPERATION_NAME, CONSTRAIN_SHARDING_OPERATION_NAME, CallOperation,
        CollectiveOptions, CompareOperation, CompositeJvpRule, CompositeOperation, CompositeTransposeOperation,
        ConditionOperation, ConstantOperation, ConstrainShardingOperation, CustomRuleDefinition,
        CustomRuleRegistration, DimensionAddOperation, DimensionBounds, DimensionFromScalarOperation,
        DimensionMulOperation, DimensionType, DimensionVariable, EagerContext, EffectClasses, Effects, FlatProgram,
        Instruction, Layout, LiftedCustomRules, LinearCallOperation, LogicalMesh, MeshAxis, MeshAxisType, NotOperation,
        NothingSavable, OneOperation, PARALLEL_ALL_GATHER_OPERATION_NAME, PARALLEL_REDUCE_OPERATION_NAME,
        PLACE_OPERATION_NAME, ParallelAllGatherOperation, ParallelAllGatherOutputVariance, ParallelAllToAllOperation,
        ParallelBroadcastOperation, ParallelCastOperation, ParallelCastTarget, ParallelPermuteOperation,
        ParallelRaggedAllToAllOperation, ParallelReduceOperation, ParallelSumScatterOperation, ParallelVaryOperation,
        PlaceOperation, Placeholder, ProgramBuilder, REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
        REFERENCE_READ_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME,
        RESHARD_OPERATION_NAME, ReductionKind, ReferenceAccessDescriptor, ReferenceAccessOperation,
        ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceFreezeOperation,
        ReferenceNewOperation, ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation,
        RegionInterface, RegionRole, RegionSlot, RematerializeOperation, ReshardOperation, ResidualPolicyReference,
        SCAN_OPERATION_NAME, ScanOperation, ShardMapBoundary, ShardMapOperation, Sharding, StridedLayout, Tile,
        TileDimension, TiledLayout, TypeError, WhileOperation, ZeroOperation,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter};
    use crate::calls::KERNEL_CALL_OPERATION_NAME;
    use crate::grids::{Grid, GridAxis, GridError};
    use crate::indexing::{TILE_LOAD_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
    use crate::memory::{
        AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation,
        MaskedSwapOperation, ScratchOperation, WaitOperation, WindowMaskOperation,
    };
    use crate::operations::NoKernelExtension;
    use crate::operations::tests::TestExtension;
    use crate::validation::KernelValidationError;

    use super::*;

    /// Builds one static write-only vector parameter whose blocks advance by their logical size.
    fn call(extent: usize, block: usize, programs: usize) -> KernelCallOperation {
        let mut mapping = ProgramBuilder::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let coordinate = mapping.add_input(coordinate_type.clone().into());
        let size = DimensionValue::constant(block).unwrap();
        let constant = mapping.add_constant(ArrayIrValue::Dimension(size.clone()));
        let start = mapping
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, size.r#type().as_ref()).unwrap(),
                Vec::new(),
                vec![coordinate, constant],
                None,
            )
            .unwrap()[0];
        let mapping = BlockMapping::new(
            mapping.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![block],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(programs), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![extent]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Builds one masked static vector parameter with `access` whose blocks advance by `block`.
    fn masked_call(extent: usize, block: usize, programs: usize, access: KernelParameterAccess) -> KernelCallOperation {
        let base = call(block * programs, block, programs);
        let mapping =
            BlockMapping::new(base.parameters()[0].mapping().program().clone(), vec![block], BoundaryPolicy::Masked)
                .unwrap();
        KernelCallOperation::new(
            base.grid().clone(),
            vec![KernelParameter::new(ArrayType::new_static(DataType::I32, vec![extent]), access, mapping).unwrap()],
        )
        .unwrap()
    }

    /// Selects one repeated scalar parameter, optionally retaining pure mapping work to exercise bounded enumeration.
    fn repeated_call(executions: &[GridExecution], separable: bool) -> KernelCallOperation {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        for _ in executions {
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
            let coordinate = mapping.add_input(coordinate_type.clone().into());
            if !separable {
                let zero = DimensionValue::constant(0).unwrap();
                let zero_id = mapping.add_constant(ArrayIrValue::Dimension(zero.clone()));
                mapping
                    .add_instruction(
                        DimensionAddOperation::new(&coordinate_type, zero.r#type().as_ref()).unwrap(),
                        vec![],
                        vec![coordinate, zero_id],
                        None,
                    )
                    .unwrap();
            }
        }
        let mapping = BlockMapping::new(
            mapping.build(vec![], vec![Placeholder; executions.len()], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        KernelCallOperation::new(
            Grid::new(executions.iter().map(|&execution| GridAxis::new(Dimension::Static(2), execution)).collect())
                .unwrap(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, mapping)
                    .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Builds canonical scalar accesses in their declared order for grid ordering and atomic conflict tests.
    fn repeated_body(
        call: &KernelCallOperation,
        modes: &[ReferenceAccessMode],
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>> {
        build_body(call, |builder, inputs| {
            let reference = inputs[0];
            let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
            for mode in modes {
                let operation = match mode {
                    ReferenceAccessMode::Read => KernelOperation::from(ReferenceReadOperation::new()),
                    ReferenceAccessMode::Write => KernelOperation::from(ReferenceWriteOperation::new()),
                    ReferenceAccessMode::Accumulate => KernelOperation::from(ReferenceAddUpdateOperation::new()),
                    ReferenceAccessMode::AtomicAccumulate => {
                        KernelOperation::from(ReferenceAtomicAddUpdateOperation::new())
                    }
                    _ => panic!("unsupported repeated scalar fixture access"),
                };
                let arguments =
                    if *mode == ReferenceAccessMode::Read { vec![reference] } else { vec![reference, update] };
                builder.add_instruction(operation, vec![], arguments, None).unwrap();
            }
        })
    }

    /// Creates a constant of the block size matching the call's reference input.
    fn contents(call: &KernelCallOperation) -> ArrayIrValue<Array> {
        let size = call.parameters()[0].mapping().block_shape()[0];
        ArrayIrValue::Array(Array::new(ArrayType::new_static(DataType::I32, vec![size]), vec![0; size * 4]).unwrap())
    }

    /// Builds a body program whose inputs match `call.body_input_types()`.
    fn build_body<Extension: Operation<Type = ArrayIrType>>(
        call: &KernelCallOperation,
        build: impl FnOnce(&mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation<Extension>>, &[AtomId]),
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<Extension>>::new();
        let input_types = call.body_input_types();
        let inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        build(&mut builder, &inputs);
        builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap()
    }

    /// Stages a boolean vector mask of `size` elements driven by `coordinate == 0` so it varies across a non-unit grid.
    fn runtime_mask(
        builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>,
        coordinate: AtomId,
        size: usize,
    ) -> AtomId {
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let predicate = builder
            .add_instruction(
                ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                vec![],
                vec![coordinate, zero],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Broadcast(BroadcastOperation::new(
                    ArrayType::new_static(DataType::Boolean, vec![size]),
                    vec![],
                ))),
                vec![],
                vec![predicate],
                None,
            )
            .unwrap()[0]
    }

    /// Writes either the whole block, just its first element, or nothing.
    fn body(
        call: &KernelCallOperation,
        selection: Option<bool>,
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<NoKernelExtension>>> {
        build_body(call, |builder, inputs| {
            let reference = inputs[0];
            if let Some(partial) = selection {
                let transforms = if partial {
                    vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }]
                } else {
                    vec![]
                };
                let value = builder.add_constant(if partial {
                    ArrayIrValue::Array(Array::scalar(0i32).unwrap())
                } else {
                    contents(call)
                });
                builder
                    .add_instruction(
                        ReferenceWriteOperation::new().with_transforms(transforms),
                        vec![],
                        vec![reference, value],
                        None,
                    )
                    .unwrap();
            }
        })
    }

    /// Builds one pending copy with an optional intervening reference access and completion.
    fn copy_body(
        call: &KernelCallOperation,
        access: Option<(bool, bool)>,
        wait: bool,
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>> {
        build_body(call, |builder, inputs| {
            let output = inputs[0];
            let contents = builder.add_constant(contents(call));
            let source =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
            if let Some((source_access, write)) = access {
                let reference = if source_access { source } else { output };
                if write {
                    builder
                        .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, contents], None)
                        .unwrap();
                } else {
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
                }
            }
            if wait {
                builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            }
        })
    }

    /// Adds the synchronous `copy_into` test extension, which copies `source` into `destination` and takes its source
    /// as its first input, so that its canonical effects declare the read first, only when `source_first` is set. Each
    /// input pairs a reference with an optional start, which selects the two elements of a vector reference that begin
    /// at it, while [`None`] selects the whole reference.
    fn add_copy_into(
        builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation<TestExtension>>,
        source_first: bool,
        destination: (AtomId, Option<usize>),
        source: (AtomId, Option<usize>),
    ) {
        let transforms = |start: Option<usize>| {
            start
                .map(|start| ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(start, 2, 1)] })
                .into_iter()
                .collect()
        };
        let [first, second] = if source_first { [source, destination] } else { [destination, source] };
        let operation =
            TestExtension::CopyInto { source_first, transforms: [transforms(first.1), transforms(second.1)] };
        builder
            .add_instruction(KernelOperation::Extension(operation), vec![], vec![first.0, second.0], None)
            .unwrap();
    }

    /// Builds a write-only `i32[2, 2]` output whose row windows follow only the first grid axis and a read-only
    /// `i32[2, 2 * extent]` input whose windows follow the first and the last grid axis, where `extent` is the extent
    /// of the last axis. The first axis is parallel with extent 2 and `axes` describes the remaining axes.
    fn carried_call(axes: &[(usize, GridExecution)]) -> KernelCallOperation {
        let rank = axes.len() + 1;
        let extent = axes.last().unwrap().0;
        let mappings = [false, true].map(|input| {
            let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate_types = (0..rank)
                .map(|axis| {
                    DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap())
                })
                .collect::<Vec<_>>();
            let coordinates =
                coordinate_types.iter().map(|r#type| mapping.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let start = if input {
                let size = DimensionValue::constant(2).unwrap();
                let size_id = mapping.add_constant(ArrayIrValue::Dimension(size.clone()));
                mapping
                    .add_instruction(
                        DimensionMulOperation::new(&coordinate_types[rank - 1], size.r#type().as_ref()).unwrap(),
                        vec![],
                        vec![coordinates[rank - 1], size_id],
                        None,
                    )
                    .unwrap()[0]
            } else {
                mapping.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()))
            };
            BlockMapping::new(
                mapping.build(vec![coordinates[0], start], vec![Placeholder; rank], vec![Placeholder; 2]).unwrap(),
                vec![1, 2],
                BoundaryPolicy::InBounds,
            )
            .unwrap()
        });
        let [output, input] = mappings;
        let mut grid = vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)];
        grid.extend(axes.iter().map(|&(extent, execution)| GridAxis::new(Dimension::Static(extent), execution)));
        KernelCallOperation::new(
            Grid::new(grid).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2, 2]),
                    KernelParameterAccess::WriteOnly,
                    output,
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2, 2 * extent]),
                    KernelParameterAccess::ReadOnly,
                    input,
                )
                .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Writes zeros to the output window of [`carried_call`] when the last grid coordinate equals `first`, writing only
    /// its first element when `partial` is set, and then accumulates the input window into the output window.
    fn carried_body(
        call: &KernelCallOperation,
        first: usize,
        partial: bool,
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>> {
        let output_type = call.parameters()[0].body_type();
        let mut write = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = write.add_input(output_type.clone());
        let (transforms, zeros) = if partial {
            (
                vec![ArrayReferenceTransform::Index { axis: 1, index: ArrayReferenceTransformIndex::Static(0) }],
                Array::vector(vec![0i32]).unwrap(),
            )
        } else {
            (vec![], Array::new(ArrayType::new_static(DataType::I32, vec![1, 2]), vec![0; 8]).unwrap())
        };
        let zeros = write.add_constant(ArrayIrValue::Array(zeros));
        write
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(transforms),
                vec![],
                vec![reference, zeros],
                None,
            )
            .unwrap();
        let write = write
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut skip = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        skip.add_input(output_type);
        let skip = skip
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        build_body(call, |builder, inputs| {
            let output = inputs[0];
            let input = inputs[1];
            let first = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(first).unwrap()));
            let predicate = builder
                .add_instruction(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    vec![*inputs.last().unwrap(), first],
                    None,
                )
                .unwrap()[0];
            let write = builder.import_region(write.entry_region_ref());
            let skip = builder.import_region(skip.entry_region_ref());
            builder
                .add_instruction(
                    ArrayIrOperation::Condition(ConditionOperation::new()),
                    vec![write, skip],
                    vec![predicate, output],
                    None,
                )
                .unwrap();
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                .unwrap();
        })
    }

    #[test]
    fn test_kernel_initialization_error() {
        let region = RegionId::new(0);
        let instruction = InstructionId::new(region, 2);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 };
        let value = ValueId::new(region, AtomId::new(3));

        // Wrapped errors render their sources unchanged.
        let memory = KernelMemoryError::UnmaskedWindowAccess { operation: REFERENCE_READ_OPERATION_NAME };
        assert_eq!(KernelInitializationError::Memory(memory.clone()).to_string(), memory.to_string());
        let call = KernelError::Grid(GridError::ProgramCountOverflow);
        assert_eq!(KernelInitializationError::Call(call.clone()).to_string(), call.to_string());
        let program = ProgramError::MalformedProgram("malformed kernel body".to_owned());
        assert_eq!(KernelInitializationError::Program(program.clone()).to_string(), program.to_string());
        let mapping = BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 };
        assert_eq!(KernelInitializationError::Mapping(mapping.clone()).to_string(), mapping.to_string());

        let invalid_token = KernelInitializationError::InvalidCopyToken { value };
        let incomplete_output = KernelInitializationError::IncompleteOutput { parameter: 0 };
        assert_eq!(invalid_token, invalid_token.clone());
        assert_ne!(invalid_token, incomplete_output);
        let lookup = HashMap::from([(invalid_token.clone(), "token"), (incomplete_output.clone(), "output")]);
        assert_eq!(lookup.get(&invalid_token), Some(&"token"));
        assert_eq!(lookup.get(&incomplete_output), Some(&"output"));
        assert_eq!(lookup.get(&KernelInitializationError::IncompleteBody { parameter: 0 }), None);
        assert_eq!(format!("{invalid_token:?}"), format!("InvalidCopyToken {{ value: {value:?} }}"));
        assert_eq!(invalid_token.to_string(), "reference %3 in ^0 is not a pending async copy token from this region");
        assert_eq!(
            KernelInitializationError::InvalidCopyTokenAccess { instruction, token }.to_string(),
            format!(
                "kernel instruction ^0[2] accesses copy token allocation at ^0[1] output 0 without \
                 `{WAIT_OPERATION_NAME}`",
            ),
        );
        assert_eq!(
            KernelInitializationError::IncompatibleCompletion { instruction, token }.to_string(),
            "kernel instruction ^0[2] does not follow the completion protocol of pending copy allocation at ^0[1] \
            output 0",
        );
        assert_eq!(
            KernelInitializationError::PendingCopyAccess { instruction, token }.to_string(),
            "kernel instruction ^0[2] conflicts with pending copy allocation at ^0[1] output 0",
        );
        assert_eq!(
            KernelInitializationError::OverlappingCopy { instruction }.to_string(),
            "async copy at ^0[2] has overlapping source and destination views",
        );
        assert_eq!(
            KernelInitializationError::CrossRegionCopy { instruction }.to_string(),
            "pending async copies cannot cross the region boundary at ^0[2]",
        );
        assert_eq!(
            KernelInitializationError::UnwaitedCopy { token }.to_string(),
            "kernel region exits without waiting for async copy allocation at ^0[1] output 0",
        );
        assert_eq!(
            KernelInitializationError::UnboundedLoop { instruction }.to_string(),
            "kernel loop ^0[2] requires an iteration bound",
        );
        assert_eq!(
            KernelInitializationError::UnsupportedOperation { operation: SCAN_OPERATION_NAME, instruction }.to_string(),
            format!("kernel initialization does not support operation `{SCAN_OPERATION_NAME}` at ^0[2]"),
        );
        assert_eq!(
            KernelInitializationError::InvalidExtension {
                instruction,
                message: "nested extension regions are unsupported".to_owned(),
            }
            .to_string(),
            "invalid kernel extension memory contract at ^0[2]: nested extension regions are unsupported",
        );
        assert_eq!(
            KernelInitializationError::UnknownSelection { instruction, input_index: 1 }.to_string(),
            "kernel initialization cannot prove the selection of reference input 1 at ^0[2]",
        );
        assert_eq!(
            KernelInitializationError::UninitializedRead {
                instruction,
                root: ReferenceRoot::RegionInput { region, input_index: 0 },
            }
            .to_string(),
            "kernel instruction ^0[2] reads uninitialized elements of region ^0 input 0",
        );
        assert_eq!(
            KernelInitializationError::IncompleteBody { parameter: 1 }.to_string(),
            "kernel body does not definitely initialize write-only parameter 1",
        );
        assert_eq!(
            KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" }.to_string(),
            "kernel initialization cannot statically resolve the grid extents of the launch",
        );
        assert_eq!(
            KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }.to_string(),
            "kernel qualification requires 4 programs, exceeding the limit 3",
        );
        assert_eq!(
            KernelInitializationError::OverlappingWindows { parameter: 0 }.to_string(),
            "kernel parameter 0 has overlapping mutable windows",
        );
        assert_eq!(
            KernelInitializationError::IncompleteOutput { parameter: 0 }.to_string(),
            "kernel grid does not cover write-only parameter 0",
        );
    }

    #[test]
    fn test_validate_kernel_initialization() {
        let call = call(8, 2, 4);
        let body = body(&call, Some(false));
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));

        // Boundary and reference contract failures from `call.validate_body` propagate as `Call`.
        let read_only = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        let disallowed = build_body::<NoKernelExtension>(&read_only, |builder, inputs| {
            let zero = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], zero], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(disallowed.entry_region_ref(), &read_only, 64),
            Err(KernelInitializationError::Call(KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(disallowed.entry_region_ref().id(), 0),
            }))),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_deferred_launch() {
        // A launch with an unspecialized scalar prefetch and a launch with a dynamic grid are both qualified when they
        // run. Both `call.validate_body` and the structure of their bodies depend on neither, so they are validated
        // before the launch is deferred.
        let input_type = ArrayType::new_static(DataType::I32, vec![4]);
        let parameters = vec![
            (input_type, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
        ];
        let prefetched =
            mapped_call(Grid::new(vec![]).unwrap(), parameters.clone(), vec![ArrayType::scalar(DataType::I32)])
                .unwrap();
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
            parameters,
            vec![],
        )
        .unwrap();

        for (call, boundary) in [(prefetched, "unspecialized scalar prefetch"), (dynamic, "grid extents")] {
            // Writes a scalar to the output, either directly or as the result of an unbounded loop that carries it.
            let body = |unbounded: bool| {
                let scalar_type: ArrayIrType = ArrayType::scalar(DataType::I32).into();
                let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
                condition.add_input(scalar_type.clone());
                let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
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

                build_body(&call, |builder, inputs| {
                    let mut value = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
                    if unbounded {
                        let condition = builder.import_program(condition);
                        let loop_body = builder.import_program(loop_body);
                        value = builder
                            .add_instruction(
                                ArrayIrOperation::While(WhileOperation::new()),
                                vec![condition, loop_body],
                                vec![value],
                                None,
                            )
                            .unwrap()[0];
                    }
                    builder
                        .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
                        .unwrap();
                })
            };

            let disallowed = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let zeros = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32; 4]).unwrap()));
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], zeros], None)
                    .unwrap();
            });
            assert_eq!(
                validate_kernel_initialization(disallowed.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::Call(KernelError::Validation(
                    KernelValidationError::DisallowedAccess {
                        input_index: 0,
                        access: KernelParameterAccess::ReadOnly,
                        mode: ReferenceAccessMode::Write,
                        operation: REFERENCE_WRITE_OPERATION_NAME,
                        instruction: InstructionId::new(disallowed.entry_region_ref().id(), 0),
                    },
                ))),
            );
            let looping = body(true);
            assert_eq!(
                validate_kernel_initialization(looping.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::UnboundedLoop {
                    instruction: InstructionId::new(looping.entry_region_ref().id(), 0),
                }),
            );
            let direct = body(false);
            assert_eq!(
                validate_kernel_initialization(direct.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::UnsupportedLaunch { boundary }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_partial_and_missing_writes() {
        let call = call(2, 2, 1);
        for selection in [Some(true), None] {
            let body = body(&call, selection);
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_write_only_reads_after_writes() {
        // A write-only parameter may be read back and accumulated into once the body has definitely written it.
        let call = call(2, 2, 1);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let zeros = builder.add_constant(contents(&call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None)
                .unwrap();
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_write_only_reads_require_writes() {
        // Write-only parameters start uninitialized, so every reading access mode needs a preceding definite write of
        // the elements that it reads, and a write of only the first element does not cover a read of both.
        let call = call(2, 2, 1);
        let element = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }];
        for (operation, partial) in [
            (KernelOperation::from(ReferenceReadOperation::new()), false),
            (KernelOperation::from(ReferenceReadOperation::new()), true),
            (KernelOperation::from(ReferenceAddUpdateOperation::new()), false),
            (KernelOperation::from(ReferenceAtomicAddUpdateOperation::new()), false),
            (KernelOperation::from(ReferenceSwapOperation::new()), false),
        ] {
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let reference = inputs[0];
                let value = builder.add_constant(contents(&call));
                if partial {
                    let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
                    builder
                        .add_instruction(
                            ReferenceWriteOperation::new().with_transforms(element.clone()),
                            vec![],
                            vec![reference, scalar],
                            None,
                        )
                        .unwrap();
                }
                let reads = matches!(operation, KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)));
                let arguments = if reads { vec![reference] } else { vec![reference, value] };
                let swap = matches!(operation, KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)));
                let old = builder.add_instruction(operation, vec![], arguments, None).unwrap().first().copied();
                if swap {
                    // A live old value makes the swap an exchange that reads the parameter.
                    builder
                        .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, old.unwrap()], None)
                        .unwrap();
                }
            });
            let region = body.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, usize::from(partial)),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_combines_element_writes_and_dead_swaps() {
        let call = call(2, 2, 1);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let value = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
            for index in 0..2 {
                let operation = ReferenceSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(index),
                }]);
                builder.add_instruction(operation, vec![], vec![reference, value], None).unwrap();
            }
        });
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_tile_load_and_tile_store() {
        let call = call(2, 2, 1);

        // Dynamically positioned `tile_store` operations never credit definite writes, even when their tile shape
        // matches the destination window.
        let store_only = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let tile = builder.add_constant(contents(&call));
            builder
                .add_instruction(
                    TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
                    vec![],
                    vec![output, start, tile],
                    None,
                )
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(store_only.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );

        // A `tile_store` into storage reserved by a pending `async_copy` conflicts with the copy reservation.
        let pending_conflict = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let tile = builder.add_constant(contents(&call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![tile], None).unwrap()[0];
            let destination =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![tile], None).unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let single = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32]).unwrap()));
            builder
                .add_instruction(
                    TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap(),
                    vec![],
                    vec![destination, start, single],
                    None,
                )
                .unwrap();
            builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, tile], None).unwrap();
        });
        let conflict_region = pending_conflict.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(pending_conflict.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(conflict_region, 3),
                token: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(conflict_region, 2),
                    output_index: 0,
                },
            }),
        );

        // `tile_load` requires the entire selected source view to be initialized, so a partially initialized scratch
        // buffer fails unless the `tile_load` slices down to the initialized prefix.
        let tile_load_scratch = |slice_prefix: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let scratch = builder
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(5i32).unwrap()));
                builder
                    .add_instruction(
                        ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                            axis: 0,
                            index: ArrayReferenceTransformIndex::Static(0),
                        }]),
                        vec![],
                        vec![scratch, scalar],
                        None,
                    )
                    .unwrap();
                let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                let transforms = if slice_prefix {
                    vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]
                } else {
                    vec![]
                };
                let loaded = builder
                    .add_instruction(
                        TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap().with_transforms(transforms),
                        vec![],
                        vec![scratch, start, scalar],
                        None,
                    )
                    .unwrap()[0];
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None).unwrap();
            })
        };
        let uninitialized_load = tile_load_scratch(false);
        let load_region = uninitialized_load.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(uninitialized_load.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(load_region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(load_region, 0), output_index: 0 },
            }),
        );
        let sliced_load = tile_load_scratch(true);
        assert_eq!(validate_kernel_initialization(sliced_load.entry_region_ref(), &call, 64), Ok(()));

        // On a masked parameter with edge padding, `tile_load` over the whole parameter window fails with
        // `UnmaskedWindowAccess` unless sliced to the valid prefix.
        let edge_call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let edge_load = |slice_valid_prefix: bool| {
            build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
                let reference = inputs[0];
                let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                let pad = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
                let transforms = if slice_valid_prefix {
                    vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]
                } else {
                    vec![]
                };
                builder
                    .add_instruction(
                        TileLoadOperation::new(vec![1], BoundaryPolicy::Masked).unwrap().with_transforms(transforms),
                        vec![],
                        vec![reference, start, pad],
                        None,
                    )
                    .unwrap();
            })
        };
        assert_eq!(
            validate_kernel_initialization(edge_load(false).entry_region_ref(), &edge_call, 0),
            Err(KernelMemoryError::UnmaskedWindowAccess { operation: TILE_LOAD_OPERATION_NAME }.into()),
        );
        assert_eq!(validate_kernel_initialization(edge_load(true).entry_region_ref(), &edge_call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_masked_transforms() {
        let call = call(2, 2, 1);
        // Stores the first element of the view starting at 1 under a constant mask and loads the first element of the
        // view starting at `read_start` under the same mask.
        let masked_body = |read_start: usize| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let scratch = builder
                .add_instruction(
                    KernelOperation::Scratch(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![4]), 4).unwrap(),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            let written = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()));
            builder
                .add_instruction(
                    MaskedStoreOperation::new().with_transforms(written),
                    vec![],
                    vec![scratch, value, mask],
                    None,
                )
                .unwrap();
            let read = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(read_start, 2, 1)] }];
            let loaded = builder
                .add_instruction(
                    MaskedLoadOperation::new().with_transforms(read),
                    vec![],
                    vec![scratch, mask, value],
                    None,
                )
                .unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let unwritten = masked_body(0);
        let region = unwritten.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(unwritten.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        let written = masked_body(1);
        assert_eq!(validate_kernel_initialization(written.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_masked_stores_and_dead_swaps() {
        let call = call(2, 2, 1);
        // Writes the output through a masked store or a masked swap whose old value is unused, under a constant mask
        // that selects the second element only when `complete` is set.
        let masked_body = |swap: bool, complete: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, complete]).unwrap()));
            if swap {
                builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                    .unwrap();
            } else {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                    .unwrap();
            }
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let partial_store = masked_body(false, false);
        assert_eq!(
            validate_kernel_initialization(partial_store.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let complete_store = masked_body(false, true);
        assert_eq!(validate_kernel_initialization(complete_store.entry_region_ref(), &call, 0), Ok(()));
        let partial_swap = masked_body(true, false);
        assert_eq!(
            validate_kernel_initialization(partial_swap.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let complete_swap = masked_body(true, true);
        assert_eq!(validate_kernel_initialization(complete_swap.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_masked_atomic_add_update() {
        // Under a constant mask, `masked_atomic_add_update` checks definite initialization only on active elements.
        let single_call = call(2, 2, 1);
        let constant_mask_body = |active_second: bool| {
            build_body::<NoKernelExtension>(&single_call, |builder, inputs| {
                let output = inputs[0];
                let scratch = builder
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
                builder
                    .add_instruction(
                        ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                            axis: 0,
                            index: ArrayReferenceTransformIndex::Static(0),
                        }]),
                        vec![],
                        vec![scratch, scalar],
                        None,
                    )
                    .unwrap();
                let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![2i32, 3]).unwrap()));
                let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, active_second]).unwrap()));
                builder
                    .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![scratch, update, mask], None)
                    .unwrap();
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, update], None).unwrap();
            })
        };
        assert_eq!(
            validate_kernel_initialization(constant_mask_body(false).entry_region_ref(), &single_call, 0),
            Ok(()),
        );
        let uninitialized_active = constant_mask_body(true);
        let constant_region = uninitialized_active.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(uninitialized_active.entry_region_ref(), &single_call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(constant_region, 2),
                root: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(constant_region, 0),
                    output_index: 0,
                },
            }),
        );

        // Under an unknown runtime mask, `masked_atomic_add_update` requires the whole selected view to be initialized.
        let runtime_call = call(4, 2, 2);
        let runtime_mask_body = |complete: bool| {
            build_body::<NoKernelExtension>(&runtime_call, |builder, inputs| {
                let output = inputs[0];
                let coordinate = inputs[1];
                let scratch = builder
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![2i32, 3]).unwrap()));
                if complete {
                    builder
                        .add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, update], None)
                        .unwrap();
                } else {
                    let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
                    builder
                        .add_instruction(
                            ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                                axis: 0,
                                index: ArrayReferenceTransformIndex::Static(0),
                            }]),
                            vec![],
                            vec![scratch, scalar],
                            None,
                        )
                        .unwrap();
                }
                let mask = runtime_mask(builder, coordinate, 2);
                builder
                    .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![scratch, update, mask], None)
                    .unwrap();
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, update], None).unwrap();
            })
        };
        let partial_runtime = runtime_mask_body(false);
        let runtime_region = partial_runtime.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(partial_runtime.entry_region_ref(), &runtime_call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(runtime_region, 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(runtime_region, 0), output_index: 0 },
            }),
        );
        assert_eq!(
            validate_kernel_initialization(runtime_mask_body(true).entry_region_ref(), &runtime_call, 0),
            Ok(()),
        );

        // Parallel overlapping `ReadWrite` windows qualify when all accesses are `masked_atomic_add_update`.
        for separable in [true, false] {
            let parallel = repeated_call(&[GridExecution::Parallel], separable);
            let atomic_body = |with_read: bool| {
                build_body::<NoKernelExtension>(&parallel, |builder, inputs| {
                    let reference = inputs[0];
                    if with_read {
                        builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
                    }
                    let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
                    let mask = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
                    builder
                        .add_instruction(
                            MaskedAtomicAddUpdateOperation::new(),
                            vec![],
                            vec![reference, update, mask],
                            None,
                        )
                        .unwrap();
                })
            };
            assert_eq!(validate_kernel_initialization(atomic_body(false).entry_region_ref(), &parallel, 2), Ok(()));
            assert_eq!(
                validate_kernel_initialization(atomic_body(true).entry_region_ref(), &parallel, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }

        let overlapping_affine = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(16), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![20]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(1)],
                },
            )],
            vec![],
        )
        .unwrap();
        let overlapping_atomic = build_body::<NoKernelExtension>(&overlapping_affine, |builder, inputs| {
            let reference = inputs[0];
            let mask = runtime_mask(builder, inputs[1], 2);
            let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![reference, update, mask], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(overlapping_atomic.entry_region_ref(), &overlapping_affine, 0),
            Ok(()),
        );

        // `BoundaryPolicy::Masked` edge windows admit `masked_atomic_add_update` without `UnmaskedWindowAccess`.
        let edge_call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let masked_edge = build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
            let reference = inputs[0];
            let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![reference, update, mask], None)
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(masked_edge.entry_region_ref(), &edge_call, 0), Ok(()));
        let unmasked_edge = build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
            let reference = inputs[0];
            let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            builder
                .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![reference, update], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(unmasked_edge.entry_region_ref(), &edge_call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_known_boolean_masks() {
        let call = call(2, 2, 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, vec![2]);
        let store_with_mask =
            |make_mask: &dyn Fn(&mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>) -> AtomId| {
                build_body::<NoKernelExtension>(&call, |builder, inputs| {
                    let output = inputs[0];
                    let value = builder.add_constant(contents(&call));
                    let mask = make_mask(builder);
                    builder
                        .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                        .unwrap();
                })
            };
        let load_uninitialized_with_mask =
            |make_mask: &dyn Fn(&mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>) -> AtomId| {
                build_body::<NoKernelExtension>(&call, |builder, inputs| {
                    let output = inputs[0];
                    let scratch = builder
                        .add_instruction(
                            ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                            vec![],
                            vec![],
                            None,
                        )
                        .unwrap()[0];
                    let value = builder.add_constant(contents(&call));
                    let mask = make_mask(builder);
                    let loaded = builder
                        .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, mask, value], None)
                        .unwrap()[0];
                    builder
                        .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None)
                        .unwrap();
                })
            };

        // `ConstantOperation` masks resolve elementwise.
        let partial_constant = store_with_mask(&|builder| {
            builder
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![true, false]).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(
            validate_kernel_initialization(partial_constant.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let full_constant = store_with_mask(&|builder| {
            builder
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![true, true]).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(full_constant.entry_region_ref(), &call, 0), Ok(()));
        let empty_constant_load = load_uninitialized_with_mask(&|builder| {
            builder
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![false, false]).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(empty_constant_load.entry_region_ref(), &call, 0), Ok(()));

        // `ZeroOperation`, `OneOperation`, and `NotOperation` compose statically.
        let zero_store = store_with_mask(&|builder| {
            builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0]
        });
        assert_eq!(
            validate_kernel_initialization(zero_store.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let zero_load = load_uninitialized_with_mask(&|builder| {
            builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(zero_load.entry_region_ref(), &call, 0), Ok(()));
        let negated_zero = store_with_mask(&|builder| {
            let zeros =
                builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0];
            builder
                .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![zeros], None)
                .unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(negated_zero.entry_region_ref(), &call, 0), Ok(()));

        let one_store = store_with_mask(&|builder| {
            builder.add_instruction(OneOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(one_store.entry_region_ref(), &call, 0), Ok(()));
        let negated_one_store = store_with_mask(&|builder| {
            let ones = builder.add_instruction(OneOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0];
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![ones], None).unwrap()[0]
        });
        assert_eq!(
            validate_kernel_initialization(negated_one_store.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let negated_one_load = load_uninitialized_with_mask(&|builder| {
            let ones = builder.add_instruction(OneOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0];
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![ones], None).unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(negated_one_load.entry_region_ref(), &call, 0), Ok(()));

        // Scalar boolean `BroadcastOperation` resolves for both `true` and `false`, whereas rank-1 broadcasts stay
        // unresolved.
        let broadcast_true = store_with_mask(&|builder| {
            let scalar = builder
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::scalar(true).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            builder
                .add_instruction(
                    ArrayOperation::Broadcast(BroadcastOperation::new(mask_type.clone(), vec![])),
                    vec![],
                    vec![scalar],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(broadcast_true.entry_region_ref(), &call, 0), Ok(()));

        let make_broadcast_false = |builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>| {
            let scalar = builder
                .add_instruction(
                    ArrayOperation::Constant(ConstantOperation::new(Array::scalar(false).unwrap())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            builder
                .add_instruction(
                    ArrayOperation::Broadcast(BroadcastOperation::new(mask_type.clone(), vec![])),
                    vec![],
                    vec![scalar],
                    None,
                )
                .unwrap()[0]
        };
        assert_eq!(
            validate_kernel_initialization(store_with_mask(&make_broadcast_false).entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );

        // Uniform scalar broadcasts and `OneOperation` / `ZeroOperation` masks over billion-element shapes stay
        // compact rather than materializing one boolean per element during qualification, including when physical
        // layouts reverse or permute storage order.
        for (large_shape, large_mask_type) in [
            (
                ArrayType::new_static(DataType::I8, [1_000_000_000]),
                ArrayType::new_static(DataType::Boolean, [1_000_000_000]),
            ),
            (
                ArrayType::new_static(DataType::I8, [1_000_000_000])
                    .with_layout(Layout::Strided(StridedLayout::new(vec![-2]))),
                ArrayType::new_static(DataType::Boolean, [1_000_000_000]),
            ),
            (
                ArrayType::new_static(DataType::I8, [1_000, 1_000_000])
                    .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
                ArrayType::new_static(DataType::Boolean, [1_000, 1_000_000]),
            ),
        ] {
            let large_call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(large_shape.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(large_shape, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let large_body = build_body::<NoKernelExtension>(&large_call, |builder, inputs| {
                let value =
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
                let scalar = builder
                    .add_instruction(
                        ArrayOperation::Constant(ConstantOperation::new(Array::scalar(true).unwrap())),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let mask = builder
                    .add_instruction(
                        ArrayOperation::Broadcast(BroadcastOperation::new(large_mask_type, vec![])),
                        vec![],
                        vec![scalar],
                        None,
                    )
                    .unwrap()[0];
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[1], value, mask], None)
                    .unwrap();
            });
            assert_eq!(validate_kernel_initialization(large_body.entry_region_ref(), &large_call, 1), Ok(()));
        }
        assert_eq!(
            validate_kernel_initialization(
                load_uninitialized_with_mask(&make_broadcast_false).entry_region_ref(),
                &call,
                0,
            ),
            Ok(()),
        );
        let negated_broadcast_false = store_with_mask(&|builder| {
            let broadcast = make_broadcast_false(builder);
            builder
                .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![broadcast], None)
                .unwrap()[0]
        });
        assert_eq!(validate_kernel_initialization(negated_broadcast_false.entry_region_ref(), &call, 0), Ok(()));

        let non_scalar_broadcast = store_with_mask(&|builder| {
            let vector = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true]).unwrap()));
            builder
                .add_instruction(
                    ArrayOperation::Broadcast(BroadcastOperation::new(mask_type.clone(), vec![0])),
                    vec![],
                    vec![vector],
                    None,
                )
                .unwrap()[0]
        });
        assert_eq!(
            validate_kernel_initialization(non_scalar_broadcast.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );

        // Known boolean masks forwarded across `ConditionOperation` inputs remain statically known in nested branches.
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let branch_output = branch.add_input(call.parameters()[0].body_type());
        let branch_mask = branch.add_input(mask_type.clone().into());
        let branch_value = branch.add_input(contents(&call).r#type().into_owned());
        branch
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![branch_output, branch_value, branch_mask], None)
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        let forwarded = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let zeros =
                builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0];
            let mask = builder
                .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![zeros], None)
                .unwrap()[0];
            let value = builder.add_constant(contents(&call));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, output, mask, value],
                    None,
                )
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(forwarded.entry_region_ref(), &call, 0), Ok(()));

        // Known boolean masks carried unchanged across a bounded `WhileOperation` remain statically known in both its
        // condition and its body, whereas mutating the mask carry in the loop body makes it unknown.
        let while_known_mask = |mutate_mask: bool, check_body_load: bool| {
            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let condition_output = condition.add_input(call.parameters()[0].body_type());
            let condition_mask = condition.add_input(mask_type.clone().into());
            let condition_value = condition.add_input(contents(&call).r#type().into_owned());
            condition
                .add_instruction(
                    MaskedStoreOperation::new(),
                    vec![],
                    vec![condition_output, condition_value, condition_mask],
                    None,
                )
                .unwrap();
            let continue_loop = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![continue_loop],
                    vec![Placeholder; 3],
                    vec![Placeholder],
                )
                .unwrap();

            let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let body_output = loop_body.add_input(call.parameters()[0].body_type());
            let body_mask = loop_body.add_input(mask_type.clone().into());
            let body_value = loop_body.add_input(contents(&call).r#type().into_owned());
            if check_body_load {
                let scratch = loop_body
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let empty_mask = loop_body
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![body_mask], None)
                    .unwrap()[0];
                loop_body
                    .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, empty_mask, body_value], None)
                    .unwrap();
            }
            let next_mask = if mutate_mask {
                loop_body
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![body_mask], None)
                    .unwrap()[0]
            } else {
                body_mask
            };
            let loop_body = loop_body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![body_output, next_mask, body_value],
                    vec![Placeholder; 3],
                    vec![Placeholder; 3],
                )
                .unwrap();

            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let zeros =
                    builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0];
                let mask = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![zeros], None)
                    .unwrap()[0];
                let value = builder.add_constant(contents(&call));
                let condition = builder.import_region(condition.entry_region_ref());
                let loop_body = builder.import_region(loop_body.entry_region_ref());
                builder
                    .add_instruction(
                        WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                        vec![condition, loop_body],
                        vec![output, mask, value],
                        None,
                    )
                    .unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(while_known_mask(false, true).entry_region_ref(), &call, 0), Ok(()));
        assert_eq!(
            validate_kernel_initialization(while_known_mask(true, false).entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let mutated_load = while_known_mask(true, true);
        let mutated_body_region = mutated_load.entry_region_ref().instructions()[2].regions()[1];
        assert_eq!(
            validate_kernel_initialization(mutated_load.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(mutated_body_region, 2),
                root: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(mutated_body_region, 0),
                    output_index: 0,
                },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_unknown_mask_cannot_establish_writes() {
        let call = call(4, 2, 2);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(contents(&call));
        let mask = runtime_mask(&mut builder, coordinate, 2);
        builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_unknown_mask_requires_full_read_initialization() {
        let call = call(4, 2, 2);
        // Writes a scratch allocation under a constant mask that selects the second element only when `complete` is
        // set, and then loads it under a runtime mask.
        let masked_body = |complete: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let scratch = builder
                .add_instruction(
                    KernelOperation::Scratch(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, complete]).unwrap()));
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, value, mask], None)
                .unwrap();
            let unknown = runtime_mask(&mut builder, coordinate, 2);
            let loaded = builder
                .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, unknown, value], None)
                .unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let partial = masked_body(false);
        let region = partial.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(partial.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        let complete = masked_body(true);
        assert_eq!(validate_kernel_initialization(complete.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_store() {
        // A store under the validity mask of its own masked edge window writes every valid element, which completely
        // initializes the write-only output even though the mask is only known at runtime.
        let call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_store_rejects_other_masks() {
        // Only the validity mask of the stored reference itself is credited, so a mask derived from it through other
        // operations establishes no coverage even when it preserves every element's truth value.
        let call = call(4, 2, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mut mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            for _ in 0..2 {
                mask = builder
                    .add_instruction(
                        ArrayIrOperation::Array(ArrayOperation::Not(NotOperation::new())),
                        vec![],
                        vec![mask],
                        None,
                    )
                    .unwrap()[0];
            }
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_store_rejects_other_references() {
        // The validity mask of another parameter's window does not describe the elements of the stored window.
        let original = call(2, 2, 1);
        let parameter = original.parameters()[0].clone();
        let call = KernelCallOperation::new(original.grid().clone(), vec![parameter.clone(), parameter]).unwrap();
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let first = inputs[0];
            let second = inputs[1];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![second], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![first, value, mask], None)
                .unwrap();
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![second, value, mask], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_store_rejects_views() {
        // A store through a view is not credited under an untransformed window mask, even when the view selects the
        // whole window.
        let call = call(2, 2, 1);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            builder
                .add_instruction(
                    MaskedStoreOperation::new().with_transforms(vec![ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(0, 2, 1)],
                    }]),
                    vec![],
                    vec![output, value, mask],
                    None,
                )
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_store_matching_views() {
        // Subwindow masked stores establish definite coverage when each `window_mask` carries the same transforms and
        // reference inputs as its `masked_store`, whereas mismatched view transforms are not credited.
        let call = masked_call(3, 4, 1, KernelParameterAccess::WriteOnly);
        let first_slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let second_slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] }];
        let view_body = |mismatched: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let first_mask = builder
                    .add_instruction(
                        WindowMaskOperation::new().with_transforms(first_slice.clone()),
                        vec![],
                        vec![output],
                        None,
                    )
                    .unwrap()[0];
                let second_mask = if mismatched {
                    first_mask
                } else {
                    builder
                        .add_instruction(
                            WindowMaskOperation::new().with_transforms(second_slice.clone()),
                            vec![],
                            vec![output],
                            None,
                        )
                        .unwrap()[0]
                };
                builder
                    .add_instruction(
                        MaskedStoreOperation::new().with_transforms(first_slice.clone()),
                        vec![],
                        vec![output, value, first_mask],
                        None,
                    )
                    .unwrap();
                builder
                    .add_instruction(
                        MaskedStoreOperation::new().with_transforms(second_slice.clone()),
                        vec![],
                        vec![output, value, second_mask],
                        None,
                    )
                    .unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(view_body(false).entry_region_ref(), &call, 0), Ok(()));
        assert_eq!(
            validate_kernel_initialization(view_body(true).entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_complementary_masked_stores() {
        // Two stores under a runtime mask and its negation together write every element of their common selection, in
        // either order.
        let call = call(4, 2, 2);
        for complement_first in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let value = builder.add_constant(contents(&call));
            let mask = runtime_mask(&mut builder, coordinate, 2);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            let masks = if complement_first { [complement, mask] } else { [mask, complement] };
            for mask in masks {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                    .unwrap();
            }
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
        }
    }

    #[test]
    fn test_validate_kernel_initialization_complementary_masked_stores_reject_repeated_masks() {
        let call = call(4, 2, 2);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(contents(&call));
        let mask = runtime_mask(&mut builder, coordinate, 2);
        for _ in 0..2 {
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
        }
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_complementary_masked_stores_reject_different_selections() {
        let call = call(8, 4, 2);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32, 0]).unwrap()));
        let mask = runtime_mask(&mut builder, coordinate, 2);
        let complement =
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
        for (start, mask) in [(0, mask), (2, complement)] {
            builder
                .add_instruction(
                    MaskedStoreOperation::new().with_transforms(vec![ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(start, 2, 1)],
                    }]),
                    vec![],
                    vec![output, value, mask],
                    None,
                )
                .unwrap();
        }
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_complementary_masked_stores_reject_split_regions() {
        // One half in the enclosing region and the other inside a branch never pair up, even though every branch
        // contains the same half.
        let call = call(4, 2, 2);
        let not = ArrayIrOperation::Array(ArrayOperation::Not(NotOperation::new()));
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = branch.add_input(call.parameters()[0].body_type());
        let mask = branch.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, vec![2])));
        let value = branch.add_input(contents(&call).r#type().into_owned());
        let complement = branch.add_instruction(not, vec![], vec![mask], None).unwrap()[0];
        branch
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, complement], None)
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(contents(&call));
        let mask = runtime_mask(&mut builder, coordinate, 2);
        builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
            .unwrap();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let branch = builder.import_region(branch.entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch, branch],
                vec![predicate, output, mask, value],
                None,
            )
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_writes_whole_selection_forwarded_masks_and_dead_swaps() {
        // A dead `masked_swap` lowered to `Store` establishes whole selection coverage under `window_mask`, whereas a
        // live `masked_swap` remains a reading exchange.
        let edge_call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let swap_window_mask = |live: bool| {
            build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(contents(&edge_call));
                let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
                let old = builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                    .unwrap()[0];
                if live {
                    builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, old], None).unwrap();
                }
            })
        };
        assert_eq!(validate_kernel_initialization(swap_window_mask(false).entry_region_ref(), &edge_call, 0), Ok(()));
        let live_swap = swap_window_mask(true);
        let live_region = live_swap.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(live_swap.entry_region_ref(), &edge_call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(live_region, 1),
                root: ReferenceRoot::RegionInput { region: live_region, input_index: 0 },
            }),
        );

        // Complementary pure writes pair dead `masked_swap` operations with each other and with `masked_store`.
        let tiled_call = call(4, 2, 2);
        for (first_swap, second_swap) in [(true, true), (true, false), (false, true)] {
            let paired = build_body::<NoKernelExtension>(&tiled_call, |builder, inputs| {
                let output = inputs[0];
                let coordinate = inputs[1];
                let value = builder.add_constant(contents(&tiled_call));
                let mask = runtime_mask(builder, coordinate, 2);
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                for (swap, current_mask) in [(first_swap, mask), (second_swap, complement)] {
                    if swap {
                        builder
                            .add_instruction(
                                MaskedSwapOperation::new(),
                                vec![],
                                vec![output, value, current_mask, value],
                                None,
                            )
                            .unwrap();
                    } else {
                        builder
                            .add_instruction(
                                MaskedStoreOperation::new(),
                                vec![],
                                vec![output, value, current_mask],
                                None,
                            )
                            .unwrap();
                    }
                }
            });
            assert_eq!(validate_kernel_initialization(paired.entry_region_ref(), &tiled_call, 0), Ok(()));
        }

        // Parent bound `window_mask` values captured into `ConditionOperation` branches establish whole selection
        // writes when taken on the stored reference, and are rejected when taken on a different parameter.
        let mask_type = ArrayType::new_static(DataType::Boolean, vec![2]);
        let make_single_masked_branch = |swap: bool| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(edge_call.parameters()[0].body_type());
            let mask = branch.add_input(mask_type.clone().into());
            let value = branch.add_input(contents(&edge_call).r#type().into_owned());
            if swap {
                branch
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![reference, value, mask, value], None)
                    .unwrap();
            } else {
                branch
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![reference, value, mask], None)
                    .unwrap();
            }
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
                .unwrap()
        };
        let store_branch = make_single_masked_branch(false);
        let swap_branch = make_single_masked_branch(true);
        let forwarded_window_mask = build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
            let output = inputs[0];
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            let value = builder.add_constant(contents(&edge_call));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let first = builder.import_region(store_branch.entry_region_ref());
            let second = builder.import_region(swap_branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![first, second],
                    vec![predicate, output, mask, value],
                    None,
                )
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(forwarded_window_mask.entry_region_ref(), &edge_call, 0), Ok(()));

        let two_parameter_edge = KernelCallOperation::new(
            edge_call.grid().clone(),
            vec![edge_call.parameters()[0].clone(), edge_call.parameters()[0].clone()],
        )
        .unwrap();
        let mismatched_forwarded_mask = build_body::<NoKernelExtension>(&two_parameter_edge, |builder, inputs| {
            let first_output = inputs[0];
            let second_output = inputs[1];
            let second_mask =
                builder.add_instruction(WindowMaskOperation::new(), vec![], vec![second_output], None).unwrap()[0];
            let value = builder.add_constant(contents(&edge_call));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let first = builder.import_region(store_branch.entry_region_ref());
            let second = builder.import_region(swap_branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![first, second],
                    vec![predicate, first_output, second_mask, value],
                    None,
                )
                .unwrap();
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![second_output, value, second_mask], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(mismatched_forwarded_mask.entry_region_ref(), &two_parameter_edge, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );

        // Parent bound runtime masks and their `NotOperation` complements captured into `ConditionOperation` branches
        // pair across pure writes within each branch.
        let make_complementary_branch = |swap: bool| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(tiled_call.parameters()[0].body_type());
            let mask = branch.add_input(mask_type.clone().into());
            let complement = branch.add_input(mask_type.clone().into());
            let value = branch.add_input(contents(&tiled_call).r#type().into_owned());
            let ordered = if swap { [complement, mask] } else { [mask, complement] };
            for current_mask in ordered {
                if swap {
                    branch
                        .add_instruction(
                            MaskedSwapOperation::new(),
                            vec![],
                            vec![reference, value, current_mask, value],
                            None,
                        )
                        .unwrap();
                } else {
                    branch
                        .add_instruction(
                            MaskedStoreOperation::new(),
                            vec![],
                            vec![reference, value, current_mask],
                            None,
                        )
                        .unwrap();
                }
            }
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 4], vec![])
                .unwrap()
        };
        let store_pair_branch = make_complementary_branch(false);
        let swap_pair_branch = make_complementary_branch(true);
        let forwarded_complements = build_body::<NoKernelExtension>(&tiled_call, |builder, inputs| {
            let output = inputs[0];
            let coordinate = inputs[1];
            let mask = runtime_mask(builder, coordinate, 2);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            let value = builder.add_constant(contents(&tiled_call));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let first = builder.import_region(store_pair_branch.entry_region_ref());
            let second = builder.import_region(swap_pair_branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![first, second],
                    vec![predicate, output, mask, complement, value],
                    None,
                )
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(forwarded_complements.entry_region_ref(), &tiled_call, 0), Ok(()));

        // Parent bound `window_mask` values and complementary runtime masks carried unchanged across a bounded
        // `WhileOperation` remain eligible for whole selection writes, whereas mutating the mask carry in the loop body
        // rejects them.
        let while_window_mask = |mutate_mask: bool| {
            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let condition_output = condition.add_input(edge_call.parameters()[0].body_type());
            let condition_mask = condition.add_input(mask_type.clone().into());
            let condition_value = condition.add_input(contents(&edge_call).r#type().into_owned());
            condition
                .add_instruction(
                    MaskedSwapOperation::new(),
                    vec![],
                    vec![condition_output, condition_value, condition_mask, condition_value],
                    None,
                )
                .unwrap();
            let continue_loop = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![continue_loop],
                    vec![Placeholder; 3],
                    vec![Placeholder],
                )
                .unwrap();

            let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let body_output = loop_body.add_input(edge_call.parameters()[0].body_type());
            let body_mask = loop_body.add_input(mask_type.clone().into());
            let body_value = loop_body.add_input(contents(&edge_call).r#type().into_owned());
            let next_mask = if mutate_mask {
                loop_body
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![body_mask], None)
                    .unwrap()[0]
            } else {
                body_mask
            };
            let loop_body = loop_body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![body_output, next_mask, body_value],
                    vec![Placeholder; 3],
                    vec![Placeholder; 3],
                )
                .unwrap();

            build_body::<NoKernelExtension>(&edge_call, |builder, inputs| {
                let output = inputs[0];
                let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
                let value = builder.add_constant(contents(&edge_call));
                let condition = builder.import_region(condition.entry_region_ref());
                let loop_body = builder.import_region(loop_body.entry_region_ref());
                builder
                    .add_instruction(
                        WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                        vec![condition, loop_body],
                        vec![output, mask, value],
                        None,
                    )
                    .unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(while_window_mask(false).entry_region_ref(), &edge_call, 0), Ok(()));
        assert_eq!(
            validate_kernel_initialization(while_window_mask(true).entry_region_ref(), &edge_call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );

        let while_complements = |mutate_mask: bool| {
            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let condition_output = condition.add_input(tiled_call.parameters()[0].body_type());
            let condition_mask = condition.add_input(mask_type.clone().into());
            let condition_complement = condition.add_input(mask_type.clone().into());
            let condition_value = condition.add_input(contents(&tiled_call).r#type().into_owned());
            for current_mask in [condition_mask, condition_complement] {
                condition
                    .add_instruction(
                        MaskedStoreOperation::new(),
                        vec![],
                        vec![condition_output, condition_value, current_mask],
                        None,
                    )
                    .unwrap();
            }
            let continue_loop = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![continue_loop],
                    vec![Placeholder; 4],
                    vec![Placeholder],
                )
                .unwrap();

            let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let body_output = loop_body.add_input(tiled_call.parameters()[0].body_type());
            let body_mask = loop_body.add_input(mask_type.clone().into());
            let body_complement = loop_body.add_input(mask_type.clone().into());
            let body_value = loop_body.add_input(contents(&tiled_call).r#type().into_owned());
            let scratch = loop_body
                .add_instruction(
                    ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            loop_body
                .add_instruction(
                    MaskedSwapOperation::new(),
                    vec![],
                    vec![scratch, body_value, body_mask, body_value],
                    None,
                )
                .unwrap();
            loop_body
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, body_value, body_complement], None)
                .unwrap();
            loop_body.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
            let next_complement = if mutate_mask {
                loop_body
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![body_complement], None)
                    .unwrap()[0]
            } else {
                body_complement
            };
            let loop_body = loop_body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![body_output, body_mask, next_complement, body_value],
                    vec![Placeholder; 4],
                    vec![Placeholder; 4],
                )
                .unwrap();

            build_body::<NoKernelExtension>(&tiled_call, |builder, inputs| {
                let output = inputs[0];
                let coordinate = inputs[1];
                let mask = runtime_mask(builder, coordinate, 2);
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                let value = builder.add_constant(contents(&tiled_call));
                let condition = builder.import_region(condition.entry_region_ref());
                let loop_body = builder.import_region(loop_body.entry_region_ref());
                builder
                    .add_instruction(
                        WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                        vec![condition, loop_body],
                        vec![output, mask, complement, value],
                        None,
                    )
                    .unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(while_complements(false).entry_region_ref(), &tiled_call, 0), Ok(()));
        let mutated_complements = while_complements(true);
        let mutated_body_region = mutated_complements.entry_region_ref().instructions()[3].regions()[1];
        assert_eq!(
            validate_kernel_initialization(mutated_complements.entry_region_ref(), &tiled_call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(mutated_body_region, 3),
                root: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(mutated_body_region, 0),
                    output_index: 0,
                },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_dynamic_writes_establish_no_coverage() {
        // A dynamically indexed write is admitted but may select any element, so it covers none, whether or not a
        // static write of the other element precedes it.
        let call = call(2, 2, 1);
        for static_write in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let value = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
            let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i64).unwrap()));
            if static_write {
                let operation = ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }]);
                builder.add_instruction(operation, vec![], vec![reference, value], None).unwrap();
            }
            let operation = ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]);
            builder.add_instruction(operation, vec![], vec![reference, value, index], None).unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_dynamic_reads() {
        // Dynamically indexed reads of a read-only parameter and of a completely written scratch allocation need no
        // static selection, because every element that they may select is initialized.
        let original = call(2, 2, 1);
        let call = KernelCallOperation::new(
            original.grid().clone(),
            vec![
                original.parameters()[0].clone(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::ReadOnly,
                    original.parameters()[0].mapping().clone(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let input = builder.add_input(call.parameters()[1].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(contents(&call));
        let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i64).unwrap()));
        let dynamic = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, value], None).unwrap();
        for reference in [input, scratch] {
            builder
                .add_instruction(
                    ReferenceReadOperation::new().with_transforms(dynamic.clone()),
                    vec![],
                    vec![reference, index],
                    None,
                )
                .unwrap();
        }
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_dynamic_reads_require_initialized_roots() {
        // A dynamically indexed read may select the element that the static write left uninitialized.
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i64).unwrap()));
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }]),
                vec![],
                vec![scratch, scalar],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }]),
                vec![],
                vec![scratch, index],
                None,
            )
            .unwrap();
        let value = builder.add_constant(contents(&call));
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let result = validate_kernel_initialization(body.entry_region_ref(), &call, 64);
        assert_eq!(
            result,
            Err(KernelInitializationError::UnknownSelection {
                instruction: InstructionId::new(body.entry_region_ref().id(), 2),
                input_index: 0,
            }),
        );
        assert_eq!(
            result.unwrap_err().to_string(),
            format!(
                "kernel initialization cannot prove the selection of reference input 0 at {}",
                InstructionId::new(body.entry_region_ref().id(), 2),
            ),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_dynamic_access_conflicts_with_pending_copy() {
        // A dynamic selection counts as its whole root, which the pending copy reserves as its destination.
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i64).unwrap()));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let destination =
            builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token =
            builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
        builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }]),
                vec![],
                vec![destination, index],
                None,
            )
            .unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region.id(), 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 2), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy() {
        let call = call(2, 2, 1);
        let body = copy_body(&call, None, true);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
        let body = copy_body(&call, Some((true, false)), true);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_reserves_references() {
        let call = call(2, 2, 1);
        for access in [(true, true), (false, true)] {
            let body = copy_body(&call, Some(access), true);
            let region = body.entry_region_ref();
            assert_eq!(
                validate_kernel_initialization(region, &call, 64),
                Err(KernelInitializationError::PendingCopyAccess {
                    instruction: InstructionId::new(region.id(), 2),
                    token: ReferenceRoot::Allocation {
                        instruction: InstructionId::new(region.id(), 1),
                        output_index: 0,
                    },
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_reserves_only_selected_views() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4, 5, 6]).unwrap()));
        let root = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let source = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let destination = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] }];
        let independent = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(4, 2, 1)] }];
        let token = builder
            .add_instruction(
                AsyncCopyOperation::new()
                    .with_source_transforms(source)
                    .with_destination_transforms(destination.clone()),
                vec![],
                vec![root, root],
                None,
            )
            .unwrap()[0];
        let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![7i32, 8]).unwrap()));
        builder
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(independent),
                vec![],
                vec![root, update],
                None,
            )
            .unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let copied = builder
            .add_instruction(ReferenceReadOperation::new().with_transforms(destination), vec![], vec![root], None)
            .unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, copied], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_rejects_consuming_empty_reservations() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let empty = builder.add_constant(ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap()));
        let destination = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![empty], None).unwrap()[0];
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![empty], None).unwrap()[0];
        let token =
            builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![destination], None).unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let contents = builder.add_constant(contents(&call));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region.id(), 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 2), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_does_not_initialize_before_wait() {
        // Waiting on an async copy into a slice of scratch storage initializes only the copied slice, so reading that
        // slice succeeds whereas reading the uncopied slice fails with `UninitializedRead`.
        let call = call(1, 1, 1);
        let partial_copy = |read_index: usize| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![7i32]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let destination = builder
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                let first_slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }];
                let token = builder
                    .add_instruction(
                        AsyncCopyOperation::new().with_destination_transforms(first_slice),
                        vec![],
                        vec![source, destination],
                        None,
                    )
                    .unwrap()[0];
                builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
                let read_slice =
                    vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(read_index, 1, 1)] }];
                let loaded = builder
                    .add_instruction(
                        ReferenceReadOperation::new().with_transforms(read_slice),
                        vec![],
                        vec![destination],
                        None,
                    )
                    .unwrap()[0];
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, loaded], None).unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(partial_copy(0).entry_region_ref(), &call, 64), Ok(()));
        let uncopied = partial_copy(1);
        let region = uncopied.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_requires_wait() {
        let call = call(2, 2, 1);
        let body = copy_body(&call, None, false);
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_rejects_overlapping_storage() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, source], None).unwrap()[0];
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region.id(), 1) }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_rejects_generic_token_access() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![token], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(region.id(), 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_wait_requires_copy_provenance() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let token =
            builder.add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap()));
        let token = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![token], None).unwrap()[0];
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        let error = validate_kernel_initialization(region, &call, 64).unwrap_err();
        assert_eq!(error, KernelInitializationError::InvalidCopyToken { value: ValueId::new(region.id(), token) });
        assert_eq!(
            error.to_string(),
            format!("reference {token} in {} is not a pending async copy token from this region", region.id()),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_window_mask_ignores_pending_copies() {
        // Taking the validity of a reserved destination or source accesses no storage, so it neither conflicts with the
        // pending copy nor requires the uninitialized destination to be written.
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap();
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![source], None).unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_requires_same_region_wait() {
        let call = call(2, 2, 1);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        let first = builder.import_region(body(&call, Some(false)).entry_region_ref());
        let second = builder.import_region(body(&call, Some(false)).entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![first, second],
                vec![predicate, output, coordinate],
                None,
            )
            .unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(region.id(), 2) }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_across_independent_regions() {
        // A condition whose branches only access storage that the pending copy does not reserve may run before the
        // wait. A copy that a branch starts must also complete in that branch.
        let call = call(2, 2, 1);
        let branch_body = |nested_wait: bool| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = branch.add_input(call.parameters()[0].body_type());
            let values = branch.add_constant(contents(&call));
            let source = branch.add_instruction(ReferenceNewOperation::new(), vec![], vec![values], None).unwrap()[0];
            let token =
                branch.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
            if nested_wait {
                branch.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            }
            let branch = branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(call.coordinate_types()[0].clone().into());
            let contents = builder.add_constant(contents(&call));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let source =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
            let scratch = builder
                .add_instruction(
                    ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
            let branch = builder.import_region(branch.entry_region_ref());
            builder
                .add_instruction(
                    ArrayIrOperation::Condition(ConditionOperation::new()),
                    vec![branch, branch],
                    vec![predicate, scratch],
                    None,
                )
                .unwrap();
            builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let waited = branch_body(true);
        assert_eq!(validate_kernel_initialization(waited.entry_region_ref(), &call, 64), Ok(()));
        let unwaited = branch_body(false);
        let region = unwaited.entry_region_ref();
        let branch = region.instructions()[3].regions()[0];
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(branch, 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_async_copy_rejects_regions_reading_reservations() {
        // Reservations are checked at root granularity, so even a read of the copy source inside a branch is rejected.
        let call = call(2, 2, 1);
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = branch.add_input(call.parameters()[0].body_type());
        branch.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        let branch = builder.import_region(branch.entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch, branch],
                vec![predicate, source],
                None,
            )
            .unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(region.id(), 2) }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_scratch() {
        for extent in [0, 2] {
            let call = call(extent, extent, 1);
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let scratch = builder
                .add_instruction(
                    KernelOperation::Scratch(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![extent]), 4).unwrap(),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            if extent != 0 {
                let value = builder.add_constant(contents(&call));
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, value], None).unwrap();
            }
            let value =
                builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
        }
    }

    #[test]
    fn test_validate_kernel_initialization_scratch_rejects_missing_and_partial_writes() {
        let call = call(2, 2, 1);
        // Reads a scratch allocation that has not been written, or whose first element only has been written.
        let scratch_body = |partial: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let scratch = builder
                .add_instruction(
                    KernelOperation::Scratch(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            if partial {
                let value = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
                builder
                    .add_instruction(
                        ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                            axis: 0,
                            index: ArrayReferenceTransformIndex::Static(0),
                        }]),
                        vec![],
                        vec![scratch, value],
                        None,
                    )
                    .unwrap();
            }
            let value =
                builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let missing = scratch_body(false);
        let region = missing.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(missing.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        let partial = scratch_body(true);
        let region = partial.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(partial.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_extension_classification() {
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let extension_body = |operation: TestExtension| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            builder.add_instruction(KernelOperation::Extension(operation), vec![], vec![], None).unwrap();
            builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap()
        };
        let synchronous = extension_body(TestExtension::Synchronous);
        assert_eq!(validate_kernel_initialization(synchronous.entry_region_ref(), &call, 1), Ok(()));
        let misclassified = extension_body(TestExtension::MisclassifiedAllocation);
        assert_eq!(
            validate_kernel_initialization(misclassified.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(misclassified.entry_region_ref().id(), 0),
                message: "synchronous operations cannot allocate or consume references".to_owned(),
            }),
        );
        let missing_semantics = extension_body(TestExtension::HiddenKey { key: 0, exact: false });
        assert_eq!(
            validate_kernel_initialization(missing_semantics.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(missing_semantics.entry_region_ref().id(), 0),
                message: "kernel extension `hidden_key_extension` has no initialization contract".to_owned(),
            }),
        );
        for data_type in [DataType::Token, DataType::Zero] {
            let non_physical_allocation = extension_body(TestExtension::Allocate(ArrayType::scalar(data_type)));
            assert_eq!(
                validate_kernel_initialization(non_physical_allocation.entry_region_ref(), &call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(non_physical_allocation.entry_region_ref().id(), 0),
                    message: "ordinary extension allocations require a physical non-token referent".to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_extension_declarations_and_tokens() {
        /// Extension fixtures exercising structural declaration validation and pending token access rules.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        enum DeclarationExtension {
            /// Synchronous extension declaring an attached computation region.
            WithNestedRegion,

            /// Synchronous extension whose single output aliases its single reference input.
            SynchronousAlias,

            /// Synchronous extension whose reference alias output changes the referent shape.
            SynchronousShapeMismatchAlias,

            /// Synchronous extension whose alias hook pairs a reference input with a non-reference output.
            SynchronousNonReferenceAlias,

            /// Synchronous extension taking a reference input without declaring a reference access on it.
            SynchronousNonAccess,

            /// Allocation extension omitting its `Allocate` reference effect.
            AllocationWithoutEffect,

            /// Allocation extension that also aliases a reference input on a second output.
            AliasedAllocation,

            /// Ordinary allocation extension that also declares a reading reference access.
            AllocationWithAccess,

            /// Asynchronous extension that declares a consuming reference access.
            AsynchronousConsume,

            /// Asynchronous extension whose completion allocation references a non-token value.
            AsynchronousNonTokenOutput,

            /// Commit extension declaring a writing access instead of a read.
            CommitWriteAccess,

            /// Commit extension applying reference transforms to its completion input.
            TransformedCommit(Vec<ArrayReferenceTransform>),

            /// Wait extension declaring a reading access instead of consuming its token.
            WaitReadAccess,

            /// Release extension declaring a reading access instead of consuming its allocation.
            ReleaseReadAccess,
        }

        impl Operation for DeclarationExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::WithNestedRegion => "test_with_nested_region",
                    Self::SynchronousAlias => "test_synchronous_alias",
                    Self::SynchronousShapeMismatchAlias => "test_synchronous_shape_mismatch_alias",
                    Self::SynchronousNonReferenceAlias => "test_synchronous_non_reference_alias",
                    Self::SynchronousNonAccess => "test_synchronous_non_access",
                    Self::AllocationWithoutEffect => "test_allocation_without_effect",
                    Self::AliasedAllocation => "test_aliased_allocation",
                    Self::AllocationWithAccess => "test_allocation_with_access",
                    Self::AsynchronousConsume => "test_asynchronous_consume",
                    Self::AsynchronousNonTokenOutput => "test_asynchronous_non_token_output",
                    Self::CommitWriteAccess => "test_commit_write_access",
                    Self::TransformedCommit(_) => "test_transformed_commit",
                    Self::WaitReadAccess => "test_wait_read_access",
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
                let scalar_i32_reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
                let token_reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
                Ok(match self {
                    Self::WithNestedRegion
                    | Self::SynchronousNonAccess
                    | Self::AllocationWithoutEffect
                    | Self::CommitWriteAccess
                    | Self::TransformedCommit(_)
                    | Self::WaitReadAccess
                    | Self::ReleaseReadAccess => vec![],
                    Self::SynchronousAlias => input_types.to_vec(),
                    Self::SynchronousShapeMismatchAlias => {
                        vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [1])))]
                    }
                    Self::SynchronousNonReferenceAlias => vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
                    Self::AliasedAllocation => vec![scalar_i32_reference, input_types[0].clone()],
                    Self::AllocationWithAccess | Self::AsynchronousNonTokenOutput => vec![scalar_i32_reference],
                    Self::AsynchronousConsume => vec![token_reference],
                })
            }

            fn effects(&self) -> Cow<'_, Effects> {
                let declarations = match self {
                    Self::WithNestedRegion
                    | Self::SynchronousAlias
                    | Self::SynchronousShapeMismatchAlias
                    | Self::SynchronousNonReferenceAlias
                    | Self::SynchronousNonAccess
                    | Self::AllocationWithoutEffect => return Cow::Borrowed(Effects::empty()),
                    Self::AliasedAllocation | Self::AsynchronousNonTokenOutput => {
                        vec![ReferenceEffect::Allocate { output_index: 0 }]
                    }
                    Self::AllocationWithAccess => vec![
                        ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                        ReferenceEffect::Allocate { output_index: 0 },
                    ],
                    Self::AsynchronousConsume => vec![
                        ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume },
                        ReferenceEffect::Allocate { output_index: 0 },
                    ],
                    Self::CommitWriteAccess => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write }]
                    }
                    Self::TransformedCommit(_) | Self::WaitReadAccess | Self::ReleaseReadAccess => {
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                    }
                };
                Cow::Owned(Effects::new(EffectClasses::NONE, declarations).unwrap())
            }

            fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
                match self {
                    Self::SynchronousAlias
                    | Self::SynchronousShapeMismatchAlias
                    | Self::SynchronousNonReferenceAlias => (output_index == 0).then_some(0),
                    Self::AliasedAllocation => (output_index == 1).then_some(0),
                    _ => None,
                }
            }
        }

        impl ReferenceAccessOperation for DeclarationExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                match self {
                    Self::WithNestedRegion | Self::AllocationWithoutEffect | Self::AsynchronousNonTokenOutput => 0,
                    Self::SynchronousAlias
                    | Self::SynchronousShapeMismatchAlias
                    | Self::SynchronousNonReferenceAlias
                    | Self::SynchronousNonAccess
                    | Self::AliasedAllocation
                    | Self::AllocationWithAccess
                    | Self::AsynchronousConsume
                    | Self::CommitWriteAccess
                    | Self::TransformedCommit(_)
                    | Self::WaitReadAccess
                    | Self::ReleaseReadAccess => 1,
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                match self {
                    Self::TransformedCommit(transforms) if input_index == 0 => {
                        Some(ReferenceAccessDescriptor::new(transforms, 1..1))
                    }
                    _ => self
                        .effects()
                        .reference_accesses()
                        .any(|(declared, _)| declared == input_index)
                        .then(|| ReferenceAccessDescriptor::new(&[], 1..1)),
                }
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                match self {
                    Self::TransformedCommit(_) if input_index == 0 => Ok(Self::TransformedCommit(transforms)),
                    _ if transforms.is_empty() && self.reference_access_descriptor(input_index).is_some() => {
                        Ok(self.clone())
                    }
                    _ => Err(ProgramError::UnsupportedOperation {
                        message: "declaration extension does not support reference transforms".to_owned(),
                    }),
                }
            }
        }

        impl KernelExtension for DeclarationExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                let protocol = KernelExtensionCompletionProtocol::new("test.declaration");
                Ok(match self {
                    Self::WithNestedRegion
                    | Self::SynchronousAlias
                    | Self::SynchronousShapeMismatchAlias
                    | Self::SynchronousNonReferenceAlias
                    | Self::SynchronousNonAccess => KernelExtensionMemorySemantics::Synchronous,
                    Self::AllocationWithoutEffect | Self::AliasedAllocation | Self::AllocationWithAccess => {
                        KernelExtensionMemorySemantics::Allocation { output_index: 0 }
                    }
                    Self::AsynchronousConsume | Self::AsynchronousNonTokenOutput => {
                        KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                    }
                    Self::CommitWriteAccess | Self::TransformedCommit(_) => {
                        KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                    }
                    Self::WaitReadAccess => {
                        KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }
                    }
                    Self::ReleaseReadAccess => KernelExtensionMemorySemantics::Release { input_index: 0 },
                })
            }
        }

        let empty_call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();

        // Extensions with attached regions are rejected structurally.
        let nested_program = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut nested_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
        let nested_region = nested_builder.import_program(nested_program);
        nested_builder
            .add_instruction(
                KernelOperation::Extension(DeclarationExtension::WithNestedRegion),
                vec![nested_region],
                vec![],
                None,
            )
            .unwrap();
        let nested_body = nested_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(nested_body.entry_region_ref(), &empty_call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(nested_body.entry_region_ref().id(), 0),
                message: "nested extension regions are unsupported".to_owned(),
            }),
        );

        // Zero input declaration mismatches on allocations and asynchronous completions.
        for (extension, expected_message) in [
            (
                DeclarationExtension::AllocationWithoutEffect,
                "classification requires exactly its declared allocation and no aliases",
            ),
            (DeclarationExtension::AsynchronousNonTokenOutput, "completion allocation must reference a scalar token"),
        ] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
            builder.add_instruction(KernelOperation::Extension(extension), vec![], vec![], None).unwrap();
            let body =
                builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &empty_call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 0),
                    message: expected_message.to_owned(),
                }),
            );
        }

        // Single input declaration mismatches on value references.
        for (extension, expected_message) in [
            (
                DeclarationExtension::SynchronousShapeMismatchAlias,
                "synchronous reference aliases must preserve the referent shape",
            ),
            (
                DeclarationExtension::SynchronousNonReferenceAlias,
                "synchronous reference aliases must pair reference inputs and outputs",
            ),
            (
                DeclarationExtension::AliasedAllocation,
                "classification requires exactly its declared allocation and no aliases",
            ),
            (
                DeclarationExtension::AllocationWithAccess,
                "allocation accesses do not match its initialization contract",
            ),
            (DeclarationExtension::AsynchronousConsume, "allocation accesses do not match its initialization contract"),
            (DeclarationExtension::ReleaseReadAccess, "wait or release must consume exactly its declared reference"),
        ] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
            let scratch = builder
                .add_instruction(
                    ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap(),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            builder.add_instruction(KernelOperation::Extension(extension), vec![], vec![scratch], None).unwrap();
            let body =
                builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &empty_call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: expected_message.to_owned(),
                }),
            );
        }

        // Synchronous physical non-token reference aliasing with matching referent shape is permitted, whereas
        // synchronous `token` and `zero` aliasing are rejected.
        let scalar_parameter_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let value_alias_body = build_body(&scalar_parameter_call, |builder, inputs| {
            builder
                .add_instruction(
                    KernelOperation::Extension(DeclarationExtension::SynchronousAlias),
                    vec![],
                    vec![inputs[0]],
                    None,
                )
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(value_alias_body.entry_region_ref(), &scalar_parameter_call, 1),
            Ok(()),
        );

        let mut zero_alias_builder =
            ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
        let zero_value = zero_alias_builder
            .add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Zero), vec![]).unwrap()));
        let zero = zero_alias_builder
            .add_instruction(ReferenceNewOperation::new(), vec![], vec![zero_value], None)
            .unwrap()[0];
        zero_alias_builder
            .add_instruction(
                KernelOperation::Extension(DeclarationExtension::SynchronousAlias),
                vec![],
                vec![zero],
                None,
            )
            .unwrap();
        let zero_alias_body = zero_alias_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(zero_alias_body.entry_region_ref(), &empty_call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(zero_alias_body.entry_region_ref().id(), 1),
                message: "synchronous extensions require physical non-token reference aliases".to_owned(),
            }),
        );

        // Single input declaration mismatches on scalar token references, including transformed commits.
        for (extension, expected_message) in [
            (DeclarationExtension::SynchronousAlias, "synchronous operations cannot alias token references"),
            (DeclarationExtension::CommitWriteAccess, "commit must read exactly its declared completion reference"),
            (
                DeclarationExtension::TransformedCommit(vec![ArrayReferenceTransform::Slice { axes: vec![] }]),
                "commit completion access cannot apply reference transforms",
            ),
            (DeclarationExtension::WaitReadAccess, "wait or release must consume exactly its declared reference"),
        ] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
            let token_value = builder
                .add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap()));
            let token =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![token_value], None).unwrap()[0];
            builder.add_instruction(KernelOperation::Extension(extension), vec![], vec![token], None).unwrap();
            let body =
                builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &empty_call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: expected_message.to_owned(),
                }),
            );
        }

        // A synchronous extension with a non-access token input is allowed on an ordinary token allocation, whereas a
        // pending copy token is rejected with `InvalidCopyTokenAccess`, including for `test_release`.
        let mut idle_token_builder =
            ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<DeclarationExtension>>::new();
        let idle_token_value = idle_token_builder
            .add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap()));
        let idle_token = idle_token_builder
            .add_instruction(ReferenceNewOperation::new(), vec![], vec![idle_token_value], None)
            .unwrap()[0];
        idle_token_builder
            .add_instruction(
                KernelOperation::Extension(DeclarationExtension::SynchronousNonAccess),
                vec![],
                vec![idle_token],
                None,
            )
            .unwrap();
        let idle_token_body = idle_token_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(idle_token_body.entry_region_ref(), &empty_call, 1), Ok(()));

        let copy_call = call(2, 2, 1);
        let pending_non_access = build_body(&copy_call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&copy_call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
            builder
                .add_instruction(
                    KernelOperation::Extension(DeclarationExtension::SynchronousNonAccess),
                    vec![],
                    vec![token],
                    None,
                )
                .unwrap();
            builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        });
        let pending_region = pending_non_access.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(pending_non_access.entry_region_ref(), &copy_call, 1),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(pending_region, 2),
                token: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(pending_region, 1),
                    output_index: 0,
                },
            }),
        );

        let release_pending_token = build_body(&copy_call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&copy_call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
            builder
                .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![token], None)
                .unwrap();
        });
        let release_region = release_pending_token.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(release_pending_token.entry_region_ref(), &copy_call, 1),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(release_region, 2),
                token: ReferenceRoot::Allocation {
                    instruction: InstructionId::new(release_region, 1),
                    output_index: 0,
                },
            }),
        );

        // Extension `Release` rejects non-pending `token` and `zero` allocations with `InvalidExtension`, whereas
        // `Wait` and `Commit` on scalar token allocations that are not pending copies in the current region fail with
        // `InvalidCopyToken`.
        for data_type in [DataType::Token, DataType::Zero] {
            let mut release_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let non_physical_value = release_builder
                .add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(data_type), vec![]).unwrap()));
            let non_physical = release_builder
                .add_instruction(ReferenceNewOperation::new(), vec![], vec![non_physical_value], None)
                .unwrap()[0];
            release_builder
                .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![non_physical], None)
                .unwrap();
            let release_body = release_builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                .unwrap();
            assert_eq!(
                validate_kernel_initialization(release_body.entry_region_ref(), &empty_call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(release_body.entry_region_ref().id(), 1),
                    message: "release requires a physical non-token allocation".to_owned(),
                }),
            );
        }

        for completion in [TestExtension::Wait { strict: false }, TestExtension::Commit { strict: false }] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let token_value = builder
                .add_constant(ArrayIrValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap()));
            let token =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![token_value], None).unwrap()[0];
            builder.add_instruction(KernelOperation::Extension(completion), vec![], vec![token], None).unwrap();
            let body =
                builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
            let region = body.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &empty_call, 1),
                Err(KernelInitializationError::InvalidCopyToken { value: ValueId::new(region, token) }),
            );
        }

        let mut commit_branch_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        let branch_token = commit_branch_builder
            .add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        commit_branch_builder
            .add_instruction(
                KernelOperation::Extension(TestExtension::Commit { strict: false }),
                vec![],
                vec![branch_token],
                None,
            )
            .unwrap();
        let commit_branch = commit_branch_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        let mut empty_branch_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        empty_branch_builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        let empty_branch = empty_branch_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        let cross_region_commit = build_body(&copy_call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&copy_call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let token = builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Update { strict: false }),
                    vec![],
                    vec![source, source, output],
                    None,
                )
                .unwrap()[0];
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let commit_id = builder.import_program(commit_branch);
            let empty_id = builder.import_program(empty_branch);
            builder
                .add_instruction(ConditionOperation::new(), vec![commit_id, empty_id], vec![predicate, token], None)
                .unwrap();
            builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Wait { strict: false }),
                    vec![],
                    vec![token],
                    None,
                )
                .unwrap();
        });
        let entry_region = cross_region_commit.entry_region_ref();
        assert_eq!(
            validate_kernel_initialization(entry_region, &copy_call, 1),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(entry_region.id(), 2) }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_extension_classification_shared_regions() {
        thread_local! {
            static COUNTED_SEMANTICS: Cell<usize> = const { Cell::new(0) };
        }

        /// Synchronous extension without inputs, outputs, or effects whose memory semantics count their evaluations in
        /// `COUNTED_SEMANTICS`, so that this test can count the structural validations of one extension instruction.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        struct CountingExtension;

        impl Operation for CountingExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "test_counting"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![])
            }
        }

        impl ReferenceAccessOperation for CountingExtension {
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
                let message = "counting extension has no reference accesses".to_owned();
                Err(ProgramError::UnsupportedOperation { message })
            }
        }

        impl KernelExtension for CountingExtension {
            fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
                COUNTED_SEMANTICS.with(|count| count.set(count.get() + 1));
                Ok(KernelExtensionMemorySemantics::Synchronous)
            }
        }

        // Nests eight conditions around one extension, where each condition attaches the region of the next one as
        // both of its branches. The extension is reachable along 256 paths, but its declarations are validated once.
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(0), GridExecution::Parallel)]);
        let call = KernelCallOperation::new(grid.unwrap(), vec![]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<CountingExtension>>::new();
        builder
            .add_instruction(KernelOperation::Extension(CountingExtension), vec![], vec![], None)
            .unwrap();
        let mut body =
            builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![]).unwrap();
        for level in 0..8 {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<CountingExtension>>::new();
            if level == 7 {
                builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            }
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(body.entry_region_ref());
            builder
                .add_instruction(
                    ArrayIrOperation::Condition(ConditionOperation::new()),
                    vec![branch, branch],
                    vec![predicate],
                    None,
                )
                .unwrap();
            let inputs = if level == 7 { vec![Placeholder] } else { vec![] };
            body = builder.build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], inputs, vec![]).unwrap();
        }
        COUNTED_SEMANTICS.with(|count| count.set(0));
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 1), Ok(()));
        assert_eq!(COUNTED_SEMANTICS.with(Cell::get), 1);
    }

    #[test]
    fn test_validate_kernel_initialization_extension_classification_completion_tokens() {
        // Commits and waits on an `i32` scratch allocation. A completion input must reference a scalar token, which is
        // structural, so the body is rejected for an empty grid exactly as for a grid with one point.
        for completion in [TestExtension::Commit { strict: false }, TestExtension::Wait { strict: false }] {
            for programs in [1, 0] {
                let grid = Grid::new(vec![GridAxis::new(Dimension::Static(programs), GridExecution::Parallel)]);
                let call = KernelCallOperation::new(grid.unwrap(), vec![]).unwrap();
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
                let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
                let scratch =
                    builder.add_instruction(KernelOperation::Scratch(scratch), vec![], vec![], None).unwrap()[0];
                let operation = KernelOperation::Extension(completion.clone());
                builder.add_instruction(operation, vec![], vec![scratch], None).unwrap();
                let body = builder
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                    .unwrap();
                let region = body.entry_region_ref().id();
                assert_eq!(
                    validate_kernel_initialization(body.entry_region_ref(), &call, 1),
                    Err(KernelInitializationError::InvalidCopyToken { value: ValueId::new(region, scratch) }),
                );
            }
        }
    }

    #[test]
    fn test_validate_kernel_initialization_reads_precede_instruction_writes() {
        // Binds the destination and the source of `copy_into` to the same uninitialized write-only scalar, so the copy
        // reads an uninitialized element whichever access it declares first.
        let mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
            .build(vec![], Vec::<Placeholder>::new(), Vec::<Placeholder>::new())
            .unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::scalar(DataType::I32),
                    KernelParameterAccess::WriteOnly,
                    BlockMapping::new(mapping, vec![], BoundaryPolicy::InBounds).unwrap(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        for source_first in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            add_copy_into(&mut builder, source_first, (output, None), (output, None));
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap();
            let region = body.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 1),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 0),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_reads_precede_overlapping_instruction_writes() {
        // Initializes the first `written` elements of the write-only output and then copies its elements `1..3` into
        // its elements `2..4`, so the copy reads element 2 before it writes it.
        let call = call(4, 4, 1);
        let body = |written: usize, source_first: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32; written]).unwrap()));
            let prefix = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, written, 1)] }];
            builder
                .add_instruction(
                    ReferenceWriteOperation::new().with_transforms(prefix),
                    vec![],
                    vec![output, value],
                    None,
                )
                .unwrap();
            add_copy_into(&mut builder, source_first, (output, Some(2)), (output, Some(1)));
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        for source_first in [false, true] {
            let uninitialized = body(2, source_first);
            let region = uninitialized.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(uninitialized.entry_region_ref(), &call, 1),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 1),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );

            // Once the source is initialized, the copy completes the output.
            let initialized = body(3, source_first);
            assert_eq!(validate_kernel_initialization(initialized.entry_region_ref(), &call, 1), Ok(()));
        }
    }

    #[test]
    fn test_validate_kernel_initialization_initialized_instruction_reads() {
        // Copies an initialized allocation into itself and then into the distinct write-only output.
        let call = call(4, 4, 1);
        for source_first in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let contents = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()));
            let source =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
            add_copy_into(&mut builder, source_first, (source, None), (source, None));
            add_copy_into(&mut builder, source_first, (output, None), (source, None));
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 1), Ok(()));
        }
    }

    #[test]
    fn test_validate_kernel_initialization_completion_protocols() {
        // Every token follows the protocol of its producer. The portable protocol admits no commits, the relaxed
        // test protocol admits any number, and the strict test protocol requires exactly one commit before the wait.
        let call = call(2, 2, 1);
        let wait = KernelOperation::<TestExtension>::Wait(WaitOperation);
        let commit = |strict| KernelOperation::Extension(TestExtension::Commit { strict });
        let extension_wait = |strict| KernelOperation::Extension(TestExtension::Wait { strict });
        let region = RegionId::new(0);
        let incompatible = |index| KernelInitializationError::IncompatibleCompletion {
            instruction: InstructionId::new(region, index),
            token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
        };
        let cases = [
            (None, vec![wait.clone()], Ok(())),
            (Some(false), vec![extension_wait(false)], Ok(())),
            (Some(false), vec![commit(false), extension_wait(false)], Ok(())),
            (Some(false), vec![commit(false), commit(false), extension_wait(false)], Ok(())),
            (Some(true), vec![commit(true), extension_wait(true)], Ok(())),
            (Some(true), vec![extension_wait(true)], Err(incompatible(2))),
            (Some(true), vec![commit(true), commit(true), extension_wait(true)], Err(incompatible(3))),
            (None, vec![extension_wait(false)], Err(incompatible(2))),
            (None, vec![commit(false), wait.clone()], Err(incompatible(2))),
            (Some(false), vec![wait.clone()], Err(incompatible(2))),
            (Some(false), vec![commit(false), wait], Err(incompatible(3))),
            (Some(true), vec![commit(false), extension_wait(false)], Err(incompatible(2))),
            (Some(true), vec![commit(true), extension_wait(false)], Err(incompatible(3))),
        ];
        for (producer, completions, expected) in cases {
            let body = build_body(&call, |builder, inputs| {
                let output = inputs[0];
                let contents = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![3i32, 5]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
                let (producer, arguments) = match producer {
                    None => (KernelOperation::AsyncCopy(AsyncCopyOperation::new()), vec![source, output]),
                    Some(strict) => {
                        (KernelOperation::Extension(TestExtension::Update { strict }), vec![source, source, output])
                    }
                };
                let token = builder.add_instruction(producer, vec![], arguments, None).unwrap()[0];
                for completion in completions {
                    builder.add_instruction(completion, vec![], vec![token], None).unwrap();
                }
            });
            assert_eq!(body.entry_region_ref().id(), region);
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 1), expected);
        }
    }

    #[test]
    fn test_validate_kernel_initialization_extension_async_update() {
        /// Waits for the update, copies its destination into the output, and releases the destination.
        fn finish(
            mut builder: ProgramBuilder<ArrayIrValue<Array>, KernelOperation<TestExtension>>,
            output: AtomId,
            destination: AtomId,
            token: AtomId,
        ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<TestExtension>>> {
            builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Wait { strict: false }),
                    vec![],
                    vec![token],
                    None,
                )
                .unwrap();
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![destination], None).unwrap()[0];
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            builder
                .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![destination], None)
                .unwrap();
            builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()
        }

        let call = call(1, 1, 1);
        // Starts an update from a source allocation into a destination allocation and commits it, writing the source
        // first only when `write_source` is set.
        let update = |write_source: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let r#type = ArrayType::new_static(DataType::I32, vec![1]);
            let source = builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Allocate(r#type.clone())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            let destination = builder
                .add_instruction(KernelOperation::Extension(TestExtension::Allocate(r#type)), vec![], vec![], None)
                .unwrap()[0];
            let value = builder.add_constant(ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, vec![1]), &[3i32]).unwrap(),
            ));
            if write_source {
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![source, value], None).unwrap();
            }
            let token = builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Update { strict: false }),
                    vec![],
                    vec![source, source, destination],
                    None,
                )
                .unwrap()[0];
            builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Commit { strict: false }),
                    vec![],
                    vec![token],
                    None,
                )
                .unwrap();
            (builder, output, source, destination, token)
        };

        // The destination is readable once the update has been waited on.
        let (builder, output, _, destination, token) = update(true);
        let body = finish(builder, output, destination, token);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 1), Ok(()));

        // The update reads its source when it starts.
        let (builder, output, _, destination, token) = update(false);
        let body = finish(builder, output, destination, token);
        let region = body.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );

        // A commit keeps the reservations, so reading the destination or releasing the source before the wait
        // conflicts with the pending update.
        let (mut builder, output, _, destination, token) = update(true);
        builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![destination], None).unwrap();
        let body = finish(builder, output, destination, token);
        let region = body.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 5),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            }),
        );
        let (mut builder, output, source, destination, token) = update(true);
        builder
            .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![source], None)
            .unwrap();
        let body = finish(builder, output, destination, token);
        let region = body.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 5),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            }),
        );

        // Intra-instruction read/write overlap on an asynchronous extension fails with `OverlappingCopy`, whereas two
        // reads of the same source remain valid.
        for alias_all in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let r#type = ArrayType::new_static(DataType::I32, vec![1]);
            let source = builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Allocate(r#type.clone())),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            let destination = builder
                .add_instruction(KernelOperation::Extension(TestExtension::Allocate(r#type)), vec![], vec![], None)
                .unwrap()[0];
            let value = builder.add_constant(ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, vec![1]), &[3i32]).unwrap(),
            ));
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![source, value], None).unwrap();
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![destination, value], None)
                .unwrap();
            let inputs = if alias_all { vec![source, source, source] } else { vec![source, destination, destination] };
            let token = builder
                .add_instruction(
                    KernelOperation::Extension(TestExtension::Update { strict: false }),
                    vec![],
                    inputs,
                    None,
                )
                .unwrap()[0];
            let body = finish(builder, output, destination, token);
            let region = body.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 1),
                Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region, 4) }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_intersects_condition_branches() {
        let call = call(2, 2, 1);
        // The first branch writes the whole parameter, and the second branch writes it only when `complete` is set.
        let condition_body = |complete: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = builder.add_input(call.parameters()[0].body_type());
            let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let first = builder.import_region(body(&call, Some(false)).entry_region_ref());
            let second = builder.import_region(body(&call, complete.then_some(false)).entry_region_ref());
            builder
                .add_instruction(
                    ArrayIrOperation::Condition(ConditionOperation::new()),
                    vec![first, second],
                    vec![predicate, reference, coordinate],
                    None,
                )
                .unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let incomplete = condition_body(false);
        assert_eq!(
            validate_kernel_initialization(incomplete.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let complete = condition_body(true);
        assert_eq!(validate_kernel_initialization(complete.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_folded_region_accesses() {
        let call = call(4, 4, 1);
        let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = branch.add_input(call.parameters()[0].body_type());
        let value = branch.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])));
        branch
            .add_instruction(
                ReferenceWriteOperation::new()
                    .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] }]),
                vec![],
                vec![reference, value],
                None,
            )
            .unwrap();
        let branch = branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![3i32, 7]).unwrap()));
        builder
            .add_instruction(
                ReferenceWriteOperation::new()
                    .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }]),
                vec![],
                vec![reference, value],
                None,
            )
            .unwrap();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let branch = builder.import_region(branch.entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch, branch],
                vec![predicate, reference, value],
                None,
            )
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_while_condition_and_zero_body_path() {
        let call = call(2, 2, 1);
        // The loop body always writes the whole parameter, and the condition writes it only when `condition_writes` is
        // set.
        let while_body = |condition_writes: bool, bounded: bool| {
            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = condition.add_input(call.parameters()[0].body_type());
            if condition_writes {
                let value = condition.add_constant(contents(&call));
                condition
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                    .unwrap();
            }
            let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![predicate],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = loop_body.add_input(call.parameters()[0].body_type());
            let value = loop_body.add_constant(contents(&call));
            loop_body
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
            let loop_body = loop_body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![reference],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let condition = builder.import_region(condition.entry_region_ref());
            let loop_body = builder.import_region(loop_body.entry_region_ref());
            builder
                .add_instruction(
                    ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(bounded.then_some(1)).unwrap()),
                    vec![condition, loop_body],
                    vec![reference],
                    None,
                )
                .unwrap();
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap()
        };
        let body_writes = while_body(false, true);
        assert_eq!(
            validate_kernel_initialization(body_writes.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let condition_writes = while_body(true, true);
        assert_eq!(validate_kernel_initialization(condition_writes.entry_region_ref(), &call, 64), Ok(()));
        let unbounded = while_body(true, false);
        assert_eq!(
            validate_kernel_initialization(unbounded.entry_region_ref(), &call, 64),
            Err(KernelInitializationError::UnboundedLoop {
                instruction: InstructionId::new(unbounded.entry_region_ref().id(), 0),
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_while_cannot_use_later_iteration_writes() {
        let call = call(2, 2, 1);
        let reference_type = call.parameters()[0].body_type();
        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        condition.add_input(reference_type.clone());
        let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = loop_body.add_input(reference_type.clone());
        let transforms =
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }];
        loop_body
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(transforms.clone()),
                vec![],
                vec![reference],
                None,
            )
            .unwrap();
        let update = loop_body.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
        loop_body
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(transforms),
                vec![],
                vec![reference, update],
                None,
            )
            .unwrap();
        let loop_body = loop_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![reference],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(reference_type);
        builder.add_input(call.coordinate_types()[0].clone().into());
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let condition = builder.import_region(condition.entry_region_ref());
        let loop_body = builder.import_region(loop_body.entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(Some(2)).unwrap()),
                vec![condition, loop_body],
                vec![scratch],
                None,
            )
            .unwrap();
        let update = builder.add_constant(contents(&call));
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, update], None).unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let region = body.entry_region_ref();
        let loop_body = region.instructions()[1].regions()[1];
        assert_eq!(
            validate_kernel_initialization(region, &call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(loop_body, 0),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_coordinate_condition_without_carry_axis() {
        // The output window follows the only grid axis, so its coordinate is unknown and both branches are joined.
        let call = call(4, 2, 2);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let predicate = builder
            .add_instruction(
                ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                vec![],
                vec![coordinate, zero],
                None,
            )
            .unwrap()[0];
        let write = builder.import_region(body(&call, Some(false)).entry_region_ref());
        let skip = builder.import_region(body(&call, None).entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![write, skip],
                vec![predicate, reference, coordinate],
                None,
            )
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_first_step_initialization() {
        // The write at `k == 0` initializes the output window that every later step along the sequential axis `k`
        // accumulates into, including when `k` has extent 1 and therefore no later step.
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let body = carried_body(&call, 0, false);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 2), Ok(()));
        let call = carried_call(&[(1, GridExecution::Sequential)]);
        let body = carried_body(&call, 0, false);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));

        // A longer axis is still analyzed in two cases, and a budget below them reports those cases rather than the
        // grid points.
        let call = carried_call(&[(100, GridExecution::Sequential)]);
        let body = carried_body(&call, 0, false);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 2), Ok(()));
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_first_step_initialization_combines_carry_axes() {
        // The first output follows `l` and is carried along `k`, and the second output follows `k` and is carried along
        // `l`, so every combination of first and later steps along `k` and `l` must leave both outputs complete. Each
        // output is zeroed when the coordinate named by `firsts` is zero, which is only correct for its carry axis, and
        // otherwise the first step along `l` with a later step along `k` leaves the second output empty.
        let parameters = [1, 0]
            .map(|axis| {
                let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let coordinates = (0..2)
                    .map(|axis| {
                        mapping.add_input(
                            DimensionType::new(
                                format!("coordinate_{axis}"),
                                DimensionBounds::non_negative(None).unwrap(),
                            )
                            .into(),
                        )
                    })
                    .collect::<Vec<_>>();
                let mapping = BlockMapping::new(
                    mapping.build(vec![coordinates[axis]], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
                    vec![1],
                    BoundaryPolicy::InBounds,
                )
                .unwrap();
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap()
            })
            .to_vec();
        let call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential); 2]).unwrap(),
            parameters,
        )
        .unwrap();
        let zeroed_body = |firsts: [usize; 2]| {
            let mut write = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = write.add_input(call.parameters()[0].body_type());
            let zeros = write.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32]).unwrap()));
            write.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None).unwrap();
            let write = write
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap();
            let mut skip = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            skip.add_input(call.parameters()[0].body_type());
            let skip = skip
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let outputs = call
                .parameters()
                .iter()
                .map(|parameter| builder.add_input(parameter.body_type()))
                .collect::<Vec<_>>();
            let coordinates = call
                .coordinate_types()
                .iter()
                .map(|r#type| builder.add_input(ArrayIrType::Dimension(r#type.clone())))
                .collect::<Vec<_>>();
            let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let write = builder.import_region(write.entry_region_ref());
            let skip = builder.import_region(skip.entry_region_ref());
            for (&output, first) in outputs.iter().zip(firsts) {
                let predicate = builder
                    .add_instruction(
                        ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                        vec![],
                        vec![coordinates[first], zero],
                        None,
                    )
                    .unwrap()[0];
                builder
                    .add_instruction(
                        ArrayIrOperation::Condition(ConditionOperation::new()),
                        vec![write, skip],
                        vec![predicate, output],
                        None,
                    )
                    .unwrap();
            }
            let update = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32]).unwrap()));
            for &output in &outputs {
                builder
                    .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, update], None)
                    .unwrap();
            }
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 4], vec![])
                .unwrap()
        };
        let carry_axes = zeroed_body([0, 1]);
        assert_eq!(validate_kernel_initialization(carry_axes.entry_region_ref(), &call, 4), Ok(()));
        // The four combinations of cases are four body analyses, which must fit the program budget.
        assert_eq!(
            validate_kernel_initialization(carry_axes.entry_region_ref(), &call, 3),
            Err(KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
        );
        let swapped_axes = zeroed_body([1, 0]);
        let region = swapped_axes.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(swapped_axes.entry_region_ref(), &call, 4),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 5),
                root: ReferenceRoot::RegionInput { region, input_index: 1 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_first_step_initialization_requires_complete_first_step() {
        // The first step reads an empty window when the write happens at `k == 1` instead, or covers only part of it.
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let late = carried_body(&call, 1, false);
        let region = late.entry_region_ref().id();
        let expected = Err(KernelInitializationError::UninitializedRead {
            instruction: InstructionId::new(region, 3),
            root: ReferenceRoot::RegionInput { region, input_index: 0 },
        });
        assert_eq!(validate_kernel_initialization(late.entry_region_ref(), &call, 2), expected);
        let partial = carried_body(&call, 0, true);
        assert_eq!(validate_kernel_initialization(partial.entry_region_ref(), &call, 2), expected);
    }

    #[test]
    fn test_validate_kernel_initialization_first_step_initialization_requires_one_sequential_axis() {
        // A window repeated along a parallel axis or along two axes has no carry axis, so the conditional write is not
        // credited, and body qualification rejects the accumulation before launch qualification sees the overlap.
        for axes in
            [vec![(3, GridExecution::Parallel)], vec![(2, GridExecution::Sequential), (3, GridExecution::Sequential)]]
        {
            let call = carried_call(&axes);
            let body = carried_body(&call, 0, false);
            let region = body.entry_region_ref().id();
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 0),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 3),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_known_predicates_and_forwarded_zero_coordinates() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let output_type = call.parameters()[0].body_type();
        let tile_zeros = Array::new(ArrayType::new_static(DataType::I32, vec![1, 2]), vec![0; 8]).unwrap();

        let mut write_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let write_reference = write_builder.add_input(output_type.clone());
        let write_zeros = write_builder.add_constant(ArrayIrValue::Array(tile_zeros.clone()));
        write_builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![write_reference, write_zeros], None)
            .unwrap();
        let write_program = write_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut skip_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        skip_builder.add_input(output_type.clone());
        let skip_program = skip_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        // All six `ComparisonDirection`s, both `[coordinate, constant]` and `[constant, coordinate]` input orders,
        // `DimensionOperation::Constant`, and `NotOperation` resolve statically when `coordinate` is known to be zero.
        let predicate_body = |direction: ComparisonDirection,
                              extent: usize,
                              constant_first: bool,
                              constant_operation: bool,
                              negated: bool,
                              invert_branches: bool| {
            let (left_value, right_value) = if constant_first { (extent, 0) } else { (0, extent) };
            let raw = match direction {
                ComparisonDirection::Equal => left_value == right_value,
                ComparisonDirection::NotEqual => left_value != right_value,
                ComparisonDirection::LessThan => left_value < right_value,
                ComparisonDirection::LessThanOrEqual => left_value <= right_value,
                ComparisonDirection::GreaterThan => left_value > right_value,
                ComparisonDirection::GreaterThanOrEqual => left_value >= right_value,
            };
            let expected_true = if negated { !raw } else { raw };
            let write_in_true = expected_true ^ invert_branches;

            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let input = inputs[1];
                let coordinate = *inputs.last().unwrap();
                let dimension_value = DimensionValue::constant(extent).unwrap();
                let constant = if constant_operation {
                    builder.add_instruction(ConstantOperation::new(dimension_value), vec![], vec![], None).unwrap()[0]
                } else {
                    builder.add_constant(ArrayIrValue::Dimension(dimension_value))
                };
                let arguments = if constant_first { vec![constant, coordinate] } else { vec![coordinate, constant] };
                let mut predicate =
                    builder.add_instruction(CompareOperation::new(direction), vec![], arguments, None).unwrap()[0];
                if negated {
                    predicate = builder
                        .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![predicate], None)
                        .unwrap()[0];
                }
                let write = builder.import_region(write_program.entry_region_ref());
                let skip = builder.import_region(skip_program.entry_region_ref());
                let branches = if write_in_true { vec![write, skip] } else { vec![skip, write] };
                builder.add_instruction(ConditionOperation::new(), branches, vec![predicate, output], None).unwrap();
                let value =
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
                builder
                    .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                    .unwrap();
            })
        };

        for (direction, extent, constant_first, constant_operation, negated) in [
            (ComparisonDirection::Equal, 0, false, false, false),
            (ComparisonDirection::Equal, 0, true, true, false),
            (ComparisonDirection::Equal, 1, true, false, false),
            (ComparisonDirection::Equal, 1, false, true, true),
            (ComparisonDirection::NotEqual, 1, false, false, false),
            (ComparisonDirection::NotEqual, 0, true, true, false),
            (ComparisonDirection::NotEqual, 0, true, false, true),
            (ComparisonDirection::LessThan, 1, false, true, false),
            (ComparisonDirection::LessThan, 1, true, false, false),
            (ComparisonDirection::LessThan, 0, false, false, true),
            (ComparisonDirection::LessThanOrEqual, 0, false, false, false),
            (ComparisonDirection::LessThanOrEqual, 1, true, true, false),
            (ComparisonDirection::LessThanOrEqual, 1, true, true, true),
            (ComparisonDirection::GreaterThan, 1, true, false, false),
            (ComparisonDirection::GreaterThan, 1, false, true, false),
            (ComparisonDirection::GreaterThan, 0, true, false, true),
            (ComparisonDirection::GreaterThanOrEqual, 0, true, true, false),
            (ComparisonDirection::GreaterThanOrEqual, 1, false, false, false),
            (ComparisonDirection::GreaterThanOrEqual, 1, false, true, true),
        ] {
            let admitted = predicate_body(direction, extent, constant_first, constant_operation, negated, false);
            assert_eq!(validate_kernel_initialization(admitted.entry_region_ref(), &call, 2), Ok(()));

            let rejected = predicate_body(direction, extent, constant_first, constant_operation, negated, true);
            let region = rejected.entry_region_ref().id();
            let instruction_index = usize::from(constant_operation) + usize::from(negated) + 3;
            assert_eq!(
                validate_kernel_initialization(rejected.entry_region_ref(), &call, 2),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, instruction_index),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }

        // `zero_coordinates` and `DimensionOperation::Constant` values propagate into nested `ConditionOperation`
        // regions via `value_bindings`.
        let zero_dimension = DimensionValue::constant(0).unwrap();
        let zero_dimension_type: ArrayIrType = zero_dimension.r#type().into_owned().into();
        let coordinate_type: ArrayIrType = call.coordinate_types().last().unwrap().clone().into();
        let mut nested_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let nested_output = nested_branch.add_input(output_type.clone());
        let nested_coordinate = nested_branch.add_input(coordinate_type);
        let nested_zero = nested_branch.add_input(zero_dimension_type.clone());
        let nested_predicate = nested_branch
            .add_instruction(
                CompareOperation::new(ComparisonDirection::GreaterThanOrEqual),
                vec![],
                vec![nested_zero, nested_coordinate],
                None,
            )
            .unwrap()[0];
        let nested_write = nested_branch.import_region(write_program.entry_region_ref());
        let nested_skip = nested_branch.import_region(skip_program.entry_region_ref());
        nested_branch
            .add_instruction(
                ConditionOperation::new(),
                vec![nested_write, nested_skip],
                vec![nested_predicate, nested_output],
                None,
            )
            .unwrap();
        let nested_branch = nested_branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        let nested_condition = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let input = inputs[1];
            let coordinate = *inputs.last().unwrap();
            let zero = builder
                .add_instruction(ConstantOperation::new(zero_dimension.clone()), vec![], vec![], None)
                .unwrap()[0];
            let outer_predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(nested_branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![outer_predicate, output, coordinate, zero],
                    None,
                )
                .unwrap();
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(nested_condition.entry_region_ref(), &call, 2), Ok(()));

        // `zero_coordinates` and loop-invariant inputs propagate into both the condition and body regions of a
        // bounded `WhileOperation`.
        let singleton_call = carried_call(&[(1, GridExecution::Sequential)]);
        let singleton_coordinate_type: ArrayIrType = singleton_call.coordinate_types().last().unwrap().clone().into();
        let mut loop_condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let condition_output = loop_condition.add_input(output_type.clone());
        let condition_coordinate = loop_condition.add_input(singleton_coordinate_type.clone());
        let condition_zero = loop_condition.add_input(zero_dimension_type.clone());
        let condition_is_zero = loop_condition
            .add_instruction(
                CompareOperation::new(ComparisonDirection::Equal),
                vec![],
                vec![condition_coordinate, condition_zero],
                None,
            )
            .unwrap()[0];
        let condition_write = loop_condition.import_region(write_program.entry_region_ref());
        let condition_skip = loop_condition.import_region(skip_program.entry_region_ref());
        loop_condition
            .add_instruction(
                ConditionOperation::new(),
                vec![condition_write, condition_skip],
                vec![condition_is_zero, condition_output],
                None,
            )
            .unwrap();
        let continue_loop = loop_condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let loop_condition = loop_condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![continue_loop],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();

        let mut loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let body_output = loop_body.add_input(output_type.clone());
        let body_coordinate = loop_body.add_input(singleton_coordinate_type);
        let body_zero = loop_body.add_input(zero_dimension_type);
        let scratch = loop_body
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![1, 2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let body_is_zero = loop_body
            .add_instruction(
                CompareOperation::new(ComparisonDirection::Equal),
                vec![],
                vec![body_zero, body_coordinate],
                None,
            )
            .unwrap()[0];
        let body_write = loop_body.import_region(write_program.entry_region_ref());
        let body_skip = loop_body.import_region(skip_program.entry_region_ref());
        loop_body
            .add_instruction(ConditionOperation::new(), vec![body_write, body_skip], vec![body_is_zero, scratch], None)
            .unwrap();
        loop_body.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
        let loop_body = loop_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![body_output, body_coordinate, body_zero],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        let while_zero_coordinate = build_body::<NoKernelExtension>(&singleton_call, |builder, inputs| {
            let output = inputs[0];
            let input = inputs[1];
            let coordinate = *inputs.last().unwrap();
            let zero = builder
                .add_instruction(ConstantOperation::new(zero_dimension.clone()), vec![], vec![], None)
                .unwrap()[0];
            let condition = builder.import_region(loop_condition.entry_region_ref());
            let body = builder.import_region(loop_body.entry_region_ref());
            builder
                .add_instruction(
                    WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                    vec![condition, body],
                    vec![output, coordinate, zero],
                    None,
                )
                .unwrap();
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                .unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(while_zero_coordinate.entry_region_ref(), &singleton_call, 0),
            Ok(()),
        );

        // A boolean predicate carried through a `WhileOperation` stays known when `is_passthrough_atom` proves it is
        // invariant across the loop body, including through a chain of `ConditionOperation`s that each forward it in
        // both branches, and becomes unknown when the loop body mutates it. The chain is long enough that repeating the
        // proof of each condition in both branches of the next one would not finish.
        let scalar_boolean: ArrayIrType = ArrayType::scalar(DataType::Boolean).into();
        let mut passthrough_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let branch_flag = passthrough_branch.add_input(scalar_boolean.clone());
        let passthrough_branch = passthrough_branch
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![branch_flag],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let carried_predicate_while = |mutate_predicate: bool| {
            let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let condition_output = condition.add_input(output_type.clone());
            let condition_predicate = condition.add_input(scalar_boolean.clone());
            let condition_write = condition.import_region(write_program.entry_region_ref());
            let condition_skip = condition.import_region(skip_program.entry_region_ref());
            condition
                .add_instruction(
                    ConditionOperation::new(),
                    vec![condition_write, condition_skip],
                    vec![condition_predicate, condition_output],
                    None,
                )
                .unwrap();
            let condition = condition
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![condition_predicate],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap();

            let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let body_output = body.add_input(output_type.clone());
            let body_predicate = body.add_input(scalar_boolean.clone());
            let next_predicate = if mutate_predicate {
                body.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![body_predicate], None)
                    .unwrap()[0]
            } else {
                let branch = body.import_region(passthrough_branch.entry_region_ref());
                (0..64).fold(body_predicate, |predicate, _| {
                    body.add_instruction(
                        ConditionOperation::new(),
                        vec![branch, branch],
                        vec![body_predicate, predicate],
                        None,
                    )
                    .unwrap()[0]
                })
            };
            let body = body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![body_output, next_predicate],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap();

            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let input = inputs[1];
                let coordinate = *inputs.last().unwrap();
                let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                let predicate = builder
                    .add_instruction(
                        CompareOperation::new(ComparisonDirection::Equal),
                        vec![],
                        vec![coordinate, zero],
                        None,
                    )
                    .unwrap()[0];
                let condition = builder.import_region(condition.entry_region_ref());
                let body = builder.import_region(body.entry_region_ref());
                builder
                    .add_instruction(
                        WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                        vec![condition, body],
                        vec![output, predicate],
                        None,
                    )
                    .unwrap();
                let value =
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
                builder
                    .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                    .unwrap();
            })
        };
        assert_eq!(validate_kernel_initialization(carried_predicate_while(false).entry_region_ref(), &call, 2), Ok(()));
        let mutated_predicate = carried_predicate_while(true);
        let mutated_region = mutated_predicate.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(mutated_predicate.entry_region_ref(), &call, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(mutated_region, 3),
                root: ReferenceRoot::RegionInput { region: mutated_region, input_index: 0 },
            }),
        );

        // A non-singleton symbolic `Dimension` carry updated to `1` inside `WhileOperation`'s body is not treated as
        // loop-invariant by type alone, so a `step == 1` guard cannot assume `step` remains zero on later iterations.
        let step_bounds = call.coordinate_types().last().unwrap().bounds();
        let step_type = DimensionType::from(DimensionVariable::new("step", step_bounds));
        let step_ir_type: ArrayIrType = step_type.clone().into();

        let mut read_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let read_reference = read_builder.add_input(output_type.clone());
        read_builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![read_reference], None)
            .unwrap();
        let read_program = read_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut advance_step = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        advance_step.add_input(DimensionType::new("branch_step", step_bounds).into());
        let one_u32 = advance_step.add_constant(ArrayIrValue::Array(Array::scalar(1u32).unwrap()));
        let decoded_one = advance_step
            .add_instruction(DimensionFromScalarOperation::new(step_type), vec![], vec![one_u32], None)
            .unwrap()[0];
        let advance_step = advance_step
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![decoded_one],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut mutated_step_condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        mutated_step_condition.add_input(output_type.clone());
        let condition_step = mutated_step_condition.add_input(step_ir_type.clone());
        let two_dimension =
            mutated_step_condition.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let keep_going = mutated_step_condition
            .add_instruction(
                CompareOperation::new(ComparisonDirection::LessThan),
                vec![],
                vec![condition_step, two_dimension],
                None,
            )
            .unwrap()[0];
        let mutated_step_condition = mutated_step_condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![keep_going],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();

        let mut mutated_step_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let body_output = mutated_step_body.add_input(output_type.clone());
        let body_step = mutated_step_body.add_input(step_ir_type);
        let one_dimension =
            mutated_step_body.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()));
        let is_step_one = mutated_step_body
            .add_instruction(
                CompareOperation::new(ComparisonDirection::Equal),
                vec![],
                vec![body_step, one_dimension],
                None,
            )
            .unwrap()[0];
        let body_read = mutated_step_body.import_region(read_program.entry_region_ref());
        let body_skip = mutated_step_body.import_region(skip_program.entry_region_ref());
        mutated_step_body
            .add_instruction(
                ConditionOperation::new(),
                vec![body_read, body_skip],
                vec![is_step_one, body_output],
                None,
            )
            .unwrap();
        let advance_true = mutated_step_body.import_region(advance_step.entry_region_ref());
        let advance_false = mutated_step_body.import_region(advance_step.entry_region_ref());
        let next_step = mutated_step_body
            .add_instruction(
                ConditionOperation::new(),
                vec![advance_true, advance_false],
                vec![is_step_one, body_step],
                None,
            )
            .unwrap()[0];
        let mutated_step_body = mutated_step_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![body_output, next_step],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let mutated_step_while = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let input = inputs[1];
            let coordinate = *inputs.last().unwrap();
            let condition = builder.import_region(mutated_step_condition.entry_region_ref());
            let body = builder.import_region(mutated_step_body.entry_region_ref());
            builder
                .add_instruction(
                    WhileOperation::new().with_iteration_bound(Some(2)).unwrap(),
                    vec![condition, body],
                    vec![output, coordinate],
                    None,
                )
                .unwrap();
            let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let is_first = builder
                .add_instruction(
                    CompareOperation::new(ComparisonDirection::Equal),
                    vec![],
                    vec![coordinate, zero],
                    None,
                )
                .unwrap()[0];
            let write = builder.import_region(write_program.entry_region_ref());
            let skip = builder.import_region(skip_program.entry_region_ref());
            builder
                .add_instruction(ConditionOperation::new(), vec![write, skip], vec![is_first, output], None)
                .unwrap();
            let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, value], None)
                .unwrap();
        });
        let mutated_step_entry = mutated_step_while.entry_region_ref();
        let mutated_step_body_region =
            mutated_step_entry.with_id(mutated_step_entry.instructions()[0].regions()[1]).unwrap();
        let mutated_step_read_region = mutated_step_body_region.instructions()[1].regions()[0];
        assert_eq!(
            validate_kernel_initialization(mutated_step_entry, &call, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(mutated_step_read_region, 0),
                root: ReferenceRoot::RegionInput { region: mutated_step_entry.id(), input_index: 0 },
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_empty_launch() {
        // The output is carried along `k`, so the late write is rejected once the launch has a point. An empty launch
        // runs no body, so its body accesses are not analyzed, but a non-empty write-only output is still uncovered.
        let non_empty = carried_call(&[(1, GridExecution::Parallel), (3, GridExecution::Sequential)]);
        let early = carried_body(&non_empty, 0, false);
        assert_eq!(validate_kernel_initialization(early.entry_region_ref(), &non_empty, 2), Ok(()));
        let late = carried_body(&non_empty, 1, false);
        let region = late.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(late.entry_region_ref(), &non_empty, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 3),
                root: ReferenceRoot::RegionInput { region, input_index: 0 },
            }),
        );
        let empty = carried_call(&[(0, GridExecution::Parallel), (3, GridExecution::Sequential)]);
        let late = carried_body(&empty, 1, false);
        assert_eq!(
            validate_kernel_initialization(late.entry_region_ref(), &empty, 0),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );

        // Reads an unwritten scratch allocation and leaves the empty write-only output alone.
        for programs in [1, 0] {
            let call = call(0, 0, programs);
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let scratch = builder
                .add_instruction(
                    KernelOperation::Scratch(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap()[0];
            builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();
            let region = body.entry_region_ref().id();
            let expected = if programs == 0 {
                Ok(())
            } else {
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 1),
                    root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
                })
            };
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), expected);
        }
    }

    #[test]
    fn test_validate_kernel_initialization_rejects_unsupported_operations() {
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::I32);
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));
        let array_ir_rules = CustomRuleRegistration::new(CustomRuleDefinition::<
            ArrayIrValue<Array>,
            ArrayIrOperation<Array>,
        >::new("array_ir"));

        let check_single =
            |operation: KernelOperation, needs_scalar: bool, needs_extent: bool, expected: &'static str| {
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
                let mut inputs = Vec::new();
                if needs_scalar {
                    inputs.push(builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap())));
                }
                if needs_extent {
                    inputs.push(builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())));
                }
                builder.add_instruction(operation, vec![], inputs, None).unwrap();
                let body = builder
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                    .unwrap();
                let region = body.entry_region_ref().id();
                assert_eq!(
                    validate_kernel_initialization(body.entry_region_ref(), &call, 1),
                    Err(KernelInitializationError::UnsupportedOperation {
                        operation: expected,
                        instruction: InstructionId::new(region, 0),
                    }),
                );
            };

        check_single(
            ArrayIrOperation::Array(ArrayOperation::AxisIndex(AxisIndexOperation::new("x".to_owned()))).into(),
            false,
            false,
            AXIS_INDEX_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::ParallelReduce(ParallelReduceOperation::new(
                ReductionKind::Sum,
                "x".to_owned(),
            )))
            .into(),
            true,
            false,
            PARALLEL_REDUCE_OPERATION_NAME,
        );
        let all_gather = ParallelAllGatherOperation::new(
            "x",
            2,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Invariant,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::ParallelAllGather(all_gather.clone())).into(),
            true,
            false,
            PARALLEL_ALL_GATHER_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::ParallelAllGather(all_gather).into(),
            true,
            true,
            PARALLEL_ALL_GATHER_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::Place(PlaceOperation::new(None, None))).into(),
            true,
            false,
            PLACE_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::Reshard(ReshardOperation::new(Sharding::replicated(
                explicit_mesh,
                0,
            ))))
            .into(),
            true,
            false,
            RESHARD_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(
                Sharding::replicated(auto_mesh, 0),
            )))
            .into(),
            true,
            false,
            CONSTRAIN_SHARDING_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::Array(ArrayOperation::CompositeTranspose(CompositeTransposeOperation::new(
                member_rules.reference(),
                0,
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
            )))
            .into(),
            true,
            false,
            COMPOSITE_TRANSPOSE_OPERATION_NAME,
        );
        check_single(
            ArrayIrOperation::CompositeTranspose(CompositeTransposeOperation::new(
                array_ir_rules.reference(),
                0,
                vec![scalar_type.clone().into()],
                vec![scalar_type.into()],
            ))
            .into(),
            true,
            false,
            COMPOSITE_TRANSPOSE_OPERATION_NAME,
        );

        // Nested `kernel_call` operations are also rejected by initialization.
        let inner_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inner_body = inner_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut outer_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inner_region = outer_builder.import_program(inner_body);
        outer_builder
            .add_instruction(KernelOperation::Call(call.clone()), vec![inner_region], vec![], None)
            .unwrap();
        let outer_body = outer_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let outer_region = outer_body.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(outer_body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::UnsupportedOperation {
                operation: KERNEL_CALL_OPERATION_NAME,
                instruction: InstructionId::new(outer_region, 0),
            }),
        );

        // Unsupported operations with dormant `RegionRole::Rule` attachments are rejected before visiting attached
        // regions that `validate_body` skipped.
        let primal_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut rule_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        rule_builder.add_instruction_unchecked(Instruction::new(
            KernelOperation::Extension(TestExtension::Allocate(ArrayType::scalar(DataType::I32))),
            vec![],
            vec![],
            vec![],
        ));
        let rule_body = rule_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut composite_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        let primal_region = composite_builder.import_program(primal_body);
        let rule_region = composite_builder.import_program(rule_body);
        let composite = CompositeOperation::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::from_rule_regions(
            CompositeJvpRule::Explicit,
            false,
        );
        assert_eq!(composite.region_role(1), Some(RegionRole::Rule));
        composite_builder
            .add_instruction(composite, vec![primal_region, rule_region], vec![], None)
            .unwrap();
        let composite_body = composite_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let composite_region = composite_body.entry_region_ref().id();
        assert_eq!(
            validate_kernel_initialization(composite_body.entry_region_ref(), &call, 1),
            Err(KernelInitializationError::UnsupportedOperation {
                operation: COMPOSITE_OPERATION_NAME,
                instruction: InstructionId::new(composite_region, 0),
            }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_structural_checks_empty_launch_and_untaken_branches() {
        // Structural loop, operation, and completion protocol checks run across every region in the closure, even on
        // an empty launch (i.e., `programs == 0`) and inside an untaken `k == 0` branch on `extent == 1`.
        let empty_call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(0), GridExecution::Parallel)]).unwrap(),
            vec![],
        )
        .unwrap();
        let singleton_call = carried_call(&[(1, GridExecution::Sequential)]);

        let check_everywhere =
            |make_region: &dyn Fn()
                -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation<TestExtension>>>,
             map_expected: &dyn Fn(RegionId) -> KernelInitializationError| {
                // Empty launch (i.e., `programs == 0`).
                let subprogram = make_region();
                let mut empty_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                empty_builder.add_input(ArrayIrType::Dimension(empty_call.coordinate_types()[0].clone()));
                let predicate = empty_builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
                let branch = empty_builder.import_program(subprogram);
                let empty_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let empty_branch = empty_branch
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                    .unwrap();
                let empty_branch_region = empty_builder.import_program(empty_branch);
                empty_builder
                    .add_instruction(
                        ArrayIrOperation::Condition(ConditionOperation::new()),
                        vec![branch, empty_branch_region],
                        vec![predicate],
                        None,
                    )
                    .unwrap();
                let empty_body = empty_builder
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                    .unwrap();
                assert_eq!(
                    validate_kernel_initialization(empty_body.entry_region_ref(), &empty_call, 1),
                    Err(map_expected(branch)),
                );

                // Untaken `else` branch of `k == 0` on a non-empty launch with `extent == 1`.
                let mut write_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let output_reference = write_branch.add_input(singleton_call.parameters()[0].body_type());
                let zeros = write_branch.add_constant(ArrayIrValue::Array(
                    Array::new(ArrayType::new_static(DataType::I32, vec![1, 2]), vec![0; 8]).unwrap(),
                ));
                write_branch
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output_reference, zeros], None)
                    .unwrap();
                let write_branch = write_branch
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                    .unwrap();

                let untaken_inner = make_region();
                let mut untaken_wrapper = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                untaken_wrapper.add_input(singleton_call.parameters()[0].body_type());
                let inner_predicate = untaken_wrapper.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
                let inner_branch = untaken_wrapper.import_program(untaken_inner);
                let inner_empty_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let inner_empty_branch = inner_empty_branch
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                    .unwrap();
                let inner_empty_branch_region = untaken_wrapper.import_program(inner_empty_branch);
                untaken_wrapper
                    .add_instruction(
                        ArrayIrOperation::Condition(ConditionOperation::new()),
                        vec![inner_branch, inner_empty_branch_region],
                        vec![inner_predicate],
                        None,
                    )
                    .unwrap();
                let untaken_wrapper = untaken_wrapper
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                    .unwrap();

                let mut singleton_builder =
                    ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let output = singleton_builder.add_input(singleton_call.parameters()[0].body_type());
                singleton_builder.add_input(singleton_call.parameters()[1].body_type());
                let coordinates = singleton_call
                    .coordinate_types()
                    .iter()
                    .map(|r#type| singleton_builder.add_input(ArrayIrType::Dimension(r#type.clone())))
                    .collect::<Vec<_>>();
                let zero =
                    singleton_builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                let predicate = singleton_builder
                    .add_instruction(
                        ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                        vec![],
                        vec![*coordinates.last().unwrap(), zero],
                        None,
                    )
                    .unwrap()[0];
                let write_id = singleton_builder.import_program(write_branch);
                let untaken_id = singleton_builder.import_program(untaken_wrapper);
                singleton_builder
                    .add_instruction(
                        ArrayIrOperation::Condition(ConditionOperation::new()),
                        vec![write_id, untaken_id],
                        vec![predicate, output],
                        None,
                    )
                    .unwrap();
                let singleton_body = singleton_builder
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        vec![],
                        vec![Placeholder; singleton_call.body_input_types().len()],
                        vec![],
                    )
                    .unwrap();
                let resolved_inner =
                    singleton_body.entry_region_ref().with_id(untaken_id).unwrap().instructions()[0].regions()[0];
                assert_eq!(
                    validate_kernel_initialization(singleton_body.entry_region_ref(), &singleton_call, 0),
                    Err(map_expected(resolved_inner)),
                );
            };

        // Unbounded `while` loop.
        check_everywhere(
            &|| {
                let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
                let condition = condition
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        vec![predicate],
                        vec![],
                        vec![Placeholder],
                    )
                    .unwrap();
                let loop_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let loop_body = loop_body
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
                    .unwrap();
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let condition = builder.import_program(condition);
                let loop_body = builder.import_program(loop_body);
                builder
                    .add_instruction(
                        ArrayIrOperation::While(WhileOperation::new()),
                        vec![condition, loop_body],
                        vec![],
                        None,
                    )
                    .unwrap();
                builder.build(vec![], vec![], vec![]).unwrap()
            },
            &|region| KernelInitializationError::UnboundedLoop { instruction: InstructionId::new(region, 0) },
        );

        // Unsupported `scan` operation.
        check_everywhere(
            &|| {
                let mut step = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                step.add_input(ArrayType::scalar(DataType::I64).into());
                let carry = step.add_input(ArrayType::scalar(DataType::I32).into());
                let step = step
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        vec![carry],
                        vec![Placeholder; 2],
                        vec![Placeholder],
                    )
                    .unwrap();
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let step = builder.import_program(step);
                let initial = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
                builder
                    .add_instruction(
                        ArrayIrOperation::Scan(ScanOperation::new(1, 2usize)),
                        vec![step],
                        vec![initial],
                        None,
                    )
                    .unwrap();
                builder.build(vec![], vec![], vec![]).unwrap()
            },
            &|region| KernelInitializationError::UnsupportedOperation {
                operation: SCAN_OPERATION_NAME,
                instruction: InstructionId::new(region, 0),
            },
        );

        // Unwaited `async_copy`.
        check_everywhere(
            &|| {
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let destination =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap();
                builder.build(vec![], vec![], vec![]).unwrap()
            },
            &|region| KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 2), output_index: 0 },
            },
        );

        // Overlapping `async_copy`.
        check_everywhere(
            &|| {
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let token =
                    builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, source], None).unwrap()[0];
                builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
                builder.build(vec![], vec![], vec![]).unwrap()
            },
            &|region| KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region, 1) },
        );

        // Incompatible completion protocol (e.g., `test_wait` on portable `async_copy`).
        check_everywhere(
            &|| {
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
                let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let destination =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let token = builder
                    .add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None)
                    .unwrap()[0];
                builder
                    .add_instruction(
                        KernelOperation::Extension(TestExtension::Wait { strict: false }),
                        vec![],
                        vec![token],
                        None,
                    )
                    .unwrap();
                builder.build(vec![], vec![], vec![]).unwrap()
            },
            &|region| KernelInitializationError::IncompatibleCompletion {
                instruction: InstructionId::new(region, 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 2), output_index: 0 },
            },
        );

        // On `extent == 1`, `if k == 0 { out.write(zeros) } else { out.add_update(step) }` is admitted without false
        // positives on `out`, whereas reading an uninitialized local `scratch` inside the untaken `else` branch fails.
        for scratch_bug in [false, true] {
            let mut write_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output_reference = write_branch.add_input(singleton_call.parameters()[0].body_type());
            write_branch.add_input(singleton_call.parameters()[1].body_type());
            let zeros = write_branch.add_constant(ArrayIrValue::Array(
                Array::new(ArrayType::new_static(DataType::I32, vec![1, 2]), vec![0; 8]).unwrap(),
            ));
            write_branch
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output_reference, zeros], None)
                .unwrap();
            let write_branch = write_branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();

            let mut update_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output_reference = update_branch.add_input(singleton_call.parameters()[0].body_type());
            let input_reference = update_branch.add_input(singleton_call.parameters()[1].body_type());
            let step = if scratch_bug {
                let local = update_branch
                    .add_instruction(
                        ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![1, 2]), 4).unwrap(),
                        vec![],
                        vec![],
                        None,
                    )
                    .unwrap()[0];
                update_branch.add_instruction(ReferenceReadOperation::new(), vec![], vec![local], None).unwrap()[0]
            } else {
                update_branch
                    .add_instruction(ReferenceReadOperation::new(), vec![], vec![input_reference], None)
                    .unwrap()[0]
            };
            update_branch
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output_reference, step], None)
                .unwrap();
            let update_branch = update_branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
                .unwrap();

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let output = builder.add_input(singleton_call.parameters()[0].body_type());
            let input = builder.add_input(singleton_call.parameters()[1].body_type());
            let coordinates = singleton_call
                .coordinate_types()
                .iter()
                .map(|r#type| builder.add_input(ArrayIrType::Dimension(r#type.clone())))
                .collect::<Vec<_>>();
            let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let predicate = builder
                .add_instruction(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    vec![*coordinates.last().unwrap(), zero],
                    None,
                )
                .unwrap()[0];
            let write_id = builder.import_program(write_branch);
            let update_id = builder.import_program(update_branch);
            builder
                .add_instruction(
                    ArrayIrOperation::Condition(ConditionOperation::new()),
                    vec![write_id, update_id],
                    vec![predicate, output, input],
                    None,
                )
                .unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![],
                    vec![Placeholder; singleton_call.body_input_types().len()],
                    vec![],
                )
                .unwrap();
            let expected = if scratch_bug {
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(update_id, 1),
                    root: ReferenceRoot::Allocation { instruction: InstructionId::new(update_id, 0), output_index: 0 },
                })
            } else {
                Ok(())
            };
            assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &singleton_call, 0), expected);
        }
    }

    #[test]
    fn test_validate_kernel_initialization_untaken_branch_shared_intermediate_region() {
        // Calling a shared intermediate region twice with different base masks must recheck its untaken branch when an
        // untaken branch input depends transitively on the outer `value_bindings` through an intermediate instruction
        // such as `Not(base_mask)`.
        let call = call(2, 2, 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, vec![2]);
        let coordinate_type: ArrayIrType = call.coordinate_types()[0].clone().into();

        let mut taken_leaf = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        taken_leaf.add_input(mask_type.clone().into());
        let taken_leaf = taken_leaf
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut untaken_leaf = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let nested_mask = untaken_leaf.add_input(mask_type.clone().into());
        let scratch = untaken_leaf
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap(),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let tile = untaken_leaf.add_constant(contents(&call));
        untaken_leaf
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, tile, nested_mask], None)
            .unwrap();
        untaken_leaf.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
        let untaken_leaf = untaken_leaf
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let mut intermediate = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let intermediate_coordinate = intermediate.add_input(coordinate_type);
        let base_mask = intermediate.add_input(mask_type.into());
        let negated_mask = intermediate
            .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![base_mask], None)
            .unwrap()[0];
        let zero = intermediate.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let is_zero = intermediate
            .add_instruction(
                CompareOperation::new(ComparisonDirection::Equal),
                vec![],
                vec![intermediate_coordinate, zero],
                None,
            )
            .unwrap()[0];
        let taken_id = intermediate.import_program(taken_leaf);
        let untaken_id = intermediate.import_program(untaken_leaf);
        intermediate
            .add_instruction(ConditionOperation::new(), vec![taken_id, untaken_id], vec![is_zero, negated_mask], None)
            .unwrap();
        let intermediate = intermediate
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();

        let shared_calls_body = |first_base: bool, second_base: bool| {
            let intermediate = intermediate.clone();
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let coordinate = inputs[1];
                let first_mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![first_base; 2]).unwrap()));
                let second_mask =
                    builder.add_constant(ArrayIrValue::Array(Array::vector(vec![second_base; 2]).unwrap()));
                let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
                let shared = builder.import_program(intermediate);
                for mask in [first_mask, second_mask] {
                    builder
                        .add_instruction(
                            ConditionOperation::new(),
                            vec![shared, shared],
                            vec![predicate, coordinate, mask],
                            None,
                        )
                        .unwrap();
                }
                let value = builder.add_constant(contents(&call));
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
            })
        };

        assert_eq!(
            validate_kernel_initialization(shared_calls_body(false, false).entry_region_ref(), &call, 0),
            Ok(()),
        );
        for (first_base, second_base) in [(false, true), (true, false)] {
            let rejected = shared_calls_body(first_base, second_base);
            let entry = rejected.entry_region_ref();
            let shared_region = entry.instructions()[0].regions()[0];
            let untaken_region = entry.with_id(shared_region).unwrap().instructions()[2].regions()[1];
            assert_eq!(
                validate_kernel_initialization(entry, &call, 0),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(untaken_region, 2),
                    root: ReferenceRoot::Allocation {
                        instruction: InstructionId::new(untaken_region, 0),
                        output_index: 0,
                    },
                }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_empty_launch_carry_axes() {
        // Builds a grid whose first axis has extent `first` followed by `usize::BITS` sequential axes with extent 2,
        // and one write-only output for each of those axes, which is carried along it because its separable windows
        // follow every other axis with extent 2. Each window is the whole output, whose leading axis has a constant
        // start and extent 0, except for the first output when `non_empty` is set, whose leading axis has extent 1.
        let carried = usize::BITS as usize - 1;
        let carried_axes_call = |first: usize, non_empty: bool| {
            let parameters = (0..carried)
                .map(|carry_axis| {
                    let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                    let coordinates = (0..=carried)
                        .map(|axis| {
                            mapping.add_input(
                                DimensionType::new(
                                    format!("coordinate_{axis}"),
                                    DimensionBounds::non_negative(None).unwrap(),
                                )
                                .into(),
                            )
                        })
                        .collect::<Vec<_>>();
                    let zero = mapping.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                    let starts = once(zero)
                        .chain((1..=carried).filter(|&axis| axis != carry_axis + 1).map(|axis| coordinates[axis]))
                        .collect::<Vec<_>>();
                    let rank = starts.len();
                    let mut shape = vec![1; rank];
                    if carry_axis != 0 || !non_empty {
                        shape[0] = 0;
                    }
                    let mapping = BlockMapping::new(
                        mapping.build(starts, vec![Placeholder; carried + 1], vec![Placeholder; rank]).unwrap(),
                        shape.clone(),
                        BoundaryPolicy::InBounds,
                    )
                    .unwrap();
                    KernelParameter::new(
                        ArrayType::new_static(DataType::I32, shape),
                        KernelParameterAccess::WriteOnly,
                        mapping,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let mut grid = vec![GridAxis::new(Dimension::Static(first), GridExecution::Parallel)];
            grid.extend((0..carried).map(|_| GridAxis::new(Dimension::Static(2), GridExecution::Sequential)));
            let call = KernelCallOperation::new(Grid::new(grid).unwrap(), parameters).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            for parameter in call.parameters() {
                builder.add_input(parameter.body_type());
            }
            for coordinate in call.coordinate_types() {
                builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
            }
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![],
                    vec![Placeholder; call.body_input_types().len()],
                    vec![],
                )
                .unwrap();
            (call, body)
        };
        let (call, body) = carried_axes_call(0, false);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
        let (call, body) = carried_axes_call(0, true);
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_enumeration_limit() {
        let mut mapping = ProgramBuilder::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let coordinate = mapping.add_input(coordinate_type.clone().into());
        let zero = DimensionValue::constant(0).unwrap();
        let constant = mapping.add_constant(ArrayIrValue::Dimension(zero.clone()));
        let start = mapping
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, zero.r#type().as_ref()).unwrap(),
                vec![],
                vec![coordinate, constant],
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
        let non_empty = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(1), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![1]),
                    KernelParameterAccess::WriteOnly,
                    mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let non_empty_body = body(&non_empty, Some(false));
        assert_eq!(
            validate_kernel_initialization(non_empty_body.entry_region_ref(), &non_empty, 0),
            Err(KernelInitializationError::QualificationLimit { programs: 1, maximum: 0 }),
        );
        let empty = call(0, 0, 0);
        let empty_body = body(&empty, None);
        assert_eq!(validate_kernel_initialization(empty_body.entry_region_ref(), &empty, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_separable_tiling_does_not_enumerate() {
        let call = call(1_000_000, 1, 1_000_000);
        let body = body(&call, Some(false));
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_separable_tiling_checks_maximal_bounds() {
        let call = call(3, 2, 2);
        let body = body(&call, Some(false));
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::Mapping(BlockMappingError::OutOfBounds {
                axis: 0,
                start: 2,
                limit: 4,
                extent: 3,
            })),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_separable_and_repeated_axes() {
        // Writes an `i32[2, 2]` output whose windows follow two parallel grid axes, or follow one parallel grid axis
        // along both array axes when `repeated` is set.
        let writes = |repeated: bool| {
            let mut mapping = ProgramBuilder::new();
            let rank = if repeated { 1 } else { 2 };
            let inputs = (0..rank)
                .map(|axis| {
                    mapping.add_input(
                        DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap())
                            .into(),
                    )
                })
                .collect::<Vec<_>>();
            let mapping = BlockMapping::new(
                mapping
                    .build(
                        vec![inputs[0], inputs[if repeated { 0 } else { 1 }]],
                        vec![Placeholder; rank],
                        vec![Placeholder; 2],
                    )
                    .unwrap(),
                vec![1, 1],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            let call = KernelCallOperation::new(
                Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel); rank]).unwrap(),
                vec![
                    KernelParameter::new(
                        ArrayType::new_static(DataType::I32, vec![2, 2]),
                        KernelParameterAccess::WriteOnly,
                        mapping,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = builder.add_input(call.parameters()[0].body_type());
            for coordinate in call.coordinate_types() {
                builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
            }
            let value = builder.add_constant(ArrayIrValue::Array(
                Array::new(ArrayType::new_static(DataType::I32, vec![1, 1]), vec![0; 4]).unwrap(),
            ));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
            let body = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![],
                    vec![Placeholder; rank + 1],
                    vec![],
                )
                .unwrap();
            (call, body)
        };
        let (separable_call, separable) = writes(false);
        assert_eq!(validate_kernel_initialization(separable.entry_region_ref(), &separable_call, 0), Ok(()));
        let (diagonal_call, diagonal) = writes(true);
        assert_eq!(
            validate_kernel_initialization(diagonal.entry_region_ref(), &diagonal_call, 0),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 0 }),
        );
        assert_eq!(
            validate_kernel_initialization(diagonal.entry_region_ref(), &diagonal_call, 2),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_affine_windows() {
        // 1. A 2x2 sequential grid with a non-zero constant start `1` and width `1` fails enumeration at
        //    `maximum_programs = 4` with `OverlappingWindows` and stops at `QualificationLimit` at `3`.
        let mut constant_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        for axis in 0..2 {
            constant_builder.add_input(
                DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap()).into(),
            );
        }
        let one_atom = constant_builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()));
        let constant_mapping = BlockMapping::new(
            constant_builder.build(vec![one_atom], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let sequential_two_by_two = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential); 2]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![4]),
                    KernelParameterAccess::ReadWrite,
                    constant_mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut body_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = body_builder.add_input(sequential_two_by_two.parameters()[0].body_type());
        for coordinate in sequential_two_by_two.coordinate_types() {
            body_builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
        }
        let one_element = body_builder.add_constant(ArrayIrValue::Array(
            Array::new(ArrayType::new_static(DataType::I32, vec![1]), vec![0; 4]).unwrap(),
        ));
        body_builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, one_element], None)
            .unwrap();
        let sequential_body = body_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(sequential_body.entry_region_ref(), &sequential_two_by_two, 4),
            Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
        );
        assert_eq!(
            validate_kernel_initialization(sequential_body.entry_region_ref(), &sequential_two_by_two, 3),
            Err(KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
        );

        // 2. A mutated non-atomic `ReadWrite` parameter on a parallel axis of extent `2` with `BoundaryPolicy::Masked`,
        //    block width `2`, array extent `2`, and start `1 + i` passes enumeration at `maximum_programs = 2`, since
        //    the clipped windows `[1, 2)` and empty are disjoint, and returns `QualificationLimit` at `1`.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let one_value = DimensionValue::constant(1).unwrap();
        let mut shifted_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = shifted_builder.add_input(coordinate_type.clone().into());
        let one = shifted_builder.add_constant(ArrayIrValue::Dimension(one_value.clone()));
        let shifted_start = shifted_builder
            .add_instruction(
                DimensionAddOperation::new(one_value.r#type().as_ref(), &coordinate_type).unwrap(),
                vec![],
                vec![one, coordinate],
                None,
            )
            .unwrap()[0];
        let masked_shifted = BlockMapping::new(
            shifted_builder.build(vec![shifted_start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        let clipped_call = KernelCallOperation::new(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::ReadWrite,
                    masked_shifted.clone(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut clipped_body_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = clipped_body_builder.add_input(clipped_call.parameters()[0].body_type());
        clipped_body_builder.add_input(ArrayIrType::Dimension(clipped_call.coordinate_types()[0].clone()));
        let mask = clipped_body_builder
            .add_instruction(WindowMaskOperation::new(), vec![], vec![reference], None)
            .unwrap()[0];
        let two_elements = clipped_body_builder.add_constant(ArrayIrValue::Array(
            Array::new(ArrayType::new_static(DataType::I32, vec![2]), vec![0; 8]).unwrap(),
        ));
        clipped_body_builder
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![reference, two_elements, mask], None)
            .unwrap();
        let clipped_body = clipped_body_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(clipped_body.entry_region_ref(), &clipped_call, 2), Ok(()));
        assert_eq!(
            validate_kernel_initialization(clipped_body.entry_region_ref(), &clipped_call, 1),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );

        // 3. An unmutated `ReadWrite` parameter qualifies via the read-only affine path even on an overlapping affine
        //    mapping above `maximum_programs`.
        let mut unmutated_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = unmutated_builder.add_input(clipped_call.parameters()[0].body_type());
        unmutated_builder.add_input(ArrayIrType::Dimension(clipped_call.coordinate_types()[0].clone()));
        let mask = unmutated_builder
            .add_instruction(WindowMaskOperation::new(), vec![], vec![reference], None)
            .unwrap()[0];
        let zero_tile = unmutated_builder.add_constant(ArrayIrValue::Array(
            Array::new(ArrayType::new_static(DataType::I32, vec![2]), vec![0; 8]).unwrap(),
        ));
        unmutated_builder
            .add_instruction(MaskedLoadOperation::new(), vec![], vec![reference, mask, zero_tile], None)
            .unwrap();
        let unmutated_body = unmutated_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(unmutated_body.entry_region_ref(), &clipped_call, 0), Ok(()));

        // 4. Masked affine windows still reject unmasked body reads when the maximal grid point clips the window.
        let mut unmasked_read_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = unmasked_read_builder.add_input(clipped_call.parameters()[0].body_type());
        unmasked_read_builder.add_input(ArrayIrType::Dimension(clipped_call.coordinate_types()[0].clone()));
        unmasked_read_builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None)
            .unwrap();
        let unmasked_read_body = unmasked_read_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(
            validate_kernel_initialization(unmasked_read_body.entry_region_ref(), &clipped_call, 0),
            Err(KernelMemoryError::UnmaskedWindowAccess { operation: REFERENCE_READ_OPERATION_NAME }.into()),
        );

        // 5. Large overlapping halo `ReadOnly` windows and separated strided `ReadWrite` windows (i.e.,
        //    `stride >= block_extent`) qualify in O(1) at `maximum_programs = 0`.
        let large_count = 100_000usize;
        let parallel_type = DimensionType::new("parallel", DimensionBounds::non_negative(None).unwrap());
        let sequential_type = DimensionType::new("sequential", DimensionBounds::non_negative(None).unwrap());
        let four_value = DimensionValue::constant(4).unwrap();
        let mut strided_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let parallel_coordinate = strided_builder.add_input(parallel_type.clone().into());
        strided_builder.add_input(sequential_type.clone().into());
        let four = strided_builder.add_constant(ArrayIrValue::Dimension(four_value.clone()));
        let scaled = strided_builder
            .add_instruction(
                DimensionMulOperation::new(&parallel_type, four_value.r#type().as_ref()).unwrap(),
                vec![],
                vec![parallel_coordinate, four],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(scaled_type) = strided_builder.atoms()[scaled.index()].r#type().into_owned() else {
            unreachable!()
        };
        let one = strided_builder.add_constant(ArrayIrValue::Dimension(one_value.clone()));
        let strided_start = strided_builder
            .add_instruction(
                DimensionAddOperation::new(&scaled_type, one_value.r#type().as_ref()).unwrap(),
                vec![],
                vec![scaled, one],
                None,
            )
            .unwrap()[0];
        let strided_mapping = BlockMapping::new(
            strided_builder.build(vec![strided_start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let mut halo_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let halo_parallel = halo_builder.add_input(parallel_type.clone().into());
        halo_builder.add_input(sequential_type.into());
        let two_value = DimensionValue::constant(2).unwrap();
        let two = halo_builder.add_constant(ArrayIrValue::Dimension(two_value.clone()));
        let halo_start = halo_builder
            .add_instruction(
                DimensionMulOperation::new(&parallel_type, two_value.r#type().as_ref()).unwrap(),
                vec![],
                vec![halo_parallel, two],
                None,
            )
            .unwrap()[0];
        let halo_mapping = BlockMapping::new(
            halo_builder.build(vec![halo_start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let large_call = KernelCallOperation::new(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(large_count), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(2), GridExecution::Sequential),
            ])
            .unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![large_count * 2 + 4]),
                    KernelParameterAccess::ReadOnly,
                    halo_mapping,
                )
                .unwrap(),
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![large_count * 4 + 4]),
                    KernelParameterAccess::ReadWrite,
                    strided_mapping,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut large_body_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let halo_reference = large_body_builder.add_input(large_call.parameters()[0].body_type());
        let destination_reference = large_body_builder.add_input(large_call.parameters()[1].body_type());
        for coordinate in large_call.coordinate_types() {
            large_body_builder.add_input(ArrayIrType::Dimension(coordinate.clone()));
        }
        large_body_builder
            .add_instruction(ReferenceReadOperation::new(), vec![], vec![halo_reference], None)
            .unwrap();
        let update = large_body_builder.add_constant(ArrayIrValue::Array(
            Array::new(ArrayType::new_static(DataType::I32, vec![2]), vec![0; 8]).unwrap(),
        ));
        large_body_builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![destination_reference, update], None)
            .unwrap();
        let large_body = large_body_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 4], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(large_body.entry_region_ref(), &large_call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_requires_global_output_coverage() {
        for (extent, programs) in [(8, 3), (8, 0)] {
            let call = call(extent, 2, programs);
            let body = body(&call, Some(false));
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 64),
                Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
            );
        }
        let call = call(0, 0, 0);
        let body = body(&call, None);
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_masked_policy_and_overlapping_windows() {
        let original = call(4, 2, 2);
        // A masked parameter keeps the original advancing windows, and an unmasked parameter starts every window at 0.
        let modified = |masked: bool| {
            let mapping = original.parameters()[0].mapping();
            let program = if masked {
                mapping.program().clone()
            } else {
                let mut builder = ProgramBuilder::new();
                builder.add_input(mapping.program().input_types()[0].clone());
                let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
                builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap()
            };
            let mapping = BlockMapping::new(
                program,
                vec![2],
                if masked { BoundaryPolicy::Masked } else { BoundaryPolicy::InBounds },
            )
            .unwrap();
            KernelCallOperation::new(
                original.grid().clone(),
                vec![
                    KernelParameter::new(
                        ArrayType::new_static(DataType::I32, vec![4]),
                        KernelParameterAccess::WriteOnly,
                        mapping,
                    )
                    .unwrap(),
                ],
            )
            .unwrap()
        };
        let masked = modified(true);
        let masked_body = body(&masked, Some(false));
        assert_eq!(validate_kernel_initialization(masked_body.entry_region_ref(), &masked, 64), Ok(()));
        let overlapping = modified(false);
        let overlapping_body = body(&overlapping, Some(false));
        assert_eq!(
            validate_kernel_initialization(overlapping_body.entry_region_ref(), &overlapping, 64),
            Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_ordered_repeated_writes() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Sequential], separable);
            let writes = repeated_body(&call, &[ReferenceAccessMode::Write, ReferenceAccessMode::Write]);
            assert_eq!(validate_kernel_initialization(writes.entry_region_ref(), &call, 2), Ok(()));
            let accumulation = repeated_body(&call, &[ReferenceAccessMode::Accumulate]);
            assert_eq!(validate_kernel_initialization(accumulation.entry_region_ref(), &call, 2), Ok(()));
            let parallel = repeated_call(&[GridExecution::Parallel], separable);
            let writes = repeated_body(&parallel, &[ReferenceAccessMode::Write]);
            assert_eq!(
                validate_kernel_initialization(writes.entry_region_ref(), &parallel, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_parallel_atomic_accumulation() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Parallel], separable);
            let atomic = repeated_body(&call, &[ReferenceAccessMode::AtomicAccumulate]);
            assert_eq!(validate_kernel_initialization(atomic.entry_region_ref(), &call, 2), Ok(()));
            let mixed = repeated_body(&call, &[ReferenceAccessMode::Read, ReferenceAccessMode::AtomicAccumulate]);
            assert_eq!(
                validate_kernel_initialization(mixed.entry_region_ref(), &call, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
            // Accumulation that is not atomic through the same window of two unordered grid points is a race.
            let ordered = repeated_body(&call, &[ReferenceAccessMode::Accumulate]);
            assert_eq!(
                validate_kernel_initialization(ordered.entry_region_ref(), &call, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_parallel_disjoint_accumulation() {
        // Every parallel grid point accumulates into its own window of size 1, so no element has two unordered writers.
        let original = call(2, 1, 2);
        let call = KernelCallOperation::new(
            original.grid().clone(),
            vec![
                KernelParameter::new(
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::ReadWrite,
                    original.parameters()[0].mapping().clone(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let update = builder.add_constant(contents(&call));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![reference, update], None)
            .unwrap();
        let body = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 64), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_incomparable_sequential_coordinates() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Sequential, GridExecution::Sequential], separable);
            let body = repeated_body(&call, &[ReferenceAccessMode::Write]);
            assert_eq!(
                validate_kernel_initialization(body.entry_region_ref(), &call, 4),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_validate_kernel_initialization_edge_windows_require_masked_reads() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        // Reads the window, or swaps into it and writes the old value back only when `live` is set, either as a whole
        // or only at the `selected` element.
        let edge_body = |swap: bool, live: bool, selected: Option<usize>| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let reference = inputs[0];
                let transforms = selected
                    .map(|index| {
                        vec![ArrayReferenceTransform::Index {
                            axis: 0,
                            index: ArrayReferenceTransformIndex::Static(index),
                        }]
                    })
                    .unwrap_or_default();
                if swap {
                    let value = builder.add_constant(if selected.is_some() {
                        ArrayIrValue::Array(Array::scalar(0i32).unwrap())
                    } else {
                        contents(&call)
                    });
                    let old = builder
                        .add_instruction(
                            ReferenceSwapOperation::new().with_transforms(transforms.clone()),
                            vec![],
                            vec![reference, value],
                            None,
                        )
                        .unwrap()[0];
                    if live {
                        builder
                            .add_instruction(
                                ReferenceWriteOperation::new().with_transforms(transforms),
                                vec![],
                                vec![reference, old],
                                None,
                            )
                            .unwrap();
                    }
                } else {
                    builder
                        .add_instruction(
                            ReferenceReadOperation::new().with_transforms(transforms),
                            vec![],
                            vec![reference],
                            None,
                        )
                        .unwrap();
                }
            })
        };

        // Only the first element of the edge window is valid in every grid point.
        let whole_read = edge_body(false, false, None);
        assert_eq!(
            validate_kernel_initialization(whole_read.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        let valid_read = edge_body(false, false, Some(0));
        assert_eq!(validate_kernel_initialization(valid_read.entry_region_ref(), &call, 0), Ok(()));
        let padding_read = edge_body(false, false, Some(1));
        assert_eq!(
            validate_kernel_initialization(padding_read.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );

        // A swap whose old value is unused lowers to a store, which never reads the padded window.
        let dead_swap = edge_body(true, false, None);
        assert_eq!(validate_kernel_initialization(dead_swap.entry_region_ref(), &call, 0), Ok(()));
        let live_swap = edge_body(true, true, None);
        assert_eq!(
            validate_kernel_initialization(live_swap.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_SWAP_OPERATION_NAME,
            })),
        );
        let valid_swap = edge_body(true, true, Some(0));
        assert_eq!(validate_kernel_initialization(valid_swap.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_edge_windows_reject_dynamic_reads() {
        // An unmasked dynamic read may select any element of its tile, so it is rejected exactly when some grid point's
        // tile has padding, i.e., for the extent 3 but not for the extent 4.
        let dynamic_read = |extent: usize| {
            let call = masked_call(extent, 2, 2, KernelParameterAccess::ReadWrite);
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let reference = inputs[0];
                let index = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i64).unwrap()));
                builder
                    .add_instruction(
                        ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                            axis: 0,
                            index: ArrayReferenceTransformIndex::Dynamic,
                        }]),
                        vec![],
                        vec![reference, index],
                        None,
                    )
                    .unwrap();
            });
            (call, body)
        };
        let (padded_call, padded) = dynamic_read(3);
        assert_eq!(
            validate_kernel_initialization(padded.entry_region_ref(), &padded_call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        let (exact_call, exact) = dynamic_read(4);
        assert_eq!(validate_kernel_initialization(exact.entry_region_ref(), &exact_call, 0), Ok(()));
    }

    #[test]
    fn test_validate_kernel_initialization_write_only_edge_windows_require_masked_reads() {
        // Writing the whole tile initializes its padding only in private storage, so reading it back unmasked would
        // still expose padding as data.
        let call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let value = builder.add_constant(contents(&call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
                .unwrap();
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
        });
        assert_eq!(
            validate_kernel_initialization(body.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_validate_kernel_initialization_edge_windows_admit_masked_fallback() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()));
            let other = builder.add_constant(contents(&call));
            builder
                .add_instruction(MaskedLoadOperation::new(), vec![], vec![reference, mask, other], None)
                .unwrap();
        });
        assert_eq!(validate_kernel_initialization(body.entry_region_ref(), &call, 0), Ok(()));
    }

    #[test]
    fn test_validated_kernel_references() {
        let call = call(8, 2, 4);
        let valid_body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let scalar = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));
            builder
                .add_instruction(
                    ReferenceSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Static(0),
                    }]),
                    vec![],
                    vec![output, scalar],
                    None,
                )
                .unwrap();
            builder
                .add_instruction(
                    ReferenceWriteOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Static(1),
                    }]),
                    vec![],
                    vec![output, scalar],
                    None,
                )
                .unwrap();
        });
        let region = valid_body.entry_region_ref();
        let summary = validated_kernel_references(region, &call, 0).unwrap();
        assert_eq!(summary, call.validate_body(region).unwrap());
        assert_eq!(summary.swap_lowering(InstructionId::new(region.id(), 0)), Some(KernelSwapLowering::Store));
        assert_eq!(
            summary.parameter(0).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite]),
        );
        assert_eq!(summary.parameter(1), None);

        let incomplete = body(&call, Some(true));
        assert_eq!(
            validated_kernel_references(incomplete.entry_region_ref(), &call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_may_exceed_qualification_limit() {
        let non_separable_write_window = ParameterWindow::ElementStarts {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![
                MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2) + MappingExpression::Constant(0),
            ],
        };

        // Dynamic grids and unspecialized scalar prefetch defer launch qualification, so neither can fail with
        // `QualificationLimit`.
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic_call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Dynamic(tiles), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![16]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![],
        )
        .unwrap();
        assert!(!may_exceed_qualification_limit(&dynamic_call, 0));

        let prefetched_call = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![8]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        assert!(!may_exceed_qualification_limit(&prefetched_call, 0));

        // Empty static grids run no programs and analyze no carry cases.
        let empty_call = mapped_call(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(0), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(4), GridExecution::Sequential),
                GridAxis::new(Dimension::Static(4), GridExecution::Sequential),
            ])
            .unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![2]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![],
        )
        .unwrap();
        assert!(!may_exceed_qualification_limit(&empty_call, 0));

        // Separable tilings without carry axes never exceed any qualification budget.
        assert!(!may_exceed_qualification_limit(&call(1_000_000, 1, 1_000_000), 0));

        // Affine `ReadOnly` windows and separated affine `ReadWrite` windows qualify at `maximum_programs = 0`.
        let separated_affine = mapped_call(
            Grid::new(vec![
                GridAxis::new(Dimension::Static(100), GridExecution::Parallel),
                GridAxis::new(Dimension::Static(2), GridExecution::Sequential),
            ])
            .unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, vec![204]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![4],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![
                            MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2)
                                + MappingExpression::Constant(1),
                        ],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![404]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![
                            MappingExpression::GridCoordinate(0) * MappingExpression::Constant(4)
                                + MappingExpression::Constant(1),
                        ],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        assert!(!may_exceed_qualification_limit(&separated_affine, 0));

        // Unordered non-empty affine `ReadWrite` windows require enumeration above `maximum_programs`, whereas empty
        // windows do not.
        let unordered_affine_read_write = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![8]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(1)],
                },
            )],
            vec![],
        )
        .unwrap();
        assert!(may_exceed_qualification_limit(&unordered_affine_read_write, 3));
        assert!(!may_exceed_qualification_limit(&unordered_affine_read_write, 4));

        let empty_affine_read_write = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![8]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![0],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(1)],
                },
            )],
            vec![],
        )
        .unwrap();
        assert!(!may_exceed_qualification_limit(&empty_affine_read_write, 0));

        // Non-separable `WriteOnly` mappings always require enumeration above `maximum_programs`.
        let non_separable_write_only = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window,
            )],
            vec![],
        )
        .unwrap();
        assert!(may_exceed_qualification_limit(&non_separable_write_only, 0));
        assert!(may_exceed_qualification_limit(&non_separable_write_only, 1));
        assert!(!may_exceed_qualification_limit(&non_separable_write_only, 2));

        // Multiple carry cases exceed the limit when `carry_case_count > maximum_programs.max(1)`.
        assert!(!may_exceed_qualification_limit(&call(4, 2, 2), 0));
        let single_carry = carried_call(&[(10, GridExecution::Sequential)]);
        assert!(may_exceed_qualification_limit(&single_carry, 0));
        assert!(may_exceed_qualification_limit(&single_carry, 1));
        assert!(!may_exceed_qualification_limit(&single_carry, 2));

        let two_carries = mapped_call(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential); 2]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(1)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        assert!(may_exceed_qualification_limit(&two_carries, 3));
        assert!(!may_exceed_qualification_limit(&two_carries, 4));
    }

    #[test]
    fn test_is_unsupported_portable_operation() {
        let scalar_type = ArrayType::scalar(DataType::I32);
        let dimension_type = DimensionType::new("n", DimensionBounds::non_negative(None).unwrap());
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));
        let array_ir_rules = CustomRuleRegistration::new(CustomRuleDefinition::<
            ArrayIrValue<Array>,
            ArrayIrOperation<Array>,
        >::new("array_ir"));
        let all_gather = ParallelAllGatherOperation::new(
            "x",
            2,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Invariant,
        );
        let sum_scatter = ParallelSumScatterOperation::new("x", 2, 0, CollectiveOptions::default());
        let all_to_all = ParallelAllToAllOperation::new("x", 2, 0, 0, CollectiveOptions::default());
        let ragged_all_to_all = ParallelRaggedAllToAllOperation::new("x".to_owned(), 2);
        let empty_program = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let shard_map = ShardMapOperation::from_program(
            &empty_program,
            vec![],
            ShardMapBoundary::new(manual_mesh, vec![], vec![], vec!["x".to_owned()]).unwrap(),
        )
        .unwrap();

        // SPMD collectives, explicit placement, and composite or unsupported region carriers are rejected.
        let rejected = [
            ArrayIrOperation::Array(ArrayOperation::AxisIndex(AxisIndexOperation::new("x".to_owned()))),
            ArrayIrOperation::Array(ArrayOperation::ParallelReduce(ParallelReduceOperation::new(
                ReductionKind::Sum,
                "x".to_owned(),
            ))),
            ArrayIrOperation::Array(ArrayOperation::ParallelVary(ParallelVaryOperation::new("x".to_owned()))),
            ArrayIrOperation::Array(ArrayOperation::ParallelCast(ParallelCastOperation::new(
                "x".to_owned(),
                ParallelCastTarget::Varying,
            ))),
            ArrayIrOperation::Array(ArrayOperation::ParallelAllGather(all_gather.clone())),
            ArrayIrOperation::Array(ArrayOperation::ParallelSumScatter(sum_scatter.clone())),
            ArrayIrOperation::Array(ArrayOperation::ParallelPermute(ParallelPermuteOperation::new(
                "x",
                2,
                vec![(0, 1), (1, 0)],
            ))),
            ArrayIrOperation::Array(ArrayOperation::ParallelBroadcast(ParallelBroadcastOperation::new("x", 2, 0usize))),
            ArrayIrOperation::Array(ArrayOperation::ParallelAllToAll(all_to_all.clone())),
            ArrayIrOperation::Array(ArrayOperation::ParallelRaggedAllToAll(ragged_all_to_all.clone())),
            ArrayIrOperation::Array(ArrayOperation::Place(PlaceOperation::new(None, None))),
            ArrayIrOperation::Array(ArrayOperation::Reshard(ReshardOperation::new(Sharding::replicated(
                explicit_mesh,
                0,
            )))),
            ArrayIrOperation::Array(ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(
                Sharding::replicated(auto_mesh, 0),
            ))),
            ArrayIrOperation::Array(ArrayOperation::Condition(ConditionOperation::new())),
            ArrayIrOperation::Array(ArrayOperation::While(WhileOperation::new())),
            ArrayIrOperation::Array(ArrayOperation::Scan(ScanOperation::new(1, 2usize))),
            ArrayIrOperation::Array(ArrayOperation::Rematerialize(RematerializeOperation::new(
                ResidualPolicyReference::new(NothingSavable),
            ))),
            ArrayIrOperation::Array(ArrayOperation::LinearCall(LinearCallOperation::new(0))),
            ArrayIrOperation::Array(ArrayOperation::Composite(CompositeOperation::new(member_rules.reference()))),
            ArrayIrOperation::Array(ArrayOperation::CompositeTranspose(CompositeTransposeOperation::new(
                member_rules.reference(),
                0,
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
            ))),
            ArrayIrOperation::ParallelAllGather(all_gather),
            ArrayIrOperation::ParallelSumScatter(sum_scatter),
            ArrayIrOperation::ParallelAllToAll(all_to_all),
            ArrayIrOperation::ParallelRaggedAllToAll(ragged_all_to_all),
            ArrayIrOperation::ShardMap(shard_map),
            ArrayIrOperation::Scan(ScanOperation::new(1, 2usize)),
            ArrayIrOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))),
            ArrayIrOperation::LinearCall(LinearCallOperation::new(0)),
            ArrayIrOperation::Call(CallOperation::new(0)),
            ArrayIrOperation::Composite(CompositeOperation::new(array_ir_rules.reference())),
            ArrayIrOperation::CompositeTranspose(CompositeTransposeOperation::new(
                array_ir_rules.reference(),
                0,
                vec![scalar_type.clone().into()],
                vec![scalar_type.clone().into()],
            )),
            ArrayIrOperation::LiftedComposite(CompositeOperation::new(LiftedCustomRules::Member(
                member_rules.reference(),
            ))),
            ArrayIrOperation::LiftedCompositeTranspose(CompositeTransposeOperation::new(
                LiftedCustomRules::Member(member_rules.reference()),
                0,
                vec![scalar_type.clone().into()],
                vec![scalar_type.clone().into()],
            )),
        ];
        for operation in &rejected {
            assert!(is_unsupported_portable_operation(operation), "expected `{operation:?}` to be rejected");
        }

        // Ordinary array, dimension, reference, and kernel control flow operations are accepted.
        let admitted = [
            ArrayIrOperation::Zero(ZeroOperation::new(scalar_type)),
            ArrayIrOperation::Array(ArrayOperation::Constant(ConstantOperation::new(Array::scalar(1i32).unwrap()))),
            ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
            ArrayIrOperation::Dimension(DimensionOperation::Constant(ConstantOperation::new(
                DimensionValue::constant(1).unwrap(),
            ))),
            ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(dimension_type)),
            ArrayIrOperation::ReferenceNew(ReferenceNewOperation::new()),
            ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
            ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
            ArrayIrOperation::ReferenceSwap(ReferenceSwapOperation::new()),
            ArrayIrOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new()),
            ArrayIrOperation::ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation::new()),
            ArrayIrOperation::ReferenceFreeze(ReferenceFreezeOperation::new()),
            ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
            ArrayIrOperation::Condition(ConditionOperation::new()),
            ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(Some(2)).unwrap()),
        ];
        for operation in &admitted {
            assert!(!is_unsupported_portable_operation(operation), "expected `{operation:?}` to be admitted");
        }
    }

    #[test]
    fn test_logical_element_ranges() {
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(logical_element_ranges(&scalar, &[]).unwrap().collect::<Vec<_>>(), vec![0..1]);
        assert!(matches!(
            logical_element_ranges(&scalar, &[ArraySliceAxis::new(0, 1, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection for rank 0 requires 0 slice axes but got 1",
        ));

        let empty_array = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [0, 3])).unwrap();
        assert_eq!(
            logical_element_ranges(&empty_array, &[ArraySliceAxis::new(0, 0, 1), ArraySliceAxis::new(0, 3, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![],
        );

        let unlayouted = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
        assert_eq!(
            logical_element_ranges(&unlayouted, &[ArraySliceAxis::new(3, 0, 1), ArraySliceAxis::new(1, 2, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![],
        );
        assert!(matches!(
            logical_element_ranges(&unlayouted, &[ArraySliceAxis::new(4, 0, 1), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "empty array selection starts at 4 on axis 0, past dimension size 3",
        ));
        assert!(matches!(
            logical_element_ranges(&unlayouted, &[ArraySliceAxis::new(0, 1, 0), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection stride must be positive on axis 0",
        ));

        let strided = ArrayAddressing::new(
            ArrayType::new_static(DataType::F32, [3, 4])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-32, -8]))),
        )
        .unwrap();
        let tiled = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4]).with_layout(Layout::Tiled(
            TiledLayout::new(vec![0, 1], vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])]),
        )))
        .unwrap();
        let whole_axes = [ArraySliceAxis::new(0, 3, 1), ArraySliceAxis::new(0, 4, 1)];
        assert_eq!(strided.ranges(&whole_axes).unwrap().count(), 12);
        for addressing in [&unlayouted, &strided, &tiled] {
            assert_eq!(logical_element_ranges(addressing, &whole_axes).unwrap().collect::<Vec<_>>(), vec![0..12]);
            assert_eq!(
                logical_element_ranges(addressing, &[ArraySliceAxis::new(1, 2, 1), ArraySliceAxis::new(0, 4, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![4..12],
            );
            assert_eq!(
                logical_element_ranges(addressing, &[ArraySliceAxis::new(1, 1, 2), ArraySliceAxis::new(1, 2, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![5..7],
            );
            assert_eq!(
                logical_element_ranges(addressing, &[ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(1, 2, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![1..3, 5..7],
            );
            assert_eq!(
                logical_element_ranges(addressing, &[ArraySliceAxis::new(0, 2, 2), ArraySliceAxis::new(0, 4, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![0..4, 8..12],
            );
            assert_eq!(
                logical_element_ranges(addressing, &[ArraySliceAxis::new(0, 2, 2), ArraySliceAxis::new(1, 2, 2)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![1..2, 3..4, 9..10, 11..12],
            );
        }

        // Verify exact agreement with unlayouted `ArrayAddressing::ranges` across empty, unit-stride, singleton, and
        // wrap-around strided selections regardless of reversed/gapped strided or column-major tiled storage layouts.
        let unlayouted_3d = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2])).unwrap();
        let strided_3d = ArrayAddressing::new(
            ArrayType::new_static(DataType::I8, [2, 3, 2])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-32, -8, -2]))),
        )
        .unwrap();
        let tiled_3d = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2]).with_layout(Layout::Tiled(
            TiledLayout::new(vec![0, 1, 2], vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])]),
        )))
        .unwrap();
        let extent_2_axes = [
            ArraySliceAxis::new(0, 0, 1),
            ArraySliceAxis::new(2, 0, 1),
            ArraySliceAxis::new(0, 1, 1),
            ArraySliceAxis::new(0, 1, 2),
            ArraySliceAxis::new(1, 1, 2),
            ArraySliceAxis::new(0, 2, 1),
        ];
        let extent_3_axes = [
            ArraySliceAxis::new(0, 0, 1),
            ArraySliceAxis::new(3, 0, 1),
            ArraySliceAxis::new(0, 1, 2),
            ArraySliceAxis::new(1, 1, 1),
            ArraySliceAxis::new(2, 1, 1),
            ArraySliceAxis::new(0, 2, 1),
            ArraySliceAxis::new(1, 2, 1),
            ArraySliceAxis::new(0, 2, 2),
            ArraySliceAxis::new(0, 3, 1),
        ];
        for axis_0 in extent_2_axes {
            for axis_1 in extent_3_axes {
                for axis_2 in extent_2_axes {
                    let axes = [axis_0, axis_1, axis_2];
                    let expected =
                        unlayouted_3d.ranges(&axes).unwrap().map(|range| range.elements()).collect::<Vec<_>>();
                    for addressing in [&unlayouted_3d, &strided_3d, &tiled_3d] {
                        assert_eq!(logical_element_ranges(addressing, &axes).unwrap().collect::<Vec<_>>(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn test_contains() {
        assert!(contains(&[0..3, 5..8], &(1..3)));
        assert!(contains(&[], &(0..0)));
        assert!(!contains(&[0..3, 5..8], &(2..6)));
    }

    #[test]
    fn test_insert() {
        let mut intervals = vec![0..2, 4..6];
        insert(&mut intervals, 2..4);
        insert(&mut intervals, 1..3);
        insert(&mut intervals, 8..8);
        assert_eq!(intervals, vec![0..6]);
        insert(&mut intervals, 9..10);
        insert(&mut intervals, 7..8);
        assert_eq!(intervals, vec![0..6, 7..8, 9..10]);
        insert(&mut intervals, 6..7);
        assert_eq!(intervals, vec![0..8, 9..10]);
        insert(&mut intervals, 2..12);
        assert_eq!(intervals, vec![0..12]);
    }

    #[test]
    fn test_masked_ranges() {
        assert_eq!(masked_ranges(5..10, &[false, true, true, false, true]), vec![6..8, 9..10]);
        assert_eq!(masked_ranges(3..3, &[]), vec![]);
        assert_eq!(masked_ranges(2..4, &[false, false]), vec![]);
    }

    #[test]
    fn test_intersect_states() {
        let root = ReferenceRoot::RegionInput { region: RegionId::new(0), input_index: 0 };
        assert_eq!(
            intersect_states(BTreeMap::from([(root, vec![0..4, 6..10])]), &BTreeMap::from([(root, vec![2..8])])),
            BTreeMap::from([(root, vec![2..4, 6..8])]),
        );
    }

    #[test]
    fn test_carry_case_count() {
        assert_eq!(carry_case_count(0), 1);
        assert_eq!(carry_case_count(3), 8);
        assert_eq!(carry_case_count(usize::BITS as usize), usize::MAX);
        assert_eq!(carry_case_count(usize::MAX), usize::MAX);
    }
}
